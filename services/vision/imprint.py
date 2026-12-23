"""Learned objects: show the robot a thing, give it a name, it finds it again.

No training. An image encoder (TinyCLIP on the Hailo, hailo.HailoEmbedder)
turns a picture cut-out into a vector; learning stores the vectors of a few
views, recognizing compares. It runs next to objects, faces, depth and poses,
one cut-out per camera frame.

Learning takes LEARN_VIEWS views of the square in the middle of the picture
(CENTRE, the admin page draws it) while the object is turned a little, and a
few cut-outs beside it as background. A cut-out counts as the object when its
best view is at least `threshold` similar and beats every background view by
MARGIN. On 24 turned objects pasted into pictures of a room (TinyCLIP 39M,
threshold 0.82) that found 96 % of new views up to 30 degrees beyond the
learned ones, no false hit on the room and 1.9 % on foreign objects.

Where to look: the last hits first, then what the object detector boxed, then
squares of two sizes across the picture. A hit on a square is narrowed down
by smaller squares inside it. A hit is reported once CONFIRM cut-outs agreed,
and kept while it stays within KEEP of the threshold. Things much smaller than SMALL of the picture's height are
only found if the detector boxes them.

Only vectors are stored (int8, JSON), no pictures. Names are lower case, as
the agent compares labels. The class is thread-safe: learn/forget come from
the network thread, step() from the inference thread. Needs numpy.
"""
import json
import os
import re
import threading
from collections import deque

import numpy as np

TOPIC = "sensor/vision/imprint"           # retained: names, progress
CENTRE = 0.6                              # side of the learning square, share of the picture's height
SMALL = 0.5                               # side of the small search squares
LEARN_VIEWS = 10
LEARN_EVERY_S = 0.4
MAX_VIEWS = 30                            # learning a name again adds views, the oldest go
MAX_OBJECTS = 20
MARGIN = 0.02
CONFIRM = 2
KEEP = 0.03
HOLD_S = 3.0                              # longer than one round over all cut-outs
REFINE = 0.7
NAME = re.compile(r"[^\W_][\w \-]{0,31}")


def clean_name(name):
    """Lower-case name with single spaces, or None if it is none."""
    if not isinstance(name, str):
        return None
    name = " ".join(name.lower().split())
    return name if NAME.fullmatch(name) else None


def square(cx, cy, side, aspect):
    """Normalized box of a true square (side in picture heights), moved inside the picture."""
    side = min(side, 1.0, aspect)
    w = side / aspect
    x0 = min(max(cx - w / 2, 0.0), 1.0 - w)
    y0 = min(max(cy - side / 2, 0.0), 1.0 - side)
    return (x0, y0, x0 + w, y0 + side)


def around(box, aspect, margin=1.1):
    """The square around a detector's box."""
    x0, y0, x1, y1 = box
    return square((x0 + x1) / 2, (y0 + y1) / 2, margin * max((x1 - x0) * aspect, y1 - y0), aspect)


def tiles(aspect):
    """Search squares: full height, then SMALL, overlapping."""
    found = []
    for side in (1.0, SMALL):
        across = max(1, int(np.ceil((aspect - side) / (side * 0.6))) + 1)
        down = 1 if side == 1.0 else int(np.ceil((1.0 - side) / (side * 0.6))) + 1
        for r in range(down):
            for c in range(across):
                w = side / aspect
                x = w / 2 + (1 - w) * (c / (across - 1) if across > 1 else 0.5)
                y = side / 2 + (1 - side) * (r / (down - 1) if down > 1 else 0.5)
                found.append(square(x, y, side, aspect))
    return found


def beside(aspect):
    """Cut-outs that do not touch the learning square: the background."""
    w = (1 - CENTRE / aspect) / 2
    side = min(0.5, w * aspect)
    return [square(x, y, side, aspect) for x in (0.0, 1.0) for y in (0.0, 0.5, 1.0)]


def inner(box, aspect):
    """Smaller squares inside a hit."""
    x0, y0, x1, y1 = box
    side = (y1 - y0) * REFINE
    dx, dy = (x1 - x0) * (1 - REFINE) / 2, (y1 - y0) * (1 - REFINE) / 2
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return [square(cx + i * dx, cy + j * dy, side, aspect) for i, j in ((0, 0), (-1, -1), (1, -1), (-1, 1), (1, 1))]


def cut(rgb, box):
    h, w = rgb.shape[:2]
    x0, y0 = int(box[0] * w), int(box[1] * h)
    return rgb[y0:max(y0 + 1, int(round(box[3] * h))), x0:max(x0 + 1, int(round(box[2] * w)))]


def unit(vector):
    vector = np.asarray(vector, np.float32).ravel()
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


def pack(vector):
    """Unit vector -> small ints for the file."""
    return np.round(vector / max(float(np.abs(vector).max()), 1e-9) * 127).astype(int).tolist()


class Imprint:
    """embedder: embed(rgb cut-out) -> (vector, ms), .name (file of the model the vectors belong to)."""

    def __init__(self, embedder, path, aspect, threshold=0.82):
        self.embedder, self.path, self.aspect, self.threshold = embedder, path, aspect, threshold
        self._lock = threading.Lock()
        self._objects = {}                # name -> {"views": [vector], "background": [vector]}
        self._learning = None             # {"name", "views", "background", "at"}
        self._hits = {}                   # name -> {"box", "score", "at", "count"}
        self._queue = deque()
        self.error = None
        self._load()

    # --- file ---

    def _load(self):
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            if data.get("model") != self.embedder.name:
                self.error = "learned objects belong to another model (%s), learn them again" % data.get("model")
                return
            self._objects = {str(name): {key: [unit(v) for v in o.get(key, [])] for key in ("views", "background")}
                             for name, o in data["objects"].items()}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, AttributeError, TypeError) as e:
            self.error = "cannot read the learned objects: %s" % e

    def _save(self):
        data = {"model": self.embedder.name,
                "objects": {name: {key: [pack(v) for v in o[key]] for key in o} for name, o in self._objects.items()}}
        try:
            with open(self.path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(self.path + ".tmp", self.path)
            self.error = None
        except OSError as e:
            self.error = "cannot save the learned objects: %s" % e

    # --- requests (network thread) ---

    def learn(self, name):
        """Start learning; returns an error text or None."""
        name = clean_name(name)
        if name is None:
            return "a name has 1 to 32 letters, digits, spaces or hyphens"
        with self._lock:
            if name not in self._objects and len(self._objects) >= MAX_OBJECTS:
                return "at most %d learned objects" % MAX_OBJECTS
            self._learning = {"name": name, "views": [], "background": [], "at": None}
        return None

    def forget(self, name):
        with self._lock:
            if self._learning and self._learning["name"] == name:
                self._learning = None
            self._hits.pop(name, None)
            if self._objects.pop(name, None) is not None:
                self._save()

    def status(self):
        with self._lock:
            learning = self._learning
            return {"objects": [{"name": n, "views": len(o["views"])} for n, o in sorted(self._objects.items())],
                    "learning": learning["name"] if learning else None,
                    "progress": round(len(learning["views"]) / LEARN_VIEWS, 2) if learning else None,
                    "error": self.error}

    @property
    def active(self):
        return bool(self._objects or self._learning)

    # --- inference thread ---

    def step(self, rgb, boxes, now):
        """One cut-out of this frame. boxes: what the object detector found (no people).
        Returns (ms or None, True if status() changed)."""
        with self._lock:
            learning = self._learning
        if learning is not None:
            return self._learn_step(learning, rgb, now)
        if not self._objects:
            return None, False
        if not self._queue:
            with self._lock:
                self._queue.extend(h["box"] for h in self._hits.values())
            self._queue.extend(around(b, self.aspect) for b in boxes[:5])
            self._queue.extend(tiles(self.aspect))
        box = self._queue.popleft()
        vector, ms = self.embedder.embed(cut(rgb, box))
        self._compare(unit(vector), box, now)
        return ms, False

    def _learn_step(self, learning, rgb, now):
        beside_boxes = beside(self.aspect)
        if len(learning["background"]) < len(beside_boxes):
            vector, ms = self.embedder.embed(cut(rgb, beside_boxes[len(learning["background"])]))
            learning["background"].append(unit(vector))
            return ms, False
        if learning["at"] is not None and now - learning["at"] < LEARN_EVERY_S:
            return None, False
        learning["at"] = now
        vector, ms = self.embedder.embed(cut(rgb, square(0.5, 0.5, CENTRE, self.aspect)))
        learning["views"].append(unit(vector))
        if len(learning["views"]) >= LEARN_VIEWS:
            with self._lock:
                if self._learning is learning:         # not forgotten or restarted meanwhile
                    old = self._objects.get(learning["name"], {"views": [], "background": []})
                    self._objects[learning["name"]] = {key: (old[key] + learning[key])[-MAX_VIEWS:] for key in old}
                    self._learning = None
                    self._save()
            self._queue.clear()
        return ms, True

    def similarity(self, vector):
        """{name: similarity} of the learned objects this vector may be, best first."""
        found = {}
        for name, o in self._objects.items():
            threshold = self.threshold - (KEEP if name in self._hits else 0.0)
            score = max((float(vector @ v) for v in o["views"]), default=-1.0)
            background = max((float(vector @ v) for v in o["background"]), default=-1.0)
            if score >= threshold and score >= background + MARGIN:
                found[name] = score
        return dict(sorted(found.items(), key=lambda item: -item[1]))

    def _compare(self, vector, box, now):
        with self._lock:
            found = self.similarity(vector)
            for name, hit in list(self._hits.items()):
                if now - hit["at"] > HOLD_S or (hit["box"] == box and name not in found):
                    del self._hits[name]                   # gone, or moved: the search squares find it again
            if not found:
                return
            name, score = next(iter(found.items()))        # one cut-out is one thing
            hit = self._hits.get(name)
            if hit is None:
                hit = self._hits[name] = {"box": box, "score": score, "at": now, "count": 1}
                self._queue.extendleft(reversed(inner(box, self.aspect)))
                return
            hit["count"] += 1
            hit["at"] = now
            if box == hit["box"]:
                hit["score"] = score
            elif score > hit["score"]:
                hit.update(box=box, score=score)

    def objects(self, now):
        """The learned objects in view, as the detector's objects plus learned: true."""
        with self._lock:
            return [{"label": name, "score": round(hit["score"], 3), "box": [round(float(v), 4) for v in hit["box"]],
                     "learned": True}
                    for name, hit in self._hits.items() if now - hit["at"] <= HOLD_S and hit["count"] >= CONFIRM]
