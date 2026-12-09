"""Recognizing places from the camera, to continue a saved map after a restart.

The vision service publishes a place descriptor about once a second
(sensor/vision/place): the frame shrunk to a small grey thumbnail,
patch-normalized and scaled to int8, so lighting changes matter less and
nothing in it is recognizable as a person. While the crawler stands still
the mapper keeps such descriptors as *places* with their pose.

After a restart the pose starts at zero again. Whenever the crawler stands
still, its view is compared with the saved places (cosine similarity). A
place counts as recognized when the best match is clearly good, clearly
better than any place elsewhere, and the same place wins several times in
a row; then the session's map is moved into the saved map's frame
(rigid_transform) and mapping continues there.

A Wi-Fi fingerprint (wifi.py) stored with each place vetoes camera
matches that are in a different room as far as the access points go.

Pure Python, no numpy: a few hundred places of a few hundred values each
is fast enough at 1 Hz.
"""
import math
import operator

from . import wifi

MAX_PLACES = 400
NEW_PLACE_CM = 30.0           # a new place needs this distance from known ones...
NEW_PLACE_DEG = 30.0          # ...or this much turn
MATCH_MIN = 0.75              # cosine similarity a recognized place needs (other rooms: about 0)
MATCH_MARGIN = 0.05           # ahead of the best place farther than ELSEWHERE_CM
ELSEWHERE_CM = 50.0
CONFIRM = 3                   # the same place wins this many times in a row
SHORTLIST = 12                # places compared shift-tolerant (the rest only plainly)


def similarity(a, b):
    """Cosine similarity of two equally long int vectors (0 when one is flat)."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(map(operator.mul, a, b))
    na = math.sqrt(sum(map(operator.mul, a, a)))
    nb = math.sqrt(sum(map(operator.mul, b, b)))
    return dot / (na * nb) if na and nb else 0.0


def shifted_similarity(a, b, width=32, max_shift=2):
    """Best cosine similarity of two row-major width-wide descriptors over horizontal shifts of
    up to max_shift columns (the crawler facing a few degrees differently), overlap only."""
    if len(a) != len(b) or not a or len(a) % width:
        return 0.0
    rows = len(a) // width
    best = -1.0
    for shift in range(-max_shift, max_shift + 1):
        lo, hi = max(0, shift), width + min(0, shift)
        xa = [a[r * width + c] for r in range(rows) for c in range(lo, hi)]
        xb = [b[r * width + c - shift] for r in range(rows) for c in range(lo, hi)]
        best = max(best, similarity(xa, xb))
    return best


def turn_between(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


def valid_descriptor(desc):
    return isinstance(desc, list) and 16 <= len(desc) <= 4096 and all(
        isinstance(v, int) and not isinstance(v, bool) for v in desc)


class Places:
    """Places of one map: [{"x", "y", "h", "d"}] in that map's frame."""

    def __init__(self, places=None):
        self.items = [p for p in (places or []) if self._ok(p)]

    @staticmethod
    def _ok(p):
        return isinstance(p, dict) and all(isinstance(p.get(k), (int, float)) for k in ("x", "y", "h")) \
            and valid_descriptor(p.get("d"))

    def add(self, x, y, heading, desc, fingerprint=None):
        """Keep this view unless a known place is near and looks the same way. True when added."""
        for p in self.items:
            if math.hypot(p["x"] - x, p["y"] - y) < NEW_PLACE_CM and turn_between(p["h"], heading) < NEW_PLACE_DEG:
                return False
        place = {"x": round(x, 1), "y": round(y, 1), "h": round(heading, 1), "d": list(desc)}
        if fingerprint:
            place["w"] = dict(fingerprint)
        self.items.append(place)
        if len(self.items) > MAX_PLACES:
            self.items.pop(0)
        return True

    def best(self, desc):
        """(place, similarity, margin) of the best match, or None. margin: lead over the best
        place farther than ELSEWHERE_CM from it (a whole similarity when there is none)."""
        if not self.items:
            return None
        # plain similarity for all, the shift-tolerant one for the best few (and what they compete with)
        rough = sorted(((similarity(desc, p["d"]), i) for i, p in enumerate(self.items)), reverse=True)
        scored = [(shifted_similarity(desc, self.items[i]["d"]), self.items[i]) for _, i in rough[:SHORTLIST]]
        scored += [(sim, self.items[i]) for sim, i in rough[SHORTLIST:]]
        sim, place = max(scored, key=lambda s: s[0])
        others = [s for s, p in scored if math.hypot(p["x"] - place["x"], p["y"] - place["y"]) > ELSEWHERE_CM]
        return place, sim, sim - max(others) if others else 1.0

    def transformed(self, transform):
        out = Places()
        for p in self.items:
            x, y, h = transform(p["x"], p["y"], p["h"])
            out.items.append(dict(p, x=round(x, 1), y=round(y, 1), h=round(h, 1)))
        return out


class Recognizer:
    """Feeds views until one saved place is recognized CONFIRM times in a row."""

    def __init__(self, places):
        self.places = places
        self._streak = []
        self.vetoed = 0                       # camera matches the Wi-Fi fingerprint rejected

    def feed(self, desc, fingerprint=None):
        """The recognized place (dict) once confirmed, else None. fingerprint: the current Wi-Fi
        fingerprint (or None); a place whose stored one clearly differs is not accepted."""
        hit = self.places.best(desc)
        if hit is None or hit[1] < MATCH_MIN or hit[2] < MATCH_MARGIN:
            self._streak = []
            return None
        place = hit[0]
        agree = wifi.similarity(fingerprint, place.get("w"))
        if agree is not None and agree < wifi.MIN_SIMILARITY:
            self.vetoed += 1
            self._streak = []
            return None
        if self._streak and math.hypot(self._streak[-1]["x"] - place["x"],
                                       self._streak[-1]["y"] - place["y"]) > NEW_PLACE_CM:
            self._streak = []
        self._streak.append(place)
        if len(self._streak) >= CONFIRM:
            self._streak = []
            return place
        return None


def rigid_transform(from_pose, to_pose):
    """f(x, y, heading) moving the frame where the crawler stands at from_pose (x, y, heading)
    so that it stands at to_pose; heading 0 = +y, left positive."""
    fx, fy, fh = from_pose
    tx, ty, th = to_pose
    turn = math.radians(th - fh)
    c, s = math.cos(turn), math.sin(turn)

    def f(x, y, heading=0.0):
        dx, dy = x - fx, y - fy
        return tx + c * dx - s * dy, ty + s * dx + c * dy, (heading + th - fh) % 360.0
    return f
