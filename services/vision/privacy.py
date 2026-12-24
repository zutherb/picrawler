"""Face blurring for the camera stream.

The inference thread feeds face boxes found on the lores frame into
`FaceBlur.update()`; the camera calls `FaceBlur.apply()` on every main frame
before it is JPEG-encoded, so no unblurred frame leaves the vision service.
Both streams show the same field of view, so normalized boxes map directly.

Faces the face model misses (too close, tilted, cut off by the frame edge)
are often still found as "person" by the object detector. Those boxes go
into `FaceBlur.update_people()`. The head end of each (`head_region`) is
blurred too, unless there is only one person and the head is known better:
from a face that belongs to them, or from the keypoints of the pose network
(`update_heads()`).

Fail-closed: while blurring is on but no face detection has run for
`stale_s` (no detector, TPU error, start-up), whole frames are blanked
instead of streamed unblurred.

numpy only, no OpenCV.
"""
import threading

import numpy as np


MIN_HEAD = 0.07           # smallest height of a head, as share of the longer side of the person's box
MAX_CELLS = 8             # a box gets at most this many cells across its shorter side


def pixelate(img, boxes, block=16, max_cells=MAX_CELLS):
    """Coarsen each normalized [x0, y0, x1, y1] box of an HxWxC image in place.

    Every cell becomes its mean colour; cells cut off at the box edge are
    padded from the edge, so no original pixel survives. Cells are `block`
    pixels, larger for big boxes (a face filling the frame would still be
    recognizable in 16 px cells): at most `max_cells` across the shorter side.
    """
    h, w = img.shape[:2]
    for x0, y0, x1, y1 in boxes:
        c0, c1 = max(0, int(x0 * w)), min(w, int(np.ceil(x1 * w)))
        r0, r1 = max(0, int(y0 * h)), min(h, int(np.ceil(y1 * h)))
        if c1 <= c0 or r1 <= r0:
            continue
        region = img[r0:r1, c0:c1]
        rh, rw = region.shape[:2]
        size = max(block, -(-min(rh, rw) // max_cells))
        ph, pw = -rh % size, -rw % size
        padded = np.pad(region, ((0, ph), (0, pw), (0, 0)), mode="edge")
        gh, gw = padded.shape[0] // size, padded.shape[1] // size
        means = padded.reshape(gh, size, gw, size, -1).mean(axis=(1, 3)).astype(img.dtype)
        coarse = np.repeat(np.repeat(means, size, axis=0), size, axis=1)
        region[...] = coarse[:rh, :rw]


def expand(box, margin):
    """Grow a normalized box by `margin` of its size on every side, clipped to 0..1."""
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * margin, (y1 - y0) * margin
    return [max(0.0, x0 - dx), max(0.0, y0 - dy), min(1.0, x1 + dx), min(1.0, y1 + dy)]


def head_region(box, aspect):
    """Where the head of a detected person is: the top of the box, as tall as
    the box is wide (in pixels; `aspect` = frame width / height). A standing
    person gives the top third or so, a close-up the whole box."""
    x0, y0, x1, y1 = box
    return [x0, y0, x1, min(y1, y0 + (x1 - x0) * aspect)]


def belongs(head, person, aspect):
    """Can this face or head be the one of this person? Its middle has to be in the
    head end of the person's box, and it must not be tiny for the person's size
    (a false alarm on a shirt would leave the real face visible)."""
    x, y = (head[0] + head[2]) / 2, (head[1] + head[3]) / 2
    x0, y0, x1, y1 = head_region(person, aspect)
    size = max((person[2] - person[0]) * aspect, person[3] - person[1])
    return x0 <= x <= x1 and y0 <= y <= y1 and head[3] - head[1] >= MIN_HEAD * size


def head_known(people, heads, aspect):
    """Is it enough to blur these heads? Only with a single person in the frame:
    the box of one person often covers the face of another one nobody found."""
    return len(people) == 1 and any(belongs(h, people[0], aspect) for h in heads)


class Letterbox:
    """Lores frame (full field of view, squeezed to any shape) -> model input
    with the camera's true aspect ratio, black bars, and the way back for boxes.

    The lores stream is e.g. 300x300 for a 16:9 sensor crop, so faces in it
    are squeezed; face models expect undistorted faces.
    """

    def __init__(self, aspect, size):
        tw, th = size
        if aspect >= tw / th:
            w, h = tw, max(1, round(tw / aspect))
        else:
            w, h = max(1, round(th * aspect)), th
        self.size, self.w, self.h = (tw, th), w, h
        self.x0, self.y0 = (tw - w) // 2, (th - h) // 2

    def __call__(self, rgb):
        tw, th = self.size
        ys = (np.arange(self.h) * rgb.shape[0] // self.h).clip(0, rgb.shape[0] - 1)
        xs = (np.arange(self.w) * rgb.shape[1] // self.w).clip(0, rgb.shape[1] - 1)
        out = np.zeros((th, tw, 3), dtype=np.uint8)
        out[self.y0:self.y0 + self.h, self.x0:self.x0 + self.w] = rgb[ys][:, xs]
        return out

    def unmap(self, box):
        """Normalized box in the model input -> normalized box in the camera frame."""
        tw, th = self.size
        x0, y0, x1, y1 = box

        def fx(v):
            return min(1.0, max(0.0, (v * tw - self.x0) / self.w))

        def fy(v):
            return min(1.0, max(0.0, (v * th - self.y0) / self.h))

        return [fx(x0), fy(y0), fx(x1), fy(y1)]


class FaceBlur:
    """Thread-safe state between the inference thread and the camera thread.

    enabled   blur faces at all (False: frames pass unchanged)
    margin    grow every face box by this share of its size on each side
    hold_s    keep blurring a face this long after it was last seen
              (covers missed detections and the lag behind fast motion)
    stale_s   blank whole frames when no face detection ran for this long
    block     pixel block size in the main frame
    people    also blur the head end of people the object detector finds
              (a single person's only while no face or pose tells where the head is)
    aspect    frame width / height (for head_region)
    """

    def __init__(self, enabled=True, margin=0.3, hold_s=0.5, stale_s=1.0, block=16, people=True, aspect=16 / 9):
        self.enabled = enabled
        self.people = people
        self.aspect = aspect
        self.margin = margin
        self.hold_s = hold_s
        self.stale_s = stale_s
        self.block = block
        self._lock = threading.Lock()
        self._faces = []          # [(box, last_seen)]
        self._heads = []          # [(box, last_seen)] from the pose network
        self._people = []         # [(boxes of one frame, last_seen)] from the object detector
        self._ran_at = None       # last successful face detection
        self.faces = 0            # faces found in the last detection
        self.blanked = False      # last apply() blanked the frame

    def set_enabled(self, enabled):
        with self._lock:
            self.enabled = bool(enabled)
            if not self.enabled:
                self._faces, self._heads, self._people, self._ran_at, self.faces = [], [], [], None, 0

    def expire(self):
        """Blank the frames until the face detection has run again."""
        with self._lock:
            self._ran_at = None

    def update(self, boxes, now):
        """Faces of one detection run (normalized boxes in the camera frame)."""
        with self._lock:
            kept = [(b, seen) for b, seen in self._faces if now - seen < self.hold_s]
            self._faces = kept + [(expand(b, self.margin), now) for b in boxes]
            self._ran_at = now
            self.faces = len(boxes)

    def update_people(self, boxes, now):
        """People of one object detection run (normalized boxes in the camera frame)."""
        with self._lock:
            if not self.enabled or not self.people:
                return
            kept = [(p, seen) for p, seen in self._people if now - seen < self.hold_s]
            self._people = kept + [(list(boxes), now)]

    def update_heads(self, boxes, now):
        """Heads of one run of the pose network (normalized boxes in the camera frame)."""
        with self._lock:
            if not self.enabled or not self.people:
                return
            kept = [(b, seen) for b, seen in self._heads if now - seen < self.hold_s]
            self._heads = kept + [(expand(b, self.margin), now) for b in boxes]

    def plan(self, now):
        """('pass' | 'blank' | 'blur', boxes) for a frame taken at `now`."""
        with self._lock:
            if not self.enabled:
                return "pass", []
            if self._ran_at is None or now - self._ran_at > self.stale_s:
                return "blank", []
            heads = [b for b, seen in self._faces + self._heads if now - seen < self.hold_s]
            unknown = [p for people, seen in self._people if now - seen < self.hold_s
                       if not head_known(people, heads, self.aspect) for p in people]
            return "blur", heads + [expand(head_region(p, self.aspect), self.margin / 2) for p in unknown]

    def apply(self, img, now):
        """Blur (or blank) one HxWxC frame in place. Returns the action taken."""
        action, boxes = self.plan(now)
        if action == "blank":
            img[...] = 0
        elif boxes:
            pixelate(img, boxes, self.block)
        self.blanked = action == "blank"
        return action
