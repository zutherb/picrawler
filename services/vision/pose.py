"""Body keypoints of one person: MoveNet (Thunder) on the Edge TPU, or a
top-down heatmap model (MSPN, ViTPose) on the Hailo-10H (hailo.HailoPose).

Output: 17 points [x, y, score] in COCO order, normalized to the camera
frame, x to the right and y down. Only facts leave this service
(sensor/vision/pose); what a gesture is decides services/arbiter/gestures.py.
The network gets the person cut out of the frame, not the whole picture:
on 300 COCO images with one person, brought to the camera's 16:9 and
300 x 300, Thunder found 69 % of the hands of small people (below 60 % of
the picture height) that way and misplaced 4 %, against 52 % and 16 % on
the whole picture (Lightning on the whole picture: 30 % and 25 %).
Needs numpy.
"""
import math
import time

from .inference import DetectorUnavailable, _make_interpreter
from .privacy import Letterbox

KEYPOINTS = ("nose", "left eye", "right eye", "left ear", "right ear", "left shoulder", "right shoulder",
             "left elbow", "right elbow", "left wrist", "right wrist", "left hip", "right hip",
             "left knee", "right knee", "left ankle", "right ankle")
MIN_SCORE = 0.3          # a point below this is a guess
MIN_POINTS = 5           # fewer points above it: nobody there
CROP_MARGIN = 1.6        # side of the cut-out / longer side of the person box: raised hands stick out of it
SAME_PERSON = 0.2        # overlap (IoU) with the box followed so far


class Crop:
    """A cut-out with the model input's shape (in true pixels, a square for
    MoveNet, 3:4 for the Hailo's 192x256 models) around a normalized box, as
    model input, and the way back. Same interface as Letterbox; what lies
    outside the frame is black."""

    def __init__(self, box, aspect, size, margin=CROP_MARGIN):
        x0, y0, x1, y1 = box
        tw, th = size
        self.aspect, self.size = aspect, size
        # in picture heights; side_w / side_h = tw / th
        self.side_h = max(0.05, margin * max((x1 - x0) * aspect * th / tw, y1 - y0))
        self.side_w = self.side_h * tw / th
        self.side = self.side_h
        self.left = (x0 + x1) / 2 * aspect - self.side_w / 2
        self.top = (y0 + y1) / 2 - self.side_h / 2

    def __call__(self, rgb):
        import numpy as np
        tw, th = self.size
        h, w = rgb.shape[:2]
        xs = np.floor((self.left + (np.arange(tw) + 0.5) * self.side_w / tw) / self.aspect * w).astype(int)
        ys = np.floor((self.top + (np.arange(th) + 0.5) * self.side_h / th) * h).astype(int)
        out = rgb[ys.clip(0, h - 1)][:, xs.clip(0, w - 1)]
        out[(ys < 0) | (ys >= h)] = 0
        out[:, (xs < 0) | (xs >= w)] = 0
        return out

    def unmap(self, box):
        x0, y0, x1, y1 = box

        def fx(v):
            return min(1.0, max(0.0, (self.left + v * self.side_w) / self.aspect))

        def fy(v):
            return min(1.0, max(0.0, self.top + v * self.side_h))

        return [fx(x0), fy(y0), fx(x1), fy(y1)]


def overlap(a, b):
    """Intersection over union of two boxes."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    both = w * h
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


def choose_person(people, last=None):
    """Whose pose to look at: the one followed so far while still there, else the largest box."""
    if not people:
        return last
    if last is not None:
        best = max(people, key=lambda b: overlap(b, last))
        if overlap(best, last) >= SAME_PERSON:
            return best
    return max(people, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))


class TpuPose:
    """MoveNet single pose: uint8 frame in, [1, 1, 17, (y, x, score)] out."""

    tpu = True

    def __init__(self, model_path, aspect):
        self.interpreter, self.backend = _make_interpreter(model_path)
        self.interpreter.allocate_tensors()
        inp = self.interpreter.get_input_details()[0]
        self._input_index = inp["index"]
        self._output_index = self.interpreter.get_output_details()[0]["index"]
        self._aspect, self._size = aspect, (int(inp["shape"][2]), int(inp["shape"][1]))
        self._letterbox = Letterbox(aspect, self._size)

    def estimate(self, rgb, box=None):
        """(keypoints, ms) of the person in `box`, without one of the clearest person in the lores frame."""
        import numpy as np
        started = time.perf_counter()
        view = Crop(box, self._aspect, self._size) if box else self._letterbox
        self.interpreter.set_tensor(self._input_index, np.expand_dims(view(rgb), 0))
        self.interpreter.invoke()
        rows = self.interpreter.get_tensor(self._output_index).reshape(-1, 3)
        ms = (time.perf_counter() - started) * 1000
        return to_keypoints(rows, view), ms


def to_keypoints(rows, letterbox):
    """(y, x, score) in the model's input -> [x, y, score] in the camera frame."""
    points = []
    for y, x, score in rows:
        fx, fy = letterbox.unmap([float(x), float(y)] * 2)[:2]
        points.append([round(fx, 4), round(fy, 4), round(float(score), 3)])
    return points


def person_score(keypoints):
    """Mean score of the points that are there, 0.0 when that is nobody."""
    good = [p[2] for p in keypoints if p[2] >= MIN_SCORE]
    return round(sum(good) / len(good), 3) if len(good) >= MIN_POINTS else 0.0


def head_box(keypoints, aspect):
    """A square (in pixels) around the head, or None: what the stream blurs
    when the face model misses the face, for FaceBlur.update_heads()."""
    head = [p for p in keypoints[:5] if p[2] >= MIN_SCORE]
    if not head:
        return None
    cx, cy = sum(p[0] for p in head) / len(head), sum(p[1] for p in head) / len(head)
    reach = [2.5 * max(abs(p[0] - cx) for p in head), 0.08]
    left, right = keypoints[5], keypoints[6]
    if min(left[2], right[2]) >= MIN_SCORE:
        reach.append(0.8 * abs(left[0] - right[0]))
    half = max(reach) / 2
    return [max(0.0, cx - half), max(0.0, cy - half * aspect), min(1.0, cx + half), min(1.0, cy + half * aspect)]


def make_pose(model_path, aspect):
    if model_path.endswith(".hef"):
        from .hailo import HailoPose
        return HailoPose(model_path, aspect)
    return TpuPose(model_path, aspect)


class FakePose:
    """Somebody who raises an arm, then waves (for --fake). Takes any frame."""

    backend = "fake"
    tpu = True

    def __init__(self):
        self._t0 = time.monotonic()

    def estimate(self, rgb, box=None):
        t = (time.monotonic() - self._t0) % 20
        points = [[0.5, 0.2, 0.8], [0.52, 0.18, 0.8], [0.48, 0.18, 0.8], [0.54, 0.2, 0.7], [0.46, 0.2, 0.7],
                  [0.58, 0.4, 0.9], [0.42, 0.4, 0.9], [0.62, 0.55, 0.8], [0.38, 0.55, 0.8],
                  [0.62, 0.7, 0.8], [0.38, 0.7, 0.8], [0.55, 0.75, 0.8], [0.45, 0.75, 0.8],
                  [0.55, 0.9, 0.5], [0.45, 0.9, 0.5], [0.55, 1.0, 0.2], [0.45, 1.0, 0.2]]
        if 4 < t < 7:
            points[8], points[10] = [0.4, 0.25, 0.8], [0.4, 0.08, 0.8]
        elif 12 < t < 15:
            points[8], points[10] = [0.36, 0.45, 0.8], [round(0.36 + 0.06 * math.sin(t * 8), 4), 0.28, 0.8]
        return points, 7.0
