"""Body keypoints of one person: MoveNet Lightning on the Edge TPU.

Output: 17 points [x, y, score] in COCO order, normalized to the camera
frame, x to the right and y down. Only facts leave this service
(sensor/vision/pose); what a gesture is decides services/arbiter/gestures.py.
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


class TpuPose:
    """MoveNet single pose: uint8 frame in, [1, 1, 17, (y, x, score)] out."""

    tpu = True

    def __init__(self, model_path, aspect):
        self.interpreter, self.backend = _make_interpreter(model_path)
        self.interpreter.allocate_tensors()
        inp = self.interpreter.get_input_details()[0]
        self._input_index = inp["index"]
        self._output_index = self.interpreter.get_output_details()[0]["index"]
        self._letterbox = Letterbox(aspect, (int(inp["shape"][2]), int(inp["shape"][1])))

    def estimate(self, rgb):
        """(keypoints, ms) of the clearest person in a lores frame."""
        import numpy as np
        started = time.perf_counter()
        self.interpreter.set_tensor(self._input_index, np.expand_dims(self._letterbox(rgb), 0))
        self.interpreter.invoke()
        rows = self.interpreter.get_tensor(self._output_index).reshape(-1, 3)
        ms = (time.perf_counter() - started) * 1000
        return to_keypoints(rows, self._letterbox), ms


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
    when the face model misses the face (in mode pose no object detector
    finds people). Shaped for FaceBlur.update_people()."""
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
        raise DetectorUnavailable("no pose model for the Hailo-10H yet")
    return TpuPose(model_path, aspect)


class FakePose:
    """Somebody who raises an arm, then waves (for --fake). Takes any frame."""

    backend = "fake"
    tpu = True

    def __init__(self):
        self._t0 = time.monotonic()

    def estimate(self, rgb):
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
