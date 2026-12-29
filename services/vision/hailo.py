"""Vision models on a Hailo-10H (HailoRT 5, package python3-h10-hailort).

Same interfaces as the Edge TPU classes: detect(rgb) -> (objects, ms) and
predict(rgb) -> (relative inverse depth, ms). Chosen by the model file: a
.hef runs here (inference.make_detector). Not yet run on real hardware; the
tensor shapes and scales come from the v5.1.0 model zoo files. See
docs/hailo-10h.md and spikes/hailo/check.py.
"""
import os
import threading
import time

import numpy as np

from .inference import DetectorUnavailable, load_labels

TIMEOUT_MS = 2000
GROUP_ID = "SHARED"       # one device for all models; hailo-ollama can join the same group
_device = None
_loaded = {}              # model file name -> bytes the card's used memory grew by while it loaded
_device_lock = threading.Lock()


def _shared_device():
    """One VDevice per process: its scheduler interleaves the models."""
    global _device
    with _device_lock:
        if _device is None:
            from hailo_platform import VDevice
            params = VDevice.create_params()
            params.group_id = GROUP_ID
            _device = VDevice(params)
        return _device


def card_stats():
    """Temperature (C) and memory (bytes) of the card for the System tab; {} before a model runs on it."""
    if _device is None:
        return {}
    device = _device.get_physical_devices()[0]      # keep it: its control dies with it
    control = device.control
    stats = {"tpu_temp": round(control.get_chip_temperature().ts0_temperature, 1)}
    perf = control.query_performance_stats()
    if perf.ram_size_total > 0:                # kB
        stats.update(tpu_mem_used=perf.ram_size_used * 1024, tpu_mem_total=perf.ram_size_total * 1024,
                     tpu_models=[{"name": n, "bytes": b} for n, b in _loaded.items()])
    return stats


def _memory_used():
    """Used memory of the card in bytes, None if it does not say."""
    try:
        return card_stats().get("tpu_mem_used")
    except Exception:             # noqa: BLE001 - only numbers for the System tab
        return None


class HefModel:
    """One network: run(uint8 frame) -> {output name: float array, or per-class list for NMS}."""

    def __init__(self, path):
        try:
            from hailo_platform import FormatType
            device = _shared_device()
            before = _memory_used()
            model = device.create_infer_model(path)
            for name in model.output_names:
                model.output(name).set_format_type(FormatType.FLOAT32)
            self._configured = model.configure()
        except Exception as e:     # HailoRTException derives from Exception; no package, no device, wrong HEF
            raise DetectorUnavailable("hailo: %s" % e) from e
        # HailoRT has no per-model number; a language model loading in the same second would be counted here
        after = _memory_used()
        if before is not None and after is not None:
            _loaded[os.path.basename(path)] = max(0, after - before)
        self._model = model
        self.input_shape = tuple(int(n) for n in model.input().shape)     # (h, w, 3)
        self._outputs = {n: tuple(model.output(n).shape) for n in model.output_names}

    def run(self, frame):
        bindings = self._configured.create_bindings()
        # HailoRT 5.3 refuses read-only arrays; a decoded frame often is one
        bindings.input().set_buffer(np.require(frame, np.uint8, ("C", "W")))
        for name, shape in self._outputs.items():
            bindings.output(name).set_buffer(np.empty(shape, dtype=np.float32))
        self._configured.run([bindings], TIMEOUT_MS)
        return {name: bindings.output(name).get_buffer() for name in self._outputs}


def resize(rgb, height, width):
    """Nearest neighbour; the lores frame may be smaller than the model's input."""
    h, w = rgb.shape[:2]
    if (h, w) == (height, width):
        return rgb
    return rgb[np.arange(height) * h // height][:, np.arange(width) * w // width]


def to_object(label, score, x0, y0, x1, y1):
    box = [round(min(1.0, max(0.0, float(v))), 4) for v in (x0, y0, x1, y1)]
    return {"label": label, "score": round(float(score), 3), "box": box}


def coco80(labels):
    """Coral's label file has 90 lines, "n/a" for COCO's unused ids; YOLO counts the 80 real ones through."""
    return [labels[k] for k in sorted(labels) if labels[k] != "n/a"]


def nms_objects(classes, labels, threshold):
    """HAILO_NMS_BY_CLASS (per class [n, (y0, x0, y1, x1, score)], normalized) -> objects."""
    objects = []
    for index, rows in enumerate(classes):
        for y0, x0, y1, x1, score in np.asarray(rows).reshape(-1, 5):
            if score >= threshold:
                objects.append(to_object(labels[index] if index < len(labels) else str(index), score, x0, y0, x1, y1))
    return sorted(objects, key=lambda o: -o["score"])


def scrfd_boxes(outputs, size, threshold):
    """SCRFD: per stride a [n, n, 2] score map (already 0..1) and [n, n, 8]
    distances left/top/right/bottom in strides, two anchors per cell.
    Returns (boxes [k, (x0, y0, x1, y1)] normalized, scores [k])."""
    maps = {}
    for out in outputs:
        maps.setdefault(out.shape[0], {})[out.shape[-1]] = out     # 2 scores, 8 box, 20 landmarks
    boxes, scores = [], []
    for n, m in maps.items():
        stride = size / n
        rows, cols, anchors = np.nonzero(m[2] >= threshold)
        d = m[8].reshape(n, n, 2, 4)[rows, cols, anchors]
        centre = np.stack([cols, rows], axis=1).astype(np.float32)
        boxes.append(np.concatenate([centre - d[:, :2], centre + d[:, 2:]], axis=1) * stride / size)
        scores.append(m[2][rows, cols, anchors])
    return np.concatenate(boxes), np.concatenate(scores)


def nms(boxes, scores, iou=0.4):
    """Indices to keep, best first."""
    order, keep = np.argsort(-scores), []
    area = np.prod(np.clip(boxes[:, 2:] - boxes[:, :2], 0, None), axis=1)
    while order.size:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        overlap = np.prod(np.clip(np.minimum(boxes[best, 2:], boxes[rest, 2:])
                                  - np.maximum(boxes[best, :2], boxes[rest, :2]), 0, None), axis=1)
        order = rest[overlap <= iou * (area[best] + area[rest] - overlap)]
    return keep


class _Detector:
    backend = "hailo"
    tpu = True            # "an accelerator does the work", the status field's old name

    def __init__(self, model_path, threshold, max_objects, model=None):
        self.model = model or HefModel(model_path)
        height, width = self.model.input_shape[:2]
        self.input_size = (width, height)
        self.threshold, self.max_objects = threshold, max_objects

    def detect(self, rgb):
        started = time.perf_counter()
        out = self.model.run(resize(rgb, self.input_size[1], self.input_size[0]))
        objects = self.objects(list(out.values()))
        return objects[:self.max_objects], (time.perf_counter() - started) * 1000


class HailoDetector(_Detector):
    """YOLOv8 or SSD with HailoRT's built-in postprocessing.

    true_shape: YOLO is trained on undistorted pictures with bars, SSD on squeezed ones. With the
    squeezed lores frame YOLO took two office chairs for a refrigerator; undistorted it finds 50 instead
    of 41 % of the things in 128 COCO pictures in a 16:9 frame, with fewer wrong ones (2026-12-29)."""

    def __init__(self, model_path, labels_path=None, threshold=0.4, max_objects=10, model=None):
        super().__init__(model_path, threshold, max_objects, model)
        labels = load_labels(labels_path) if labels_path else {}
        self.labels = coco80(labels)
        self.true_shape = min(self.input_size) >= 512
        # SSD from the TF zoo counts COCO's 90 ids, gaps included, like the Coral's label file
        self.labels90 = [labels.get(i, str(i)) for i in range(max(labels, default=-1) + 1)]

    def objects(self, outputs):
        classes = outputs[0]
        return nms_objects(classes, self.labels90 if len(classes) > 80 else self.labels, self.threshold)


class HailoFaceDetector(_Detector):
    """SCRFD faces."""

    def __init__(self, model_path, threshold=0.5, max_objects=20, model=None):
        super().__init__(model_path, threshold, max_objects, model)

    def objects(self, outputs):
        boxes, scores = scrfd_boxes(outputs, self.input_size[0], self.threshold)
        return [to_object("face", scores[i], *boxes[i]) for i in nms(boxes, scores)]


class HailoDepth:
    """SC-DepthV3 behind TpuDepth's interface (square frames in and out).

    Its raw output x means depth = 1 / (10 * sigmoid(x) + 0.009), so the
    relative inverse depth DepthEstimator wants is the denominator."""

    backend = "hailo"
    tpu = True

    def __init__(self, model_path, model=None):
        self.model = model or HefModel(model_path)
        self.size = min(self.model.input_shape[:2])

    def predict(self, rgb):
        started = time.perf_counter()
        height, width = self.model.input_shape[:2]
        raw = next(iter(self.model.run(resize(rgb, height, width)).values())).reshape(height, width)
        inverse = 10.0 / (1.0 + np.exp(-raw)) + 0.009
        return resize(inverse, self.size, self.size), (time.perf_counter() - started) * 1000


def heatmap_keypoints(heat):
    """[h, w, 17] heatmaps (MSPN, ViTPose) -> 17 rows (y, x, score) normalized
    to the model input: the peak, moved a quarter cell towards the higher
    neighbour as mmpose does; the score is the peak's height."""
    h, w, joints = heat.shape
    flat = heat.reshape(-1, joints)
    peaks = flat.argmax(axis=0)
    rows = []
    for k, index in enumerate(peaks):
        y, x = divmod(int(index), w)
        fx, fy = float(x), float(y)
        if 0 < x < w - 1:
            fx += 0.25 * np.sign(heat[y, x + 1, k] - heat[y, x - 1, k])
        if 0 < y < h - 1:
            fy += 0.25 * np.sign(heat[y + 1, x, k] - heat[y - 1, x, k])
        rows.append((fy / h, fx / w, float(flat[index, k])))
    return rows


class HailoPose:
    """Top-down pose (MSPN or ViTPose, 192x256 in, 48x64x17 heatmaps out)
    behind TpuPose's interface: the person is cut out (pose.Crop) in the
    input's 3:4 shape."""

    backend = "hailo"
    tpu = True

    def __init__(self, model_path, aspect, model=None):
        from .privacy import Letterbox
        self.model = model or HefModel(model_path)
        height, width = self.model.input_shape[:2]
        self._aspect, self._size = aspect, (width, height)
        self._letterbox = Letterbox(aspect, self._size)

    def estimate(self, rgb, box=None):
        """(keypoints, ms) of the person in `box`, without one of the clearest person in the lores frame."""
        from .pose import Crop, to_keypoints
        started = time.perf_counter()
        view = Crop(box, self._aspect, self._size) if box else self._letterbox
        heat = next(iter(self.model.run(view(rgb)).values()))
        rows = heatmap_keypoints(np.asarray(heat).reshape(heat.shape[-3:]))
        return to_keypoints(rows, view), (time.perf_counter() - started) * 1000


class HailoEmbedder:
    """Image encoder (TinyCLIP): picture -> vector, for the learned objects (imprint.py)."""

    backend = "hailo"

    def __init__(self, model_path, model=None):
        self.name = os.path.basename(model_path)
        self.model = model or HefModel(model_path)

    def embed(self, rgb):
        started = time.perf_counter()
        height, width = self.model.input_shape[:2]
        vector = next(iter(self.model.run(resize(rgb, height, width)).values()))
        return np.asarray(vector, np.float32).ravel(), (time.perf_counter() - started) * 1000
