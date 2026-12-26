"""Networks on a Rockchip NPU (the Microduck's RK3566), through librknnrt.so.

Same interface as the other detectors: detect(rgb) -> (objects, ms). Chosen by
the model file: a .rknn runs here (inference.make_detector). Several files are
one detector: the duck brings one network per class (duck_detect.rknn,
person_detect.rknn below /opt/robot/detector), each a YOLO head cut to a single
output [1, 4 + classes, N].

The runtime is Rockchip's C library, reached with ctypes: its Python package
(rknn-toolkit-lite2) would add another 100 MB for the same seven calls. Structs
as in rknn_api.h 2.3.2. In the VM (spikes/microduck/vm) a stand-in with the same
calls takes its place.
"""
import ctypes
import os
import time

import numpy as np

from .hailo import resize, to_object
from .inference import DetectorUnavailable, load_labels

LIBRARY = "librknnrt.so"
QUERY_IN_OUT_NUM, QUERY_INPUT_ATTR, QUERY_OUTPUT_ATTR = 0, 1, 2
TYPE_UINT8, FORMAT_NHWC = 3, 1
IOU = 0.45
SAME_IOU = 0.5            # "person" and "duck" on the same spot: one network is wrong, the surer one counts
GREY = 114                # YOLO's letterbox colour


class _Num(ctypes.Structure):
    _fields_ = [("n_input", ctypes.c_uint32), ("n_output", ctypes.c_uint32)]


class _Attr(ctypes.Structure):
    _fields_ = [("index", ctypes.c_uint32), ("n_dims", ctypes.c_uint32), ("dims", ctypes.c_uint32 * 16),
                ("name", ctypes.c_char * 256), ("n_elems", ctypes.c_uint32), ("size", ctypes.c_uint32),
                ("fmt", ctypes.c_uint32), ("type", ctypes.c_uint32), ("qnt_type", ctypes.c_uint32),
                ("fl", ctypes.c_int8), ("zp", ctypes.c_int32), ("scale", ctypes.c_float),
                ("w_stride", ctypes.c_uint32), ("size_with_stride", ctypes.c_uint32),
                ("pass_through", ctypes.c_uint8), ("h_stride", ctypes.c_uint32)]


class _Input(ctypes.Structure):
    _fields_ = [("index", ctypes.c_uint32), ("buf", ctypes.c_void_p), ("size", ctypes.c_uint32),
                ("pass_through", ctypes.c_uint8), ("type", ctypes.c_uint32), ("fmt", ctypes.c_uint32)]


class _Output(ctypes.Structure):
    _fields_ = [("want_float", ctypes.c_uint8), ("is_prealloc", ctypes.c_uint8), ("index", ctypes.c_uint32),
                ("buf", ctypes.c_void_p), ("size", ctypes.c_uint32)]


def load_library(name=LIBRARY):
    try:
        lib = ctypes.CDLL(name)
        context, pointer, uint = ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32
        for function, arguments in (
                ("rknn_init", [ctypes.POINTER(context), pointer, uint, uint, pointer]),
                ("rknn_destroy", [context]),
                ("rknn_query", [context, uint, pointer, uint]),
                ("rknn_inputs_set", [context, uint, pointer]),
                ("rknn_run", [context, pointer]),
                ("rknn_outputs_get", [context, uint, pointer, pointer]),
                ("rknn_outputs_release", [context, uint, pointer])):
            getattr(lib, function).argtypes = arguments
            getattr(lib, function).restype = ctypes.c_int
        return lib
    except (OSError, AttributeError) as e:
        raise DetectorUnavailable("rknn: %s" % e) from e


class RknnModel:
    """One network with one image in and one tensor out: run(uint8 frame) -> float array."""

    def __init__(self, path, library=None):
        self._lib = library or load_library()
        self._context = ctypes.c_uint64()
        with open(path, "rb") as f:
            data = f.read()
        self._check("rknn_init", self._lib.rknn_init(ctypes.byref(self._context), data, len(data), 0, None))
        try:
            number = self._query(QUERY_IN_OUT_NUM, _Num())
            if (number.n_input, number.n_output) != (1, 1):
                raise DetectorUnavailable("%s has %d inputs and %d outputs, 1 and 1 are supported"
                                          % (os.path.basename(path), number.n_input, number.n_output))
            attr = self._query(QUERY_INPUT_ATTR, _Attr())
            dims = list(attr.dims[1:attr.n_dims])
            if len(dims) != 3 or 3 not in (dims[0], dims[2]):
                raise DetectorUnavailable("%s wants an input of %s" % (os.path.basename(path), dims))
            # the runtime takes NHWC whichever of the two layouts it reports
            self.input_shape = tuple(dims) if dims[2] == 3 else (dims[1], dims[2], 3)
            attr = self._query(QUERY_OUTPUT_ATTR, _Attr())
            self.output_shape = tuple(attr.dims[1:attr.n_dims])
        except DetectorUnavailable:
            self.close()
            raise

    def _check(self, what, code):
        if code != 0:
            raise DetectorUnavailable("%s failed (%d)" % (what, code))

    def _query(self, command, answer):
        self._check("rknn_query", self._lib.rknn_query(self._context, command, ctypes.byref(answer),
                                                       ctypes.sizeof(answer)))
        return answer

    def run(self, frame):
        frame = np.ascontiguousarray(frame, dtype=np.uint8)
        if frame.shape != self.input_shape:
            raise ValueError("frame is %s, the network wants %s" % (frame.shape, self.input_shape))
        out = np.empty(self.output_shape, dtype=np.float32)
        image = _Input(index=0, buf=frame.ctypes.data, size=frame.nbytes, type=TYPE_UINT8, fmt=FORMAT_NHWC)
        tensor = _Output(want_float=1, is_prealloc=1, index=0, buf=out.ctypes.data, size=out.nbytes)
        for what, code in (("rknn_inputs_set", lambda: self._lib.rknn_inputs_set(self._context, 1, ctypes.byref(image))),
                           ("rknn_run", lambda: self._lib.rknn_run(self._context, None)),
                           ("rknn_outputs_get", lambda: self._lib.rknn_outputs_get(self._context, 1,
                                                                                  ctypes.byref(tensor), None))):
            result = code()
            if result != 0:
                raise RuntimeError("%s failed (%d)" % (what, result))
        self._lib.rknn_outputs_release(self._context, 1, ctypes.byref(tensor))
        return out

    def close(self):
        if self._context:
            self._lib.rknn_destroy(self._context)
            self._context = ctypes.c_uint64()


def letterbox(rgb, height, width):
    """The frame in its true shape on grey -> (image, scale, left, top)."""
    h, w = rgb.shape[:2]
    scale = min(height / h, width / w)
    inner_h, inner_w = min(height, round(h * scale)), min(width, round(w * scale))
    top, left = (height - inner_h) // 2, (width - inner_w) // 2
    image = np.full((height, width, 3), GREY, dtype=np.uint8)
    image[top:top + inner_h, left:left + inner_w] = resize(rgb, inner_h, inner_w)
    return image, scale, left, top


def iou(a, boxes):
    """Overlap of box a with each of boxes [n, 4] (x0, y0, x1, y1)."""
    x0, y0 = np.maximum(a[0], boxes[:, 0]), np.maximum(a[1], boxes[:, 1])
    x1, y1 = np.minimum(a[2], boxes[:, 2]), np.minimum(a[3], boxes[:, 3])
    both = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return both / np.maximum((a[2] - a[0]) * (a[3] - a[1]) + areas - both, 1e-9)


def decode(raw, side, threshold):
    """YOLO head [4 + classes, n] -> [(class, score, box in input pixels)], best first, overlaps removed."""
    scores = raw[4:].max(axis=0)
    keep = scores >= threshold
    if not keep.any():
        return []
    # boxes in pixels, or as fractions of the input: quantised with the scores in one tensor they
    # would leave those no steps. The anchors cover the whole input, so the largest centre tells.
    unit = 1.0 if raw[0].max() > 4 else float(side)
    cx, cy, w, h = raw[:4, keep] * unit
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    classes, scores = raw[4:, keep].argmax(axis=0), scores[keep]
    found = []
    order = np.argsort(-scores)
    while len(order):
        best, order = order[0], order[1:]
        found.append((int(classes[best]), float(scores[best]), boxes[best]))
        order = order[(iou(boxes[best], boxes[order]) < IOU) | (classes[order] != classes[best])]
    return found


def label_of(path):
    """duck_detect.rknn -> duck"""
    return os.path.basename(path).split("_")[0].split(".")[0]


class RknnDetector:
    backend = "rknn"
    tpu = True

    def __init__(self, paths, labels_path=None, threshold=0.4, max_objects=10, load=RknnModel):
        self.threshold, self.max_objects = threshold, max_objects
        self._networks = []
        self.labels = []
        for path in paths:
            try:
                model = load(path)
            except OSError as e:
                raise DetectorUnavailable("rknn: %s" % e) from e
            classes = model.output_shape[0] - 4
            if len(model.output_shape) != 2 or classes < 1:
                raise DetectorUnavailable("%s is no YOLO network with one output" % os.path.basename(path))
            if classes == 1:
                names = [label_of(path)]
            elif labels_path:
                names = [name for _, name in sorted(load_labels(labels_path).items()) if name != "n/a"]
            else:
                names = [str(k) for k in range(classes)]
            self._networks.append((model, names))
            self.labels += names
        self.input_size = self._networks[0][0].input_shape[1::-1]     # (w, h)

    def detect(self, rgb):
        """rgb: HxWx3 uint8 in its true aspect, any size. Returns objects, ms."""
        started = time.perf_counter()
        height, width = rgb.shape[:2]
        prepared, objects = {}, []
        for model, names in self._networks:
            size = model.input_shape[:2]
            if size not in prepared:
                prepared[size] = letterbox(rgb, *size)
            image, scale, left, top = prepared[size]
            for index, score, box in decode(model.run(image), size[1], self.threshold):
                x0, y0, x1, y1 = (box - [left, top, left, top]) / scale / [width, height, width, height]
                objects.append(to_object(names[index] if index < len(names) else str(index), score, x0, y0, x1, y1))
        kept = []
        for o in sorted(objects, key=lambda o: -o["score"]):
            others = [k["box"] for k in kept if k["label"] != o["label"]]
            if not others or iou(o["box"], np.array(others)).max() < SAME_IOU:
                kept.append(o)
        return kept[:self.max_objects], (time.perf_counter() - started) * 1000
