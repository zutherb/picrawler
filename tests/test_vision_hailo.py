import os
import tempfile
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


class Net:
    """HefModel without a Hailo: fixed outputs, remembers the frame."""

    def __init__(self, shape, *outputs):
        self.input_shape, self.outputs, self.frame = shape, outputs, None

    def run(self, frame):
        self.frame = frame
        return dict(enumerate(self.outputs))


@unittest.skipIf(np is None, "numpy missing")
class HailoTest(unittest.TestCase):

    def test_yolo_boxes_and_gapped_labels(self):
        from services.vision.hailo import HailoDetector
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "labels.txt")
            with open(path, "w") as f:
                f.write("person\nbicycle\nn/a\nstop sign\n")       # as in Coral's coco_labels.txt
            classes = [np.array([[0.1, 0.2, 0.5, 0.6, 0.7], [0, 0, 1, 1, 0.3]]), np.zeros((0, 5)),
                       np.array([[0.0, 0.0, 1.2, 0.5, 0.9]])]
            net = Net((640, 640, 3), classes)
            detector = HailoDetector("x.hef", path, 0.4, model=net)
            objects, _ = detector.detect(np.zeros((300, 300, 3), np.uint8))
        self.assertTrue(detector.true_shape)
        self.assertEqual(net.frame.shape, (640, 640, 3))
        self.assertEqual(objects, [{"label": "stop sign", "score": 0.9, "box": [0.0, 0.0, 0.5, 1.0]},
                                   {"label": "person", "score": 0.7, "box": [0.2, 0.1, 0.6, 0.5]}])

    def test_ssd_counts_coco_ids_with_gaps(self):
        from services.vision.hailo import HailoDetector
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "labels.txt")
            with open(path, "w") as f:
                f.write("person\nbicycle\nn/a\nstop sign\n")
            classes = [np.zeros((0, 5)) for _ in range(90)]
            classes[3] = np.array([[0.1, 0.2, 0.5, 0.6, 0.8]])
            detector = HailoDetector("x.hef", path, 0.4, model=Net((300, 300, 3), classes))
            objects, _ = detector.detect(np.zeros((300, 300, 3), np.uint8))
        self.assertEqual([o["label"] for o in objects], ["stop sign"])

    def test_scrfd_decodes_and_merges_neighbours(self):
        from services.vision.hailo import HailoFaceDetector
        outputs = []
        for n in (80, 40, 20):
            outputs += [np.zeros((n, n, 8), np.float32), np.zeros((n, n, 2), np.float32), np.zeros((n, n, 20), np.float32)]
        box, score = outputs[3], outputs[4]               # stride 16
        score[10, 20, 1], box[10, 20, 4:] = 0.9, (2, 3, 2, 3)        # centre x 320, y 160
        score[10, 21, 0], box[10, 21, :4] = 0.6, (3, 3, 1, 3)        # the same face from the next cell
        faces, _ = HailoFaceDetector("x.hef", 0.5, model=Net((640, 640, 3), *outputs)).detect(
            np.zeros((640, 640, 3), np.uint8))
        self.assertEqual(faces, [{"label": "face", "score": 0.9, "box": [0.45, 0.175, 0.55, 0.325]}])

    def test_no_faces(self):
        from services.vision.hailo import HailoFaceDetector
        outputs = [np.zeros((n, n, c), np.float32) for n in (80, 40, 20) for c in (8, 2, 20)]
        detector = HailoFaceDetector("x.hef", 0.5, model=Net((640, 640, 3), *outputs))
        self.assertEqual(detector.detect(np.zeros((640, 640, 3), np.uint8))[0], [])

    def test_depth_is_inverse_and_square(self):
        from services.vision.hailo import HailoDepth
        raw = np.full((256, 320, 1), -6.0, np.float32)
        raw[:, 160:] = -2.0                               # right half: nearer
        depth = HailoDepth("x.hef", model=Net((256, 320, 3), raw))
        pred, _ = depth.predict(np.zeros((256, 256, 3), np.uint8))
        self.assertEqual((depth.size, pred.shape), (256, (256, 256)))
        self.assertGreater(pred[0, 255], pred[0, 0])

    def test_run_hands_hailort_a_writeable_frame(self):
        from services.vision.hailo import HefModel

        class Stream:
            def set_buffer(self, buf):
                if not buf.flags.writeable or not buf.flags.c_contiguous:
                    raise ValueError("array is not writeable")
                self.buf = buf

            def get_buffer(self):
                return self.buf

        class Bindings:
            def __init__(self):
                self.streams = {}

            def input(self):
                return self.streams.setdefault("in", Stream())

            def output(self, name):
                return self.streams.setdefault(name, Stream())

        class Configured:
            def create_bindings(self):
                return Bindings()

            def run(self, bindings, timeout):
                pass

        model = HefModel.__new__(HefModel)
        model._configured, model._outputs = Configured(), {"out": (2,)}
        frame = np.zeros((4, 4, 3), np.uint8)
        frame.flags.writeable = False
        self.assertEqual({"out": (2,)}, {k: v.shape for k, v in model.run(frame).items()})

    def test_heatmap_peaks_become_keypoints(self):
        from services.vision.hailo import heatmap_keypoints
        heat = np.zeros((64, 48, 17), np.float32)
        heat[16, 12, 0] = 0.9                 # nose: a quarter of the way in both directions
        heat[16, 13, 0] = 0.5                 # its right neighbour is higher: a quarter cell to the right
        heat[48, 36, 9] = 0.2                 # left wrist, a weak guess
        rows = heatmap_keypoints(heat)
        self.assertEqual(len(rows), 17)
        y, x, score = rows[0]
        self.assertAlmostEqual(y, 16 / 64)
        self.assertAlmostEqual(x, 12.25 / 48)
        self.assertAlmostEqual(score, 0.9, places=5)
        self.assertAlmostEqual(rows[9][0], 48 / 64)
        self.assertAlmostEqual(rows[9][2], 0.2, places=5)

    def test_pose_cuts_the_person_out_in_three_to_four(self):
        from services.vision.hailo import HailoPose
        heat = np.zeros((64, 48, 17), np.float32)
        heat[32, 24, :] = 1.0                 # every point in the middle of the cut-out
        net = Net((256, 192, 3), heat)
        pose = HailoPose("x.hef", 16 / 9, model=net)
        points, _ = pose.estimate(np.zeros((300, 300, 3), np.uint8), box=[0.4, 0.2, 0.6, 0.8])
        self.assertEqual(net.frame.shape, (256, 192, 3))
        self.assertEqual(len(points), 17)
        self.assertAlmostEqual(points[0][0], 0.5, places=2)       # middle of the box
        self.assertAlmostEqual(points[0][1], 0.5, places=2)
        self.assertEqual(points[0][2], 1.0)

    def test_without_hailo_the_detector_is_unavailable(self):
        from services.vision.inference import DetectorUnavailable, make_detector
        with self.assertRaises(DetectorUnavailable):
            make_detector("missing.hef", faces=True)


class HardwareTest(unittest.TestCase):

    def test_hailo_replaces_the_coral_line(self):
        from services.web.hardware import assess
        local = {"i2c_bus": True, "tpu_pci": 0, "tpu_devices": [], "hailo_pci": 1, "hailo_devices": [], "cameras": []}
        names = {c["name"]: c for c in assess(local, {}, 0)}
        self.assertNotIn("Coral Edge TPU", names)
        self.assertEqual(names["Hailo-10H"]["status"], "bad")
