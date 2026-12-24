import threading
import unittest
from unittest import mock

try:
    import numpy as np
    from services.vision import __main__ as service
    from services.vision.camera import FrameBuffer
except ImportError:
    np = None


class StubBus:
    def publish(self, *args, **kwargs):
        pass

    def publish_status(self, *args, **kwargs):
        pass


class Detector:
    backend, tpu, input_size = "stub", True, (640, 640)

    def __init__(self):
        self.fail = True

    def detect(self, rgb):
        if self.fail:
            raise RuntimeError("Communication closed failure")
        return [], 1.0


class Camera:
    def __init__(self, stopping):
        self.stopping = stopping

    def capture_lores(self):
        self.stopping.set()
        return None


@unittest.skipIf(np is None, "numpy not installed")
class SmallFrameTest(unittest.TestCase):

    def test_large_frame_is_halved_by_means(self):
        rgb = np.zeros((540, 640, 3), np.uint8)
        rgb[::2] = 200
        small = service.small_frame(rgb)
        self.assertEqual((small.shape, small.dtype), ((270, 320, 3), np.uint8))
        self.assertTrue((small == 100).all())

    def test_300_stays(self):
        rgb = np.zeros((300, 300, 3), np.uint8)
        self.assertIs(service.small_frame(rgb), rgb)
        self.assertIsNone(service.small_frame(None))


@unittest.skipIf(np is None, "numpy not installed")
class LostDetectorTest(unittest.TestCase):

    def test_gives_up_only_after_lasting_failure(self):
        detector = Detector()
        vision = service.Vision(StubBus(), None, FrameBuffer(), lambda: detector, {"mode": "off"}, {"enabled": False},
                                privacy_cfg={"blur_faces": False})
        vision.set_mode("detect")

        def loop():
            stopping = threading.Event()
            vision.camera = Camera(stopping)
            vision.run_inference(stopping)

        loop()
        since = vision._failing_since
        self.assertIsNotNone(since)
        self.assertFalse(vision.detector_lost(since + service.GIVE_UP_S - 1))
        self.assertTrue(vision.detector_lost(since + service.GIVE_UP_S))
        detector.fail = False
        loop()
        self.assertFalse(vision.detector_lost(since + 1000))
        self.assertIsNone(vision.error)


@unittest.skipIf(np is None, "numpy not installed")
class StepErrorTest(unittest.TestCase):
    """An error in the status is there as long as its step fails, no longer and no shorter."""

    def setUp(self):
        self.vision = service.Vision(StubBus(), None, FrameBuffer(), Detector, {}, {}, privacy_cfg={"blur_faces": False})
        self.vision.floor_every_s = 0.0
        self.rgb = np.zeros((30, 40, 3), np.uint8)

    def floor(self, **boundaries):
        with mock.patch.object(service.floor, "boundaries", **boundaries):
            self.vision.attempt("floor", "floor estimate", self.vision.publish_floor, self.rgb)

    def test_one_bad_frame_is_forgotten_after_a_good_one(self):
        self.floor(side_effect=ValueError("bad frame"))
        self.assertEqual(self.vision.error, "floor estimate failed: bad frame")
        self.floor(return_value=[])
        self.assertIsNone(self.vision.error)

    def test_a_step_that_was_not_due_keeps_its_error(self):
        self.floor(side_effect=ValueError("bad frame"))
        self.vision.floor_every_s = 1000.0
        self.floor(return_value=[])
        self.assertIn("bad frame", self.vision.error)

    def test_a_working_step_leaves_the_errors_of_others(self):
        self.vision.errors["objects"] = "inference failed: x"
        self.floor(return_value=[])
        self.assertEqual(self.vision.error, "inference failed: x")


if __name__ == "__main__":
    unittest.main()
