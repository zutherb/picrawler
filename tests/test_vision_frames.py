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
class TrueShapeTest(unittest.TestCase):
    """YOLO gets the 16:9 picture undistorted, with bars; the boxes come back in the camera frame."""

    def published(self, true_shape):
        seen, sent = [], []
        bus = StubBus()
        bus.publish = lambda *a, **k: sent.append(a)
        detector = Detector()
        detector.true_shape = true_shape
        # the middle half of the 640 x 360 picture between the bars of 140 rows
        box = [0.25, (140 + 90) / 640, 0.75, (140 + 270) / 640]
        detector.detect = lambda rgb: (seen.append(rgb), ([{"label": "person", "score": 0.9, "box": list(box)}], 1.0))[1]
        vision = service.Vision(bus, None, FrameBuffer(), lambda: detector, {"mode": "off"}, {"enabled": False},
                                privacy_cfg={"blur_faces": False}, aspect=16 / 9)
        people = vision.detect_objects(detector, np.full((540, 640, 3), 200, np.uint8))
        return seen[0], people, [a[1]["objects"][0]["box"] for a in sent if a[0] == "sensor/vision/detections"][-1], box

    def test_bars_and_the_way_back(self):
        frame, people, box, _ = self.published(True)
        self.assertEqual(frame.shape, (640, 640, 3))
        self.assertEqual((int(frame[139].max()), int(frame[140].min()), int(frame[499].min()), int(frame[500].max())), (0, 200, 200, 0))
        self.assertEqual(box, [0.25, 0.25, 0.75, 0.75])
        self.assertEqual(people, [box])                  # the blur takes the same boxes

    def test_other_detectors_get_the_frame_as_it_is(self):
        frame, _, box, given = self.published(False)
        self.assertEqual((frame.shape, box), ((540, 640, 3), given))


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


@unittest.skipIf(np is None, "numpy not installed")
class RestTest(unittest.TestCase):
    """Fewer looks while the robot stands still, all of them as soon as anything happens."""

    def setUp(self):
        self.now = 0.0
        self.rest = service.Rest(rate_hz=1000.0, after_s=30.0, clock=lambda: self.now)

    def rests(self, after_s):
        self.now += after_s
        self.rest.pause()
        return self.rest.resting

    def test_rests_only_after_standing_still(self):
        self.assertFalse(self.rests(100))                 # nothing heard from the body
        self.rest.motion({"status": "idle", "queue_len": 0})
        self.assertFalse(self.rests(29))
        self.assertTrue(self.rests(1))
        self.rest.motion({"status": "running", "queue_len": 0})
        self.assertFalse(self.rest.resting)
        self.assertFalse(self.rests(100))

    def test_rate_zero_never_rests(self):
        self.rest = service.Rest(clock=lambda: self.now)
        self.rest.motion({"status": "idle", "queue_len": 0})
        self.assertFalse(self.rests(100))

    def vision(self):
        vision = service.Vision(StubBus(), None, FrameBuffer(), Detector, {"mode": "off"}, {"enabled": False})
        vision.rest = self.rest
        vision.on_message("state/motion", {"status": "idle", "queue_len": 0}, retain=True)
        return vision

    def test_a_viewer_or_a_person_keeps_it_awake(self):
        vision = self.vision()
        self.now += 30
        vision.viewers = lambda: 1
        vision.pause()
        self.assertFalse(self.rest.resting)
        vision.viewers = lambda: 0
        self.now += 30
        vision.pause()
        self.assertTrue(self.rest.resting)
        vision.mode, vision.pose_auto, vision._person_at = "detect", True, service.time.monotonic()
        vision.pause()
        self.assertFalse(self.rest.resting)

    def test_a_viewer_gets_nothing_from_before_the_next_face_detection(self):
        vision = self.vision()
        vision.blur.update([], service.time.monotonic())
        self.assertFalse(vision.on_viewer())              # awake: no wait
        self.assertEqual(vision.blur.plan(service.time.monotonic())[0], "blur")
        self.assertTrue(self.rests(30))
        with mock.patch.object(service, "WAKE_S", 0.01):  # the detection does not run
            self.assertTrue(vision.on_viewer())
        self.assertFalse(self.rest.resting)
        self.assertEqual(vision.blur.plan(service.time.monotonic())[0], "blank")

    def test_movement_wakes_the_networks_at_once(self):
        self.rest = service.Rest(rate_hz=0.05, after_s=30.0, clock=lambda: self.now, watch_rate_hz=200.0)
        vision = self.vision()
        room = np.random.default_rng(1).integers(0, 255, (320, 320, 3), np.uint8)
        person = room.copy()
        person[100:300, 120:180] = 90
        pictures = [room, room, room, person]
        vision.camera = mock.Mock(capture_lores=lambda: pictures.pop(0))
        self.now += 30
        started = service.time.monotonic()
        vision.pause()                                    # would wait 20 s
        self.assertLess(service.time.monotonic() - started, 5.0)
        self.assertEqual(pictures, [])
        self.assertFalse(self.rest.resting)
        self.now += 29
        vision.pause()                                    # stays awake to find out what it was
        self.assertFalse(self.rest.resting)

    def test_only_a_false_alarm_is_ignored_the_next_time(self):
        for people_at, ignored in ((None, True), (float("inf"), False)):
            vision = self.vision()
            vision._change = mock.Mock(moved=lambda rgb: False)
            vision._woken_at, vision._people_at = service.time.monotonic(), people_at
            vision.camera = mock.Mock(capture_lores=lambda: np.zeros((320, 320, 3), np.uint8))
            vision.something_moved()
            vision._change.restart.assert_called_once_with(for_nothing=ignored)
            vision.something_moved()                      # still resting: keeps its background
            vision._change.restart.assert_called_once()

    def test_a_lost_camera_is_not_movement(self):
        vision = self.vision()
        vision.camera = mock.Mock(capture_lores=mock.Mock(side_effect=OSError("gone")))
        self.assertFalse(vision.something_moved())


@unittest.skipIf(np is None, "numpy not installed")
class SceneChangeTest(unittest.TestCase):
    def setUp(self):
        from services.vision.change import SceneChange
        self.change, self.rng = SceneChange(), np.random.default_rng(2)
        coarse = self.rng.integers(40, 200, (20, 20, 3))
        self.room = np.kron(coarse, np.ones((32, 32, 1))).astype(np.float32)

    def look(self, picture=None, gain=1.0, bands=0.0):
        picture = self.room if picture is None else picture
        noise = self.rng.normal(0, 8, picture.shape)
        stripes = bands * np.sin(np.arange(640) / 30.0 + self.rng.uniform(0, 6))[:, None, None]
        return self.change.moved(np.clip(picture * gain + noise + stripes, 0, 255).astype(np.uint8))

    def with_person(self, x, width=24, height=90, gray=20):
        picture = self.room.copy()
        picture[300:300 + height, x:x + width] = gray
        return picture

    def test_noise_and_flickering_light_are_not_movement(self):
        self.assertFalse(any(self.look(bands=8.0) for _ in range(200)))

    def test_a_little_more_light_is_not_movement(self):
        self.look()
        self.assertFalse(any(self.look(gain=g) for g in np.linspace(1.0, 1.1, 40)))

    def test_somebody_far_away_is(self):
        self.look()
        self.assertTrue(self.look(self.with_person(200)))

    def test_slow_steps_are_too(self):
        self.look(self.with_person(200))
        self.assertTrue(any(self.look(self.with_person(200 + 4 * i)) for i in range(1, 11)))

    def test_a_television_stops_waking_but_a_person_beside_it_does(self):
        def television():
            picture = self.room.copy()
            picture[100:200, 400:560] = self.rng.integers(0, 255)
            return picture
        alarms = 0
        for _ in range(12):                               # each time awake for nothing
            self.look(television())
            if any(self.look(television()) for _ in range(50)):
                alarms += 1
                self.change.restart(for_nothing=True)
            else:
                break
        self.assertLess(alarms, 8)
        picture = television()
        picture[300:420, 100:150] = 20
        self.assertTrue(self.look(picture))


if __name__ == "__main__":
    unittest.main()
