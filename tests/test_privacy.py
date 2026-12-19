"""Face blurring in the vision stream (services/vision/privacy.py). Needs numpy."""
import threading
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

if np is not None:
    from services.vision.__main__ import Vision
    from services.vision.camera import FrameBuffer
    from services.vision.privacy import FaceBlur, Letterbox, expand, head_region, pixelate


def noise(h=90, w=160, seed=1):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def blocks_uniform(region, block):
    """True if every block x block cell (from the region's corner) has one colour."""
    h, w = region.shape[:2]
    for r in range(0, h, block):
        for c in range(0, w, block):
            cell = region[r:r + block, c:c + block].reshape(-1, region.shape[2])
            if (cell != cell[0]).any():
                return False
    return True


@unittest.skipIf(np is None, "numpy not installed")
class PixelateTest(unittest.TestCase):

    def test_box_is_coarse_and_rest_untouched(self):
        img = noise()
        before = img.copy()
        pixelate(img, [[0.25, 0.2, 0.55, 0.7]], block=8)     # cols 40..88, rows 18..63
        self.assertTrue(blocks_uniform(img[18:63, 40:88], 8))
        self.assertFalse(np.array_equal(img[18:63, 40:88], before[18:63, 40:88]))
        mask = np.ones(img.shape[:2], bool)
        mask[18:63, 40:88] = False
        self.assertTrue(np.array_equal(img[mask], before[mask]))

    def test_box_at_the_edge_and_degenerate_boxes(self):
        img = noise()
        pixelate(img, [[0.9, 0.9, 1.0, 1.0], [0.5, 0.5, 0.5, 0.6], [1.2, 0, 1.5, 1]], block=16)
        self.assertTrue(blocks_uniform(img[81:, 144:], 16))

    def test_expand_clips(self):
        for got, want in ((expand([0.1, 0.1, 0.3, 0.5], 0.5), [0.0, 0.0, 0.4, 0.7]),
                          (expand([0.8, 0.8, 1.0, 1.0], 1.0), [0.6, 0.6, 1.0, 1.0])):
            for a, b in zip(got, want):
                self.assertAlmostEqual(a, b, places=9)


@unittest.skipIf(np is None, "numpy not installed")
class LetterboxTest(unittest.TestCase):

    def test_true_aspect_and_box_round_trip(self):
        lb = Letterbox(16 / 9, (320, 320))
        self.assertEqual((lb.w, lb.h, lb.x0, lb.y0), (320, 180, 0, 70))
        out = lb(noise(300, 300))
        self.assertEqual(out.shape, (320, 320, 3))
        self.assertEqual(int(out[:70].max()), 0)                    # black bars
        self.assertEqual(int(out[250:].max()), 0)
        # a box in camera coordinates, as the model would see it in the letterbox
        cam = [0.25, 0.5, 0.5, 1.0]
        model = [cam[0], (70 + cam[1] * 180) / 320, cam[2], (70 + cam[3] * 180) / 320]
        for a, b in zip(lb.unmap(model), cam):
            self.assertAlmostEqual(a, b, places=6)
        self.assertEqual(lb.unmap([0, 0, 1, 1]), [0.0, 0.0, 1.0, 1.0])   # clipped from the bars


@unittest.skipIf(np is None, "numpy not installed")
class FaceBlurTest(unittest.TestCase):

    def test_blank_until_detection_runs(self):
        blur = FaceBlur(stale_s=1.0)
        img = noise()
        self.assertEqual(blur.apply(img, 10.0), "blank")
        self.assertEqual(int(img.max()), 0)

    def test_blur_hold_and_stale(self):
        blur = FaceBlur(margin=0.0, hold_s=0.5, stale_s=1.0, block=8)
        face = [0.25, 0.2, 0.55, 0.7]
        blur.update([face], 10.0)
        img, before = noise(), noise()
        self.assertEqual(blur.apply(img, 10.1), "blur")
        self.assertTrue(blocks_uniform(img[18:63, 40:88], 8))
        self.assertTrue(np.array_equal(img[:, :40], before[:, :40]))

        blur.update([], 10.3)          # detector missed it once: still blurred
        img = noise()
        blur.apply(img, 10.4)
        self.assertTrue(blocks_uniform(img[18:63, 40:88], 8))

        blur.update([], 10.7)          # gone for longer than hold_s
        img = noise()
        self.assertEqual(blur.apply(img, 10.8), "blur")
        self.assertTrue(np.array_equal(img, before))

        img = noise()                  # detection stalled
        self.assertEqual(blur.apply(img, 12.0), "blank")
        self.assertEqual(int(img.max()), 0)

    def test_disabled_passes_and_reenabling_blanks_again(self):
        blur = FaceBlur()
        blur.update([[0.1, 0.1, 0.2, 0.2]], 1.0)
        blur.set_enabled(False)
        img = noise()
        self.assertEqual(blur.apply(img, 1.1), "pass")
        self.assertTrue(np.array_equal(img, noise()))
        blur.set_enabled(True)
        self.assertEqual(blur.apply(noise(), 1.2), "blank")


@unittest.skipIf(np is None, "numpy not installed")
class PeopleTest(unittest.TestCase):

    def test_head_region(self):
        # standing person, 0.1 wide on a 16:9 frame: the top 0.178 of the box
        self.assertEqual([round(v, 3) for v in head_region([0.4, 0.1, 0.5, 0.9], 16 / 9)], [0.4, 0.1, 0.5, 0.278])
        # close-up wider than tall: the whole box
        self.assertEqual(head_region([0.35, 0.0, 1.0, 1.0], 16 / 9), [0.35, 0.0, 1.0, 1.0])

    def test_people_blurred_with_faces_missed(self):
        blur = FaceBlur(margin=0.0, hold_s=0.5, block=8, aspect=16 / 9)
        blur.update([], 10.0)                         # face model found nothing
        blur.update_people([[0.4, 0.0, 1.0, 1.0]], 10.0)   # close-up: the whole box
        img, before = noise(), noise()
        self.assertEqual(blur.apply(img, 10.1), "blur")
        self.assertTrue(blocks_uniform(img[:, 64:], 12))     # big box: 90 / 8 cells -> 12 px
        self.assertTrue(np.array_equal(img[:, :64], before[:, :64]))
        blur.update([], 10.7)                         # person gone for longer than hold_s
        img = noise()
        blur.apply(img, 10.8)
        self.assertTrue(np.array_equal(img, before))

    def boxes(self, faces=(), people=(), heads=(), later=0.1):
        blur = FaceBlur(margin=0.0, hold_s=0.5, aspect=16 / 9)
        blur.update(list(faces), 10.0)
        blur.update_people(list(people), 10.0)
        blur.update_heads(list(heads), 10.0)
        return blur.plan(10.0 + later)[1]

    def test_only_the_head_of_a_single_person_when_it_is_known(self):
        near, head = [0.2, 0.0, 0.9, 1.0], [0.45, 0.1, 0.6, 0.45]
        self.assertEqual(self.boxes(people=[near]), [near])              # nobody knows where the head is
        self.assertEqual(self.boxes(faces=[head], people=[near]), [head])
        self.assertEqual(self.boxes(heads=[head], people=[near]), [head])
        self.assertEqual(self.boxes(faces=[head], people=[near], later=0.6), [])

    def test_the_whole_head_end_when_in_doubt(self):
        near, head = [0.2, 0.0, 0.9, 1.0], [0.45, 0.1, 0.6, 0.45]
        other = [0.0, 0.2, 0.2, 1.0]
        standing = [0.4, 0.1, 0.5, 0.9]                                  # head end: down to 0.278
        tiny, belly, beside = [0.5, 0.2, 0.52, 0.24], [0.42, 0.5, 0.48, 0.6], [0.7, 0.1, 0.8, 0.25]
        for faces, people in (([head], [near, other]),                   # several people
                              ([tiny], [near]), ([belly], [standing]), ([beside], [standing])):
            got = self.boxes(faces=faces, people=people)
            for p in people:
                self.assertIn([round(v, 9) for v in head_region(p, 16 / 9)], [[round(v, 9) for v in b] for b in got])

    def test_the_head_of_the_pose_gets_a_margin_and_expires(self):
        blur = FaceBlur(margin=0.3, hold_s=0.5)
        blur.update([], 10.0)
        blur.update_heads([[0.4, 0.4, 0.6, 0.6]], 10.0)
        self.assertEqual([round(v, 3) for v in blur.plan(10.1)[1][0]], [0.34, 0.34, 0.66, 0.66])
        blur.update([], 10.6)
        self.assertEqual(blur.plan(10.6), ("blur", []))
        blur.set_enabled(False)
        blur.update_heads([[0.4, 0.4, 0.6, 0.6]], 10.6)
        self.assertEqual(blur.plan(10.6), ("pass", []))

    def test_people_off(self):
        blur = FaceBlur(people=False)
        blur.update([], 10.0)
        blur.update_people([[0.0, 0.0, 1.0, 1.0]], 10.0)
        img = noise()
        blur.apply(img, 10.1)
        self.assertTrue(np.array_equal(img, noise()))


class StubBus:
    def __init__(self):
        self.status = []
        self.sent = []

    def publish_status(self, status, **extra):
        self.status.append(dict(extra, status=status))

    def publish(self, suffix, payload, qos=0, retain=False):
        self.sent.append((suffix, payload))


class StubCamera:
    """Lores frames for the inference loop; stops the loop after `frames`."""

    def __init__(self, stopping, frames=3):
        self.stopping = stopping
        self.left = frames

    def capture_lores(self):
        self.left -= 1
        if self.left <= 0:
            self.stopping.set()
        return noise(300, 300)


class StubFaceDetector:
    backend = "stub"
    input_size = (320, 320)
    tpu = True

    def __init__(self, faces=None, fail=False):
        self.faces = faces or []
        self.fail = fail
        self.frames = []

    def detect(self, rgb):
        if self.fail:
            raise RuntimeError("TPU gone")
        self.frames.append(rgb.shape)
        return [{"label": "face", "score": 0.9, "box": b} for b in self.faces], 4.0


@unittest.skipIf(np is None, "numpy not installed")
class VisionPrivacyTest(unittest.TestCase):

    def make(self, face_factory, blur_faces=True, mode="off"):
        bus = StubBus()
        vision = Vision(bus, None, FrameBuffer(), lambda: None, {"mode": mode}, {"enabled": False},
                        face_factory=face_factory, privacy_cfg={"blur_faces": blur_faces, "margin": 0.0})
        vision.set_privacy(blur_faces)
        return vision, bus

    def run_loop(self, vision, frames=3):
        stopping = threading.Event()
        vision.camera = StubCamera(stopping, frames)
        vision.run_inference(stopping)

    def test_faces_found_even_with_detection_off(self):
        # model sees the 16:9 frame letterboxed into 320x320 (rows 70..250)
        detector = StubFaceDetector(faces=[[0.25, (70 + 0.2 * 180) / 320, 0.5, (70 + 0.6 * 180) / 320]])
        vision, bus = self.make(lambda: detector)
        self.run_loop(vision)
        self.assertEqual(detector.frames[0], (320, 320, 3))
        frame = noise(540, 960)
        vision.filter_frame(frame)
        face = frame[120:310, 250:470].reshape(-1, 3)                     # inside the face box
        self.assertLess(len(np.unique(face, axis=0)), face.shape[0] // 100)
        self.assertTrue(np.array_equal(frame[:, :240], noise(540, 960)[:, :240]))
        vision.publish_status()
        self.assertEqual((bus.status[-1]["blur_faces"], bus.status[-1]["faces"]), (True, 1))
        self.assertIsNone(bus.status[-1]["error"])

    def test_person_blurred_when_the_face_model_misses_it(self):
        class People:
            backend, tpu = "stub", True

            def detect(self, rgb):
                return [{"label": "person", "score": 0.6, "box": [0.4, 0.0, 1.0, 1.0]},
                        {"label": "cup", "score": 0.9, "box": [0.0, 0.5, 0.2, 0.7]}], 7.0

        bus = StubBus()
        vision = Vision(bus, None, FrameBuffer(), People, {"mode": "detect"}, {"enabled": False},
                        face_factory=StubFaceDetector, privacy_cfg={"margin": 0.0})
        vision.set_privacy(True)
        vision.set_mode("detect")
        self.run_loop(vision)
        frame = noise(540, 960)
        vision.filter_frame(frame)
        self.assertTrue(blocks_uniform(frame[:, 384:], 68))  # 540 / 8 cells -> 68 px
        self.assertTrue(np.array_equal(frame[:, :384], noise(540, 960)[:, :384]))   # the cup stays

    def test_tpu_busy_from_inference_time(self):
        vision, bus = self.make(lambda: StubFaceDetector())      # 4 ms per face run
        vision._tpu_t = 100.0
        for _ in range(50):
            vision.count_inference(4.0)
        vision.count_inference(300.0)
        vision.tpu_load(100.5)                                   # too short a window: unchanged
        self.assertIsNone(vision.tpu_busy)
        vision.tpu_load(102.0)
        self.assertEqual((vision.tpu_busy, vision.inferences_hz), (25.0, 25.5))   # 0.5 s busy of 2 s
        vision.tpu_load(103.0)
        self.assertEqual((vision.tpu_busy, vision.inferences_hz), (0.0, 0.0))
        self.run_loop(vision)
        vision.publish_status()
        self.assertEqual(bus.status[-1]["face_ms"], 4.0)
        self.assertIn("tpu_busy", bus.status[-1])

    def test_no_face_model_blanks_the_stream(self):
        vision, bus = self.make(None)
        self.run_loop(vision)
        frame = noise(540, 960)
        vision.filter_frame(frame)
        self.assertEqual(int(frame.max()), 0)
        self.assertIn("stream blanked", bus.status[-1]["error"])

    def test_detector_error_blanks_after_stale(self):
        vision, bus = self.make(lambda: StubFaceDetector(fail=True))
        self.run_loop(vision)
        frame = noise(540, 960)
        vision.filter_frame(frame)
        self.assertEqual(int(frame.max()), 0)
        vision.publish_status()
        self.assertIn("TPU gone", bus.status[-1]["error"])

    def test_switch_off_and_on_by_message(self):
        vision, bus = self.make(lambda: StubFaceDetector())
        vision.on_message("vision/privacy", {"blur_faces": False})
        frame = noise(540, 960)
        vision.filter_frame(frame)
        self.assertTrue(np.array_equal(frame, noise(540, 960)))
        self.assertIs(bus.status[-1]["blur_faces"], False)
        vision.on_message("vision/privacy", {"blur_faces": "no"})       # ignored
        vision.on_message("vision/privacy", {"blur_faces": True}, retain=True)   # ignored
        self.assertIs(vision.blur.enabled, False)
        vision.on_message("vision/privacy", {"blur_faces": True})
        self.assertIs(vision.blur.enabled, True)

    def test_filter_bug_blanks(self):
        vision, _ = self.make(lambda: StubFaceDetector())
        vision.blur.apply = lambda img, now: 1 / 0
        frame = noise(540, 960)
        vision.filter_frame(frame)
        self.assertEqual(int(frame.max()), 0)
        self.assertIn("failed", vision.face_error)


if __name__ == "__main__":
    unittest.main()
