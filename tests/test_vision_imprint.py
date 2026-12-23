import json
import os
import tempfile
import time
import types
import unittest

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

ASPECT = 16 / 9


class ColourNet:
    """Embeds a cut-out as its mean colour minus grey: enough to tell a red patch from the room."""

    name = "colour.hef"

    def embed(self, rgb):
        mean = rgb.reshape(-1, 3).mean(axis=0) - 100.0
        return np.append(mean, 20.0), 1.0


def picture(x=None, y=None, size=0.6):
    """Grey 640 x 540 lores frame (a squeezed 16:9 picture), with a red square of `size` picture heights at x, y."""
    img = np.full((540, 640, 3), 100, np.uint8)
    if x is not None:
        w = size / ASPECT
        img[max(0, int((y - size / 2) * 540)):int((y + size / 2) * 540),
            max(0, int((x - w / 2) * 640)):int((x + w / 2) * 640)] = (220, 40, 40)
    return img


@unittest.skipIf(np is None, "numpy missing")
class ImprintTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "imprint.json")
        self.now = 100.0

    def imprint(self):
        from services.vision.imprint import Imprint
        return Imprint(ColourNet(), self.path, ASPECT)

    def run_frames(self, imprint, frame, frames, boxes=()):
        for _ in range(frames):
            self.now += 1 / 15
            imprint.step(frame, list(boxes), self.now)

    def learned(self):
        imprint = self.imprint()
        self.assertIsNone(imprint.learn(" Rotes  Ding "))
        self.assertEqual(imprint.status()["learning"], "rotes ding")
        self.run_frames(imprint, picture(0.5, 0.5), 90)
        return imprint

    def test_learns_finds_and_loses(self):
        imprint = self.learned()
        self.assertEqual(imprint.status()["objects"], [{"name": "rotes ding", "views": 10}])
        self.assertIsNone(imprint.status()["learning"])
        self.run_frames(imprint, picture(), 40)
        self.assertEqual(imprint.objects(self.now), [])                # the empty room is not it
        self.run_frames(imprint, picture(0.25, 0.5), 60)
        found = imprint.objects(self.now)
        self.assertEqual([(o["label"], o["learned"]) for o in found], [("rotes ding", True)])
        x0, y0, x1, y1 = found[0]["box"]
        self.assertAlmostEqual((x0 + x1) / 2, 0.25, delta=0.1)
        self.run_frames(imprint, picture(), 60)
        self.assertEqual(imprint.objects(self.now), [])

    def test_small_thing_in_a_detector_box(self):
        imprint = self.learned()
        frame = picture(0.8, 0.8, size=0.1)
        self.run_frames(imprint, frame, 60)
        self.assertEqual(imprint.objects(self.now), [])
        self.run_frames(imprint, frame, 60, [(0.772, 0.75, 0.828, 0.85)])
        self.assertEqual(len(imprint.objects(self.now)), 1)

    def test_file_holds_vectors_and_survives(self):
        self.learned()
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual((data["model"], len(data["objects"]["rotes ding"]["views"])), ("colour.hef", 10))
        again = self.imprint()
        self.run_frames(again, picture(0.5, 0.5), 60)
        self.assertEqual(len(again.objects(self.now)), 1)
        again.forget("rotes ding")
        self.assertEqual((again.active, again.objects(self.now)), (False, []))
        self.assertFalse(self.imprint().active)

    def test_another_model_or_a_broken_file(self):
        with open(self.path, "w") as f:
            json.dump({"model": "old.hef", "objects": {"x": {"views": [[1, 2]]}}}, f)
        self.assertIn("another model", self.imprint().status()["error"])
        with open(self.path, "w") as f:
            f.write("{")
        self.assertIn("cannot read", self.imprint().status()["error"])

    def test_names(self):
        imprint = self.imprint()
        for bad in (None, "", "  ", "<b>", "x" * 33, "../a"):
            self.assertIsNotNone(imprint.learn(bad), bad)
        self.assertFalse(imprint.active)

    def test_squares_stay_square_and_inside(self):
        from services.vision.imprint import CENTRE, around, beside, inner, square, tiles
        centre = square(0.5, 0.5, CENTRE, ASPECT)
        for b in tiles(ASPECT) + beside(ASPECT) + inner(centre, ASPECT) + [around((0.9, 0.9, 1.0, 1.0), ASPECT)]:
            self.assertTrue(-1e-9 <= b[0] < b[2] <= 1 + 1e-9 and -1e-9 <= b[1] < b[3] <= 1 + 1e-9, b)
            self.assertAlmostEqual((b[2] - b[0]) * ASPECT, b[3] - b[1])
        for b in beside(ASPECT):
            self.assertTrue(b[2] <= centre[0] + 1e-9 or b[0] >= centre[2] - 1e-9)


@unittest.skipIf(np is None, "numpy missing")
class VisionImprintTest(unittest.TestCase):

    def test_requests_and_detections(self):
        from services.vision.__main__ import IMPRINT_TOPIC, Vision
        from services.vision.imprint import TOPIC, Imprint
        self.assertEqual(IMPRINT_TOPIC, TOPIC)
        sent = []
        bus = types.SimpleNamespace(publish=lambda *a: sent.append(a), publish_status=lambda *a, **k: None)
        with tempfile.TemporaryDirectory() as tmp:
            vision = Vision(bus, None, types.SimpleNamespace(frames=0), None, {},
                            imprint_factory=lambda: Imprint(ColourNet(), os.path.join(tmp, "i.json"), ASPECT))
            vision.on_message("vision/imprint", {"action": "learn", "name": "x"})
            self.assertFalse(sent[-1][1]["available"])                   # no model yet
            vision.load_imprint()
            self.assertEqual((sent[-1][0], sent[-1][1]["available"], sent[-1][3]), (TOPIC, True, True))
            detector = types.SimpleNamespace(labels=["person", "cup"], detect=lambda rgb: (
                [{"label": "person", "score": 0.9, "box": [0, 0, 1, 1]}], 5.0))
            vision.detector = detector
            vision.on_message("vision/imprint", {"action": "learn", "name": "Person"})
            self.assertIn("already", sent[-1][1]["error"])
            vision.on_message("vision/imprint", {"action": "learn", "name": "Ding"})
            self.assertEqual(sent[-1][1]["learning"], "ding")
            red = picture(0.5, 0.5)
            clock, real = [1000.0], time.monotonic
            time.monotonic = lambda: clock[0]
            try:
                for _ in range(150):
                    clock[0] += 0.07
                    vision.look_for_learned(red)
                vision.detect_objects(detector, red)
            finally:
                time.monotonic = real
            objects = [a[1]["objects"] for a in sent if a[0] == "sensor/vision/detections"][-1]
            self.assertEqual([o["label"] for o in objects], ["person", "ding"])
            self.assertIn("bearing_deg", objects[1])


if __name__ == "__main__":
    unittest.main()
