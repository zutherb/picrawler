import contextlib
import io
import json
import os
import tempfile
import unittest

from spikes.accel import bench, public


def result(card, objects):
    state = {"pi_c": 60.0, "coral_c": None, "throttled": "throttled=0x0", "load": 0.5}
    timing = {job: bench.summary([(10.0, 2.0), (20.0, 4.0)]) for job in bench.JOBS + ("all in turn",)}
    return {"card": card, "before": state, "after": state, "timing": timing, "found": {"objects": objects}}


class AccelBenchTest(unittest.TestCase):

    def compare(self, tmp, results, truth=None):
        paths = []
        for i, r in enumerate(results):
            paths.append(os.path.join(tmp, "%d.json" % i))
            with open(paths[-1], "w") as f:
                json.dump(r, f)
        if truth is not None:
            with open(os.path.join(tmp, "truth.csv"), "w") as f:
                f.write(truth)
            paths += ["--truth", os.path.join(tmp, "truth.csv")]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            bench.main(["compare"] + paths)
        return out.getvalue()

    def test_counts_hits_misses_and_false_alarms(self):
        chair, cat = {"label": "chair"}, {"label": "cat"}
        results = [result("coral", {"a.jpg": [chair], "b.jpg": [cat]}),
                   result("hailo", {"a.jpg": [chair, chair], "b.jpg": []})]
        with tempfile.TemporaryDirectory() as tmp:
            text = self.compare(tmp, results, "a.jpg,chair,chair\nb.jpg\n")
        self.assertIn("coral: 1 hits, 1 missed, 1 false alarms", text)
        self.assertIn("hailo: 2 hits, 0 missed, 0 false alarms", text)
        self.assertIn("| objects | 15.0 / 20.0 / 3.0 | 15.0 / 20.0 / 3.0 |", text)

    def test_refuses_different_frames(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(SystemExit):
            self.compare(tmp, [result("coral", {"a.jpg": []}), result("hailo", {"b.jpg": []})])

    def test_matches_boxes(self):
        def thing(label, box, crowd=False, score=0.9):
            return {"label": label, "box": box, "crowd": crowd, "score": score}
        left, right = [0, 0, 0.4, 0.4], [0.6, 0.6, 1, 1]
        truth = {"a.jpg": [thing("cat", left), thing("cat", right), thing("person", [0, 0, 1, 1], crowd=True)]}
        found = {"a.jpg": [thing("cat", left), thing("cat", left, score=0.5), thing("person", right),
                           thing("dog", right)]}
        self.assertEqual(bench.match(found, truth), {"cat": [1, 1, 1], "person": [0, 0, 0], "dog": [0, 0, 1]})
        self.assertIn("1 of 2 objects found (50.0 %), 2 false alarms", bench.quality("coral", bench.match(found, truth)))

    def test_plays_in_real_time_and_skips(self):
        now = [0.0]

        def sleep(seconds):
            now[0] += seconds
        taken = []
        done, skipped, ages = bench.play(10, 10, lambda i: (taken.append(i), sleep(0.25)), lambda: now[0], sleep)
        self.assertEqual(taken, [0, 2, 5, 7])
        self.assertEqual((done, skipped), (4, 6))
        done, skipped, _ = bench.play(10, 10, lambda i: sleep(0.01), lambda: now[0], sleep)
        self.assertEqual((done, skipped), (10, 0))

    def test_counts_blinks(self):
        self.assertEqual(bench.blinks([{"cat"}, set(), {"cat"}, {"cat", "dog"}, {"cat"}]), 2)
        self.assertEqual(bench.blinks([{"cat"}, {"cat"}, set(), set()]), 0)

    def test_selects_public_images(self):
        def image(number, width):
            return {"id": number, "file_name": "%d.jpg" % number, "width": width, "height": 480}
        coco = {"images": [image(3, 640), image(2, 500), image(1, 640), image(4, 640)],
                "categories": [{"id": 7, "name": "cat"}],
                "annotations": [{"image_id": 3, "category_id": 7, "bbox": [64, 48, 64, 48], "iscrowd": 0},
                                {"image_id": 4, "category_id": 7, "bbox": [0, 0, 1, 1], "iscrowd": 0}]}
        self.assertEqual(public.select(coco, 2), {
            "1.jpg": [], "3.jpg": [{"label": "cat", "box": [0.1, 0.1, 0.2, 0.2], "crowd": False}]})


if __name__ == "__main__":
    unittest.main()
