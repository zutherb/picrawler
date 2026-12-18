import contextlib
import io
import json
import os
import tempfile
import unittest

from spikes.accel import bench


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


if __name__ == "__main__":
    unittest.main()
