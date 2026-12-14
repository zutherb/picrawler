"""Wake-word logic of the speech sensor (services/sensor_speech/wake.py), no models."""
import unittest

try:
    import numpy as np
    from services.sensor_speech import wake
except ImportError:          # numpy missing
    wake = None

RATE = 16000


class Scores:
    """Stand-in for WakeModel.feed: one score per complete 80 ms chunk, from a list."""

    def __init__(self, values):
        self.values = list(values)
        self.pending = 0

    def __call__(self, samples):
        self.pending += len(samples)
        n, self.pending = self.pending // wake.CHUNK, self.pending % wake.CHUNK
        return [self.values.pop(0) if self.values else 0.0 for _ in range(n)]


@unittest.skipIf(wake is None, "numpy missing")
class WakeWordTest(unittest.TestCase):

    def feed(self, detector, chunks, piece=480):
        """chunks of 80 ms, fed in 30 ms pieces like the microphone; sample i has value i % 30000."""
        audio = (np.arange(chunks * wake.CHUNK) % 30000).astype(np.int16)
        out = []
        for i in range(0, len(audio), piece):
            out.extend(detector.feed(audio[i:i + piece].tobytes()))
        return out

    def test_candidate_is_confirmed_on_the_audio_around_it(self):
        windows = []

        def confirm(samples):
            windows.append(samples)
            return True

        scores = [0.0] * 40 + [0.03] + [0.0] * 40
        w = wake.WakeWord(Scores(scores), confirm, threshold=0.02)
        wakes = self.feed(w, 81)
        self.assertEqual(len(wakes), 1)
        self.assertTrue(wakes[0].confirmed)
        end = 41 * wake.CHUNK                      # the 41st chunk ends there
        self.assertAlmostEqual(wakes[0].at_s, end / RATE, places=2)
        # 2 s before and 0.4 s after that point
        self.assertEqual(len(windows[0]), int(2.4 * RATE))
        self.assertEqual(int(windows[0][0]), (end - 2 * RATE) % 30000)

    def test_cooldown_retry_and_rejection(self):
        answers = [False, True]
        w = wake.WakeWord(Scores([0.5] * 100), lambda s: answers.pop(0) if answers else True, threshold=0.02)
        wakes = self.feed(w, 100)
        # rejected, retried after 0.5 s, confirmed, then quiet for the 2 s cooldown
        self.assertEqual([x.confirmed for x in wakes[:2]], [False, True])
        if len(wakes) > 2:
            self.assertGreaterEqual(wakes[2].at_s - wakes[1].at_s, 2.0)

    def test_without_confirm_the_score_decides_at_once(self):
        w = wake.WakeWord(Scores([0.0, 0.6, 0.0]), None, threshold=0.5)
        wakes = self.feed(w, 3, piece=wake.CHUNK)
        self.assertEqual([(x.score, x.confirmed) for x in wakes], [(0.6, True)])
        self.assertEqual(w.take_best(), 0.6)
        self.assertEqual(w.take_best(), 0.0)

    def test_below_threshold_nothing(self):
        w = wake.WakeWord(Scores([0.019] * 50), lambda s: self.fail("asked"), threshold=0.02)
        self.assertEqual(self.feed(w, 50), [])


if __name__ == "__main__":
    unittest.main()
