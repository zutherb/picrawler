"""Floor flow: camera frames of a textured floor -> distance walked (numpy)."""
import math
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from services.vision.geometry import CameraGeometry


@unittest.skipIf(np is None, "numpy not installed")
class FloorFlowTest(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(3)
        noise = rng.normal(size=(304, 304))
        # smooth to blobs a few cm wide, like a wood or tile pattern
        k = np.ones(5) / 5
        noise = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 0, noise)
        self.floor = np.apply_along_axis(lambda r: np.convolve(r, k, "same"), 1, noise)
        self.geometry = CameraGeometry(160, 160)

    def frame(self, ahead_cm, right_cm=0.0):
        """What the camera sees with the crawler moved ahead_cm forward, right_cm right (1 cm texture cells)."""
        g = self.geometry
        img = np.zeros((g.height, g.width, 3), np.uint8)
        for v in range(g.height):
            for u in range(g.width):
                hit = g.ground(u, v)
                if hit is None or hit[0] > 140:
                    continue
                dist, bearing = hit
                right = -dist * math.sin(math.radians(bearing)) + right_cm
                ahead = dist * math.cos(math.radians(bearing)) + ahead_cm
                value = self.floor[int(ahead) % 304, int(right + 150) % 304]
                img[v, u] = np.clip(128 + 60 * value, 0, 255)
        return img

    def test_walking_forward_and_sideways(self):
        from services.vision.flow import FloorFlow
        flow = FloorFlow()
        self.assertIsNone(flow.feed(self.frame(0.0), self.geometry, 0.0))      # first frame: nothing to compare
        moved = flow.feed(self.frame(3.0, 1.0), self.geometry, 0.2)
        self.assertAlmostEqual(moved["ahead_cm"], 3.0, delta=0.6)
        self.assertAlmostEqual(moved["right_cm"], 1.0, delta=0.6)
        self.assertGreater(moved["quality"], 0.15)
        self.assertEqual(moved["dt_s"], 0.2)

    def test_plain_floor_has_low_quality(self):
        from services.vision.flow import FloorFlow
        flow = FloorFlow()
        grey = np.full((160, 160, 3), 128, np.uint8)
        flow.feed(grey, self.geometry, 0.0)
        moved = flow.feed(grey, self.geometry, 0.2)
        self.assertLess(moved["quality"], 0.15)

    def test_pixel_is_the_inverse_of_ground(self):
        g = CameraGeometry(300, 300)
        for right, ahead in ((0.0, 25.0), (5.0, 40.0), (-8.0, 60.0)):
            dist, bearing = g.ground(*g.pixel(right, ahead))
            self.assertAlmostEqual(dist * math.cos(math.radians(bearing)), ahead, places=6)
            self.assertAlmostEqual(-dist * math.sin(math.radians(bearing)), right, places=6)


if __name__ == "__main__":
    unittest.main()
