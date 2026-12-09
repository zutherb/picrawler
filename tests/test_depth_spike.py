"""spikes/depth: relative depth -> cm via the floor, ToF-like grid (numpy)."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from services.vision.geometry import CameraGeometry


@unittest.skipIf(np is None, "numpy not installed")
class DepthGridTest(unittest.TestCase):

    def test_floor_fixes_scale_and_a_box_is_an_obstacle(self):
        from spikes.depth.depthgrid import camera_rays, fit_scale, forward_cm, grid, metric_depth
        g = CameraGeometry(64, 64)
        y, floor_z = camera_rays(g)
        z = np.where(np.isfinite(floor_z), floor_z, 300.0)          # floor below, a far wall above
        z[20:44, 24:40] = 40.0                                       # a box 40 cm away, in the middle
        a, b = 0.004, 0.002                                          # the network's unknown scale and offset
        pred = (1.0 / z - b) / a
        mask = np.zeros_like(z, bool)
        mask[52:, :] = True                                          # floor seen at the bottom only
        fit = fit_scale(pred, floor_z, mask, min_points=20)
        self.assertAlmostEqual(fit[0], a, places=6)
        self.assertAlmostEqual(fit[1], b, places=6)
        self.assertLess(fit[2], 1e-6)
        depth = metric_depth(pred, fit[0], fit[1])
        ahead = forward_cm(depth, y, g)
        cells = grid(ahead, forward_cm(floor_z, y, g))
        centre = cells[4][3]
        self.assertTrue(centre["obstacle"])
        self.assertAlmostEqual(centre["cm"], forward_cm(np.array(40.0), y[32, 0], g), delta=2.0)
        self.assertFalse(cells[7][0]["obstacle"])                    # plain floor


if __name__ == "__main__":
    unittest.main()
