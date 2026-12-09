"""services/vision/depth.py: relative depth -> cm via the floor, ToF-like grid (numpy)."""
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from services.vision.geometry import CameraGeometry


@unittest.skipIf(np is None, "numpy not installed")
class DepthGridTest(unittest.TestCase):

    def test_floor_fixes_scale_and_a_box_is_an_obstacle(self):
        from services.vision.depth import camera_rays, fit_scale, forward_cm, grid, metric_depth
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



def scene(g):
    """True depth along the optical axis: floor, far wall above, a 40 cm box in the middle."""
    from services.vision.depth import camera_rays
    y, floor_z = camera_rays(g)
    z = np.where(np.isfinite(floor_z), floor_z, 300.0)
    z[int(g.height * 0.3):int(g.height * 0.7), int(g.width * 0.375):int(g.width * 0.625)] = 40.0
    return z


@unittest.skipIf(np is None, "numpy not installed")
class EstimatorTest(unittest.TestCase):

    def make(self, z_for, **kw):
        from services.vision.depth import DepthEstimator

        class Model:
            backend, tpu, size = "stub", True, 64

            def predict(self, rgb):
                g = CameraGeometry(64, 64)
                return (1.0 / z_for(g) - 0.002) / 0.004, 3.0
        return DepthEstimator(Model(), **kw)

    def test_box_is_an_obstacle_column_with_bearing(self):
        from unittest import mock
        est = self.make(scene)
        mask = np.zeros((64, 64), bool)
        mask[56:, :] = True
        with mock.patch("services.vision.floor.floor_mask", return_value=mask):
            d = est.estimate(np.zeros((300, 300, 3), np.uint8), lambda w, h: CameraGeometry(w, h), 10.0)
        self.assertEqual(d["status"], "ok")
        self.assertEqual((len(d["cm"]), len(d["cm"][0])), (8, 8))
        self.assertTrue(d["obstacle"][4][3] and d["obstacle"][4][4])
        self.assertFalse(d["obstacle"][7][0])
        middle = [c for c in d["columns"] if c["cm"] is not None]
        self.assertEqual(len(middle), 2)
        self.assertAlmostEqual(middle[0]["cm"], 40.0, delta=4.0)
        self.assertEqual([round(abs(c["bearing_deg"])) for c in middle], [4, 4])  # 3.6 deg either side of straight ahead
        self.assertIsNone(d["columns"][0]["cm"])                    # far wall above the horizon: too high
        self.assertEqual(d["ms"], 3.0)

    def test_no_floor_holds_the_last_fit_then_reports_it(self):
        from unittest import mock
        est = self.make(scene, hold_s=2.0)
        mask = np.zeros((64, 64), bool)
        mask[56:, :] = True
        frame = np.zeros((300, 300, 3), np.uint8)
        geo = lambda w, h: CameraGeometry(w, h)                      # noqa: E731
        with mock.patch("services.vision.floor.floor_mask", return_value=mask):
            est.estimate(frame, geo, 10.0)
        with mock.patch("services.vision.floor.floor_mask", return_value=np.zeros((64, 64), bool)):
            held = est.estimate(frame, geo, 11.0)
            lost = est.estimate(frame, geo, 13.0)
        self.assertEqual((held["status"], held["fit_age_s"]), ("ok", 1.0))
        self.assertEqual(lost["status"], "no_floor")
        self.assertTrue(all(c is None for row in lost["cm"] for c in row))
        self.assertTrue(all(c["cm"] is None for c in lost["columns"]))


@unittest.skipIf(np is None, "numpy not installed")
class VisionDepthTest(unittest.TestCase):

    def test_fake_depth_is_published_at_the_rate_and_counted_on_the_tpu(self):
        from services.vision.__main__ import Vision
        from services.vision.camera import FrameBuffer
        from services.vision.depth import FakeDepth

        class Bus:
            def __init__(self):
                self.sent = []

            def publish(self, topic, payload, *a, **kw):
                self.sent.append((topic, payload))

            def publish_status(self, *a, **kw):
                self.sent.append(("status", kw))

        bus = Bus()
        vision = Vision(bus, None, FrameBuffer(), lambda: None, {"mode": "off"}, {"enabled": False},
                        privacy_cfg={"blur_faces": False}, depth_factory=FakeDepth, depth_cfg={"rate_hz": 2.0})
        vision.load_depth()
        vision.publish_depth(None)
        vision.publish_depth(None)                                   # too soon
        grids = [p for t, p in bus.sent if t == "sensor/vision/depth"]
        self.assertEqual(len(grids), 1)
        self.assertEqual(grids[0]["status"], "ok")
        vision.publish_status()
        self.assertTrue(bus.sent[-1][1]["depth"])

    def test_missing_model_is_an_error_not_a_crash(self):
        from services.vision.__main__ import Vision
        from services.vision.camera import FrameBuffer

        def broken():
            raise OSError("no such file")
        vision = Vision(None, None, FrameBuffer(), lambda: None, {"mode": "off"}, {"enabled": False},
                        privacy_cfg={"blur_faces": False}, depth_factory=broken)
        vision.load_depth()
        self.assertIsNone(vision.depth)
        self.assertIn("no depth model", vision.depth_error)
        vision.publish_depth(np.zeros((300, 300, 3), np.uint8))       # nothing to do, no exception


if __name__ == "__main__":
    unittest.main()
