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

    def test_points_only_on_request_and_only_what_stands_on_the_floor(self):
        from unittest import mock
        est = self.make(scene)
        mask = np.zeros((64, 64), bool)
        mask[56:, :] = True
        frame, geo = np.zeros((300, 300, 3), np.uint8), (lambda w, h: CameraGeometry(w, h))
        with mock.patch("services.vision.floor.floor_mask", return_value=mask):
            self.assertNotIn("points", est.estimate(frame, geo, 10.0))
            d = est.estimate(frame, geo, 10.5, with_points=True)
        pts = d["points"]
        # the box in blocks of 2 x 2 pixels, nothing of the floor, nothing of the wall 300 cm away
        self.assertGreater(len(pts), 40)
        self.assertTrue(all(abs(b) < 8 and 36 <= cm <= 42 and 3 <= h <= 200 for b, cm, h in pts), pts[:5])
        # camera 9 cm up, tilted down: the box's front shows 0-8 cm high, the bottom 3 cm count as floor
        self.assertEqual(sorted({h for _, _, h in pts}), [3, 4, 5, 6, 7, 8])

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


def ahead_of(g, cm):
    """Depth along the optical axis of a wall `cm` ahead, per pixel."""
    from services.vision.depth import camera_rays
    y, _ = camera_rays(g)
    return cm / (np.cos(g.tilt) - y * np.sin(g.tilt))


@unittest.skipIf(np is None, "numpy not installed")
class DropAndEchoTest(unittest.TestCase):

    def test_floor_ending_60_cm_ahead_is_a_drop_and_does_not_bend_the_fit(self):
        from services.vision.depth import (camera_rays, columns, drops, fit_scale, forward_cm, metric_depth,
                                           nearest_drop)
        g = CameraGeometry(64, 64)
        y, floor_z = camera_rays(g)
        floor_ahead = forward_cm(floor_z, y, g)
        lower = floor_z * (g.height_cm + 30.0) / g.height_cm       # the floor 30 cm further down
        z = np.where(np.isfinite(floor_z), np.where(floor_ahead > 60.0, lower, floor_z), 300.0)
        pred = (1.0 / z - 0.002) / 0.004
        mask = np.isfinite(floor_z)                                  # it all looks like floor
        a, b, rms = fit_scale(pred, floor_z, mask, min_points=20)
        self.assertAlmostEqual(a, 0.004, places=5)                   # the outliers were left out
        self.assertLess(rms, 0.01)
        ahead = forward_cm(metric_depth(pred, a, b), y, g)
        edge = drops(ahead, floor_ahead)
        self.assertIsNone(edge[7][3])                                # right in front: floor
        cols = columns([[{"cm": None, "obstacle": False}] * 8], g)
        self.assertAlmostEqual(nearest_drop(edge, cols), 60.0, delta=8.0)

    def test_plain_floor_and_a_wall_have_no_drop(self):
        from services.vision.depth import camera_rays, drops, forward_cm
        g = CameraGeometry(64, 64)
        y, floor_z = camera_rays(g)
        z = np.minimum(np.where(np.isfinite(floor_z), floor_z, np.inf), ahead_of(g, 80.0))
        edge = drops(forward_cm(z, y, g), forward_cm(floor_z, y, g))
        self.assertTrue(all(c is None for row in edge for c in row))

    def make(self, z):
        from services.vision.depth import DepthEstimator

        class Model:
            backend, tpu, size = "stub", True, 64

            def predict(self, rgb):
                return (1.0 / z - 0.002) / 0.004, 3.0
        return DepthEstimator(Model())

    def test_a_fitting_echo_anchors_the_scale_a_far_off_one_is_ignored(self):
        from unittest import mock
        from services.vision.depth import camera_rays
        g = CameraGeometry(64, 64)
        _, floor_z = camera_rays(g)
        z = np.minimum(np.where(np.isfinite(floor_z), floor_z, np.inf), ahead_of(g, 80.0))
        mask = np.isfinite(floor_z) & (z == floor_z)
        frame, geo = np.zeros((300, 300, 3), np.uint8), (lambda w, h: CameraGeometry(w, h))
        with mock.patch("services.vision.floor.floor_mask", return_value=mask):
            good = self.make(z).estimate(frame, geo, 10.0, echo_cm=80.0)
            off = self.make(z).estimate(frame, geo, 10.0, echo_cm=30.0)
            none = self.make(z).estimate(frame, geo, 10.0)
        self.assertTrue(good["echo_anchor"])
        self.assertFalse(off["echo_anchor"])
        self.assertFalse(none["echo_anchor"])
        self.assertAlmostEqual(good["cm"][3][4], 80.0, delta=3.0)
        self.assertEqual(good["columns_unanchored"], none["columns"])           # the camera alone, whatever the echo said
        self.assertIsNone(good["drop_cm"])

    def test_an_echo_that_bends_the_fit_makes_no_cliff(self):
        """The network squeezes distances, so floor and wall do not lie on one line."""
        from unittest import mock
        from services.vision.depth import DepthEstimator, camera_rays, drops, forward_cm, metric_depth
        g = CameraGeometry(64, 64, 102.0, 67.0, 9.0, -1.0)
        y, floor_z = camera_rays(g)
        z = np.minimum(np.where(np.isfinite(floor_z), floor_z, np.inf), ahead_of(g, 140.0))
        mask = np.isfinite(floor_z) & (z == floor_z)

        class Squeezing:
            backend, tpu, size = "stub", True, 64

            def predict(self, rgb):
                return (1.0 / z) ** 0.8, 3.0
        estimator = DepthEstimator(Squeezing())
        with mock.patch("services.vision.floor.floor_mask", return_value=mask):
            seen = estimator.estimate(np.zeros((300, 300, 3), np.uint8), lambda w, h: g, 10.0, echo_cm=100.0)
        self.assertTrue(seen["echo_anchor"])
        bent = metric_depth((1.0 / z) ** 0.8, *estimator._fit[:2])
        with_echo = drops(forward_cm(bent, y, g), forward_cm(floor_z, y, g))
        self.assertTrue(any(c for row in with_echo for c in row))    # what the cliff stop used to see
        self.assertIsNone(seen["drop_cm"])

    def test_the_anchor_pulls_a_poor_floor_fit_toward_the_echo(self):
        from services.vision.depth import camera_rays, fit_scale, metric_depth
        g = CameraGeometry(64, 64)
        _, floor_z = camera_rays(g)
        z = np.minimum(np.where(np.isfinite(floor_z), floor_z, np.inf), ahead_of(g, 100.0))
        noisy = z * (1 + 0.06 * np.random.default_rng(1).standard_normal(z.shape))
        pred = (1.0 / noisy - 0.002) / 0.004
        mask = np.zeros_like(z, bool)
        mask[58:, :] = True                                          # a strip of floor right in front
        wall = (31, 32)
        error = lambda fit: abs(metric_depth(pred[wall], fit[0], fit[1]) - z[wall]) / z[wall]   # noqa: E731
        plain = fit_scale(pred, floor_z, mask, min_points=20)
        anchored = fit_scale(pred, floor_z, mask, min_points=20,
                             anchor=((1.0 / z[wall] - 0.002) / 0.004, z[wall], 0.3 * mask.sum()))
        self.assertLess(error(anchored), error(plain))
        self.assertLess(error(anchored), 0.05)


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

    def test_points_go_out_on_their_own_topic_once_a_second(self):
        from unittest import mock
        from services.vision.__main__ import Vision
        from services.vision.camera import FrameBuffer
        from services.vision.depth import FakeDepth
        sent = []
        bus = mock.Mock()
        bus.publish.side_effect = lambda topic, payload, *a, **kw: sent.append((topic, payload))
        vision = Vision(bus, None, FrameBuffer(), lambda: None, {"mode": "off"}, {"enabled": False},
                        privacy_cfg={"blur_faces": False}, depth_factory=FakeDepth,
                        depth_cfg={"rate_hz": 4.0, "points_rate_hz": 1.0})
        vision.load_depth()
        clock = [100.0]
        with mock.patch("services.vision.__main__.time.monotonic", side_effect=lambda: clock[0]):
            for _ in range(8):                                       # 2 s at the grid's 4 Hz
                vision.publish_depth(None)
                clock[0] += 0.25
        grids = [p for t, p in sent if t == "sensor/vision/depth"]
        clouds = [p for t, p in sent if t == "sensor/vision/points"]
        self.assertEqual((len(grids), len(clouds)), (8, 2))
        self.assertTrue(all("points" not in g for g in grids))
        self.assertTrue(clouds[0]["points"] and all(len(p) == 3 for p in clouds[0]["points"]))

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


@unittest.skipIf(np is None, "numpy not installed")
class FloorTakenForNearTest(unittest.TestCase):

    def test_what_is_as_low_as_the_floor_is_no_obstacle(self):
        from services.vision.depth import columns
        from services.vision.geometry import CameraGeometry
        cells = [[{"cm": 53.5, "obstacle": True, "height_cm": 20.4}], [{"cm": 14.3, "obstacle": True, "height_cm": 2.6}]]
        self.assertEqual(columns(cells, CameraGeometry(64, 64))[0]["cm"], 53.5)
        self.assertEqual(columns(cells[1:], CameraGeometry(64, 64))[0]["cm"], None)
        cells[1][0]["height_cm"] = 4.0
        self.assertEqual(columns(cells, CameraGeometry(64, 64))[0]["cm"], 14.3)


@unittest.skipIf(np is None, "numpy not installed")
class LeaningTest(unittest.TestCase):
    """The body stands crooked, a wall at 120 cm (on the robot 2027-01-02: everything at 12-32 cm)."""

    CFG = {"hfov_deg": 102.0, "vfov_deg": 67.0, "height_cm": 9.0, "tilt_deg": -7.0, "body_roll_deg": 1.0, "body_pitch_deg": -4.0}

    def columns(self, roll, pitch, known):
        from unittest import mock
        from services.vision import depth, floor
        from services.vision.geometry import CameraGeometry
        real = CameraGeometry.from_config(self.CFG, 64, 64, roll, pitch)
        _, floor_z = depth.camera_rays(real)
        y = (np.arange(64) + 0.5 - real.cy)[:, None] / real.fy
        ahead = real.level(depth.camera_x(real), y)[1]
        z = np.fmin(floor_z, np.where(ahead > 0, 120.0 / ahead, np.nan))
        model = mock.Mock(size=64)
        model.predict = lambda frame: ((100.0 / z).astype(np.float32), 1.0)
        with mock.patch.object(floor, "floor_mask", lambda frame: floor_z <= z):
            d = depth.DepthEstimator(model).estimate(np.zeros((64, 64, 3), np.uint8), lambda w, h: CameraGeometry.from_config(
                self.CFG, w, h, *((roll, pitch) if known else ())), 1.0)
        return [c["cm"] for c in d["columns"]]

    def test_a_known_lean_shows_the_wall_where_it_is(self):
        for roll, pitch in ((12.0, 12.0), (-12.0, 8.0), (12.0, -12.0), (0.0, 0.0)):
            self.assertTrue(all(abs(cm - 120.0) < 3.0 for cm in self.columns(roll, pitch, True)), (roll, pitch))
        self.assertLess(min(self.columns(12.0, 12.0, False)), 30.0)

    def test_signs_and_the_floor_point(self):
        from services.vision.geometry import CameraGeometry
        level, nose_down, right_down = (CameraGeometry.from_config(self.CFG, 64, 64, r, p) for r, p in ((0, 0), (0, 10), (10, 0)))
        self.assertLess(nose_down.ground(32, 60)[0], level.ground(32, 60)[0])
        self.assertLess(right_down.ground(60, 60)[0], right_down.ground(4, 60)[0])      # the right side is nearer the floor

    def test_the_service_takes_the_difference_to_the_measured_stance(self):
        from services.vision.__main__ import Vision
        from services.vision.camera import FrameBuffer
        import time
        vision = Vision(None, None, FrameBuffer(), lambda: None, {"mode": "off"}, {"enabled": False}, self.CFG)
        self.assertEqual(vision.leaning(time.monotonic()), (0.0, 0.0))
        vision.on_message("sensor/imu/attitude", {"roll": 13.0, "pitch": 8.0})
        self.assertEqual(vision.leaning(time.monotonic()), (12.0, 12.0))
        self.assertEqual(vision.leaning(time.monotonic() + 2.0), (0.0, 0.0))             # the IMU is gone


if __name__ == "__main__":
    unittest.main()
