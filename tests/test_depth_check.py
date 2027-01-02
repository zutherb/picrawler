"""The depth grid reaches the policies only while the ultrasonic sensor confirms it."""
import unittest

from services.common.depth_check import AGREE, LAST, TRUST_S, DepthCheck
from services.agent.world import World

BEARINGS = (44.6, 31.9, 19.1, 6.4, -6.4, -19.1, -31.9, -44.6)


def depth(ahead, side=80.0, status="ok"):
    return {"status": status, "columns": [{"bearing_deg": b, "cm": ahead if abs(b) < 10 else side} for b in BEARINGS]}


class DepthCheckTest(unittest.TestCase):

    def setUp(self):
        self.check, self.t = DepthCheck(), 100.0

    def look(self, echo, payload, n=1, heard=True):
        for _ in range(n):
            self.t += 0.5
            if heard:
                self.check.heard(echo, self.t)
            bands = self.check.saw(payload, self.t)
        return bands

    def test_trusted_after_some_matches(self):
        self.assertIsNone(self.look(70.0, depth(74.0), AGREE - 1))
        self.assertEqual(len(self.look(70.0, depth(74.0))), 8)

    def test_distances_along_the_bearing(self):
        """The grid gives them straight ahead, as the picture does; map and policies want the way to the thing."""
        cm = {b["bearing_deg"]: b["cm"] for b in self.look(70.0, depth(74.0, 80.0), AGREE)}
        self.assertAlmostEqual(cm[44.6], 80.0 / 0.712, delta=0.2)
        self.assertAlmostEqual(cm[-6.4], 74.5, delta=0.1)
        far = self.look(70.0, depth(74.0, 120.0))
        self.assertIsNone(far[0]["cm"])                       # 169 cm: out of range, so free

    def test_never_without_the_ultrasonic_sensor(self):
        self.assertIsNone(self.look(None, depth(74.0), 20, heard=False))

    def test_ends_when_the_ultrasonic_sensor_falls_silent(self):
        self.look(70.0, depth(74.0), 5)
        self.assertIsNone(self.look(None, depth(74.0), 2, heard=False))

    def test_walls_that_are_not_there(self):
        """Parquet: 20 cm all around, the echo is far or there is none."""
        self.look(70.0, depth(74.0), 5)
        self.assertIsNone(self.look(180.0, depth(20.0, 20.0), 2))
        self.assertIsNone(self.look(None, depth(20.0, 20.0), 20))

    def test_a_wall_the_camera_misses(self):
        self.look(70.0, depth(74.0), 5)
        self.assertIsNone(self.look(40.0, depth(None), 2))

    def test_open_floor_says_nothing_and_trust_runs_out(self):
        self.look(70.0, depth(74.0), 5)
        self.assertIsNotNone(self.look(None, depth(None, None), 10))
        self.assertIsNone(self.look(None, depth(None, None), int(TRUST_S / 0.5)))

    def test_trust_comes_back(self):
        self.look(70.0, depth(20.0, 20.0), LAST)
        self.assertIsNone(self.look(70.0, depth(74.0), 3))
        self.assertIsNotNone(self.look(70.0, depth(74.0), LAST))

    def test_the_echo_is_not_compared_with_itself(self):
        """The scale was pulled to the echo: the camera alone was 40 % off."""
        self.assertIsNone(self.look(70.0, dict(depth(70.0), columns_unanchored=depth(42.0)["columns"]), 20))
        self.assertIsNotNone(self.look(70.0, dict(depth(70.0), columns_unanchored=depth(76.0)["columns"]), 20))

    def test_no_fit_no_columns(self):
        self.look(70.0, depth(74.0), 5)
        self.assertIsNone(self.look(70.0, depth(74.0, status="no_floor")))
        self.assertIsNone(self.look(70.0, {"status": "ok"}))


class WorldTest(unittest.TestCase):

    def test_checked_depth_is_what_the_policies_see(self):
        t = [100.0]
        world = World(lambda *a: None, wall=lambda: t[0], mono=lambda: t[0])
        for echo, cm, seen in ((70.0, 74.0, True), (180.0, 20.0, False)):
            for _ in range(6):
                t[0] += 0.5
                world.on_message("sensor/ultrasonic/distance", {"cm": echo})
                world.on_message("sensor/vision/depth", depth(cm, cm))
            self.assertEqual(world.snapshot().floor_at is not None, seen)

    def test_the_floor_edge_goes_first(self):
        t = [100.0]
        world = World(lambda *a: None, wall=lambda: t[0], mono=lambda: t[0])
        world.on_message("sensor/vision/floor", {"bands": ["edge"]})
        world.on_message("sensor/vision/depth", depth(20.0))
        self.assertEqual(world.snapshot().floor, ["edge"])


if __name__ == "__main__":
    unittest.main()
