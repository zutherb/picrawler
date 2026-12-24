"""learned_locomotion.search and .unstick, and the trail in the shared contract (no PyBullet)."""
import unittest

try:
    import numpy as np
    from learned_locomotion.goto import contract as C
    from learned_locomotion.goto.world import COLUMNS
    from learned_locomotion.search import world as S
    from learned_locomotion.search.env import SearchSim
    from learned_locomotion.unstick import world as U
    from learned_locomotion.unstick.env import UnstickSim
except ImportError:
    np = None


@unittest.skipIf(np is None, "numpy missing")
class TrailTest(unittest.TestCase):

    def test_where_it_came_from_is_known_after_turning_round(self):
        t = C.Tracker(1, COLUMNS)
        yes = np.array([True])
        for _ in range(100):                                    # 20 s ahead
            t.moved(np.array([[1.0, 0.0]]), np.zeros(1), yes)
        self.assertEqual(t.been().min(), C.RANGE_M)             # all behind, out of the sectors
        t.moved(np.array([[0.0, 0.0]]), np.array([np.pi / C.DT]), yes)
        ahead = t.been()[0, C.SECTORS // 2 - 1:C.SECTORS // 2 + 1].min()
        self.assertAlmostEqual(ahead, C.TRAIL_AGE_S * C.VX_GAIN, delta=0.1)
        t.reset(yes)
        self.assertEqual(t.been().min(), C.RANGE_M)


@unittest.skipIf(np is None, "numpy missing")
class SearchTest(unittest.TestCase):

    def test_the_thing_is_not_in_view_at_first(self):
        for kind, most in (("same", 0.02), ("other", 0.25), ("hidden", 0.02)):    # through the door it may be
            r = S.SearchRooms(64, np.random.default_rng(1), hard=kind)
            self.assertLessEqual(r.detect()[0].mean(), most, kind)
            self.assertGreater(np.minimum(*r.clearance()).min(), 0.0)

    def test_hidden_things_are_not_found_by_turning(self):
        r = S.SearchRooms(48, np.random.default_rng(2), hard="hidden")
        for _ in range(72):
            r.pose[:, 2] += np.radians(5)
            self.assertLessEqual(r.detect()[0].mean(), 0.1)     # the camera sits 7 cm ahead of the centre

    def test_found_when_seen_three_times_running(self):
        r = S.SearchRooms(1, np.random.default_rng(0), hard="same")
        r.obst[:], r.miss[:], r.target_h[:] = 50.0, 0.0, 1.0
        r.pose[0, 2] = np.arctan2(*(r.target[0] - r.pose[0, :2])[::-1])
        looks = [bool(r.there()[0]) for _ in range(4) if r.detect() is not None]
        self.assertEqual(looks, [False, False, True, True])


@unittest.skipIf(np is None, "numpy missing")
class UnstickTest(unittest.TestCase):

    def test_starts_stuck_but_not_inside_anything(self):
        for kind in U.KINDS:
            r = U.StuckRooms(64, np.random.default_rng(1), hard=kind)
            clear = np.minimum(*r.clearance())
            self.assertGreaterEqual(clear.min(), -1e-9, kind)
            self.assertLess(clear.max(), 0.035, kind)
            self.assertFalse(r.there().any(), kind)

    def test_no_sensor_sees_a_hidden_thing_but_the_legs_hit_it(self):
        r = U.StuckRooms(1, np.random.default_rng(0), hard="hidden")
        r.half[:], r.obst[:], r.pose[:] = 3.0, 50.0, 0.0
        r.obst[0, 0], r.obst_r[0, 0], r.hidden[0] = (0.3, 0.0), 0.1, np.arange(8) == 0
        r.us_miss[:] = r.us_echo[:] = 0.0
        self.assertGreater(r.sonar()[0], 2.0)
        self.assertLess(r.cast(np.zeros((1, 1)), everything=True)[0, 0], 0.2)
        self.assertLess(r.clearance()[0][0], 0.05)


@unittest.skipIf(np is None, "numpy missing")
class EnvironmentsTest(unittest.TestCase):

    def test_steps_and_restarts(self):
        for env in (SearchSim, UnstickSim):
            sim, ends = env(8, seed=3), 0
            for _ in range(sim.episode_steps + 1):
                obs, reward, done, _ = sim.step(np.tile([0.3, 0.5], (8, 1)))
                self.assertTrue(np.isfinite(obs).all() and np.abs(obs).max() <= 1.0 + 1e-6)
                self.assertTrue(np.isfinite(reward).all())
                ends += int(done.sum())
            self.assertGreaterEqual(ends, 8)


if __name__ == "__main__":
    unittest.main()
