"""learned_locomotion.follow and .roam: the walking person, the visited floor, missing sensors (no PyBullet)."""
import os
import unittest

try:
    import numpy as np
    from learned_locomotion.follow import world as F
    from learned_locomotion.follow.env import FollowSim
    from learned_locomotion.goto import contract as C
    from learned_locomotion.goto.env import GotoSim
    from learned_locomotion.goto.world import ROBOT_R
    from learned_locomotion.roam import world as R
    from learned_locomotion.roam.env import RoamSim
    from learned_locomotion.route.env import RouteSim
except ImportError:
    np = None


@unittest.skipIf(np is None, "numpy missing")
class PersonTest(unittest.TestCase):

    def test_walks_stays_in_the_room_and_off_the_furniture(self):
        for kind in F.KINDS:
            r = F.PersonRooms(16, np.random.default_rng(2), hard=kind)
            start, way = r.target.copy(), np.zeros(16)
            for _ in range(400):
                before = r.target.copy()
                r.advance(0.2)
                way += np.hypot(*(r.target - before).T)
                self.assertTrue((np.abs(r.target) < r.half).all())
                gap = np.hypot(*(r.obst - r.target[:, None]).transpose(2, 0, 1)) - r.obst_r - r.target_r[:, None]
                self.assertGreater(gap.min(), 0.0)
            self.assertGreater(np.median(way), 0.5)
            self.assertFalse(np.allclose(start, r.target))

    def test_does_not_walk_into_the_robot(self):
        r = F.PersonRooms(1, np.random.default_rng(0), hard="brisk")
        r.half[:], r.obst[:], r.pose[:] = 3.0, 50.0, 0.0
        r.target[:], r.target_r[:], r.goal[:], r.speed[:], r.wait[:] = (1.0, 0.0), 0.1, (-1.0, 0.0), 0.5, 0.0
        for _ in range(8):
            r.advance(0.2)
        gap = float(np.hypot(*r.target[0])) - 0.1 - ROBOT_R
        self.assertGreater(gap, F.PERSON_GAP - 0.01)
        self.assertLess(gap, 0.8)


@unittest.skipIf(np is None, "numpy missing")
class RoamTest(unittest.TestCase):

    def test_floor_counts_once(self):
        r = R.RoamRooms(1, np.random.default_rng(0), hard="empty")
        self.assertGreater(int(r.visit()[0]), 0)
        self.assertEqual(int(r.visit()[0]), 0)
        r.pose[0, 0] += 0.5
        self.assertGreater(int(r.visit()[0]), 0)

    def test_there_is_nothing_to_see(self):
        r = R.RoamRooms(8, np.random.default_rng(0))
        self.assertFalse(r.detect()[0].any())
        self.assertGreater(r.clearance()[0].min(), 0.0)


@unittest.skipIf(np is None, "numpy missing")
class EnvironmentsTest(unittest.TestCase):

    def test_steps_and_restarts(self):
        for env in (FollowSim, RoamSim):
            sim, ends = env(8, seed=3), 0
            for _ in range(sim.episode_steps + 1):
                obs, reward, done, _ = sim.step(np.tile([0.3, 0.5], (8, 1)))
                self.assertTrue(np.isfinite(obs).all() and np.abs(obs).max() <= 1.0 + 1e-6)
                self.assertTrue(np.isfinite(reward).all())
                ends += int(done.sum())
            self.assertEqual(ends, 8)

    def test_all_are_trained_with_every_sensor_missing_at_times(self):
        for env in (GotoSim, RouteSim, FollowSim, RoamSim):
            sim = env(256, seed=1)
            for flag, name in ((21, "sonar_ok"), (23, "imu_ok"), (30, "floor_ok")):
                share = 1 - getattr(sim.rooms, name).mean()
                self.assertTrue(0.1 < share < 0.4, (env.__name__, name, share))
                np.testing.assert_array_equal(sim.obs[:, flag] > 0, getattr(sim.rooms, name))
            blind = ~sim.rooms.floor_ok
            self.assertTrue((sim.obs[blind, 8:20] == 1.0).all())

    def test_shipped_policies_fit_the_contract(self):
        folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "learned_locomotion", "policies")
        for name, env in (("goto", GotoSim), ("route", RouteSim), ("follow", FollowSim), ("roam", RoamSim)):
            cmd = C.Policy(os.path.join(folder, name + ".npz"))(env(8, seed=0).obs)
            self.assertEqual(cmd.shape, (8, C.ACT_DIM))
            self.assertTrue(np.isfinite(cmd).all())


if __name__ == "__main__":
    unittest.main()
