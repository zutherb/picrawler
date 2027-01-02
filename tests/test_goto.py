"""learned_locomotion.goto: observation contract, room geometry and the fast environment (no PyBullet)."""
import os
import tempfile
import unittest

try:
    import numpy as np
    from learned_locomotion.goto import contract as C
    from learned_locomotion.goto import world as W
    from learned_locomotion.goto.env import GotoSim
except ImportError:  # pragma: no cover
    np = None


@unittest.skipIf(np is None, "numpy missing")
class TrackerTest(unittest.TestCase):

    def one(self):
        return C.Tracker(1, 1), np.ones(1, bool)

    def test_target_memory_turns_with_the_robot(self):
        t, yes = self.one()
        t.saw(yes, np.zeros(1), np.ones(1), yes, np.full(1, 0.3))
        for _ in range(10):                                         # turn left 0.5 rad on the spot
            t.moved(np.zeros((1, 2)), np.full(1, 0.25), yes)
        obs = t.observe(np.full(1, 3.0), yes, np.zeros(1), yes, yes)[0]
        self.assertEqual((obs[0], obs[5]), (0.0, 1.0))              # remembered, not in view
        self.assertAlmostEqual(float(np.arctan2(obs[1], obs[2])), -0.5, places=5)
        self.assertAlmostEqual(float(obs[4]) * C.RANGE_M, 1.0, places=5)
        self.assertAlmostEqual(float(obs[6]), 10 * C.DT / C.FORGET_S, places=5)

    def test_obstacle_lands_in_its_sector_and_is_forgotten(self):
        t, yes = self.one()
        t.saw_floor(np.radians([[30.0]]), np.array([[0.5]]))
        free = t.sectors()[0]
        self.assertEqual(np.flatnonzero(free < C.RANGE_M).tolist(), [7])      # 20 .. 40 degrees left
        obs = t.observe(np.zeros(1), ~yes, np.zeros(1), ~yes, ~yes)[0]
        self.assertEqual((obs[20], obs[21], obs[23], obs[30]), (0.0, 0.0, 0.0, 0.0))        # missing sensors
        self.assertEqual(obs[29], 1.0)                                        # straight ahead is free
        for _ in range(t.slots):
            t.saw_floor(np.zeros((1, 1)), np.full((1, 1), np.nan))
        self.assertTrue((t.sectors() == C.RANGE_M).all())

    def test_echo_is_remembered_beside_the_robot(self):
        t, yes = self.one()
        t.saw_floor(np.zeros((1, 1)), np.full((1, 1), np.nan))
        t.heard(np.full(1, 0.5), yes)
        self.assertLess(t.observe(np.full(1, 0.5), yes, np.zeros(1), yes, ~yes)[0][29], 0.4)
        for _ in range(8):                                          # turn left 0.8 rad, the echo stays on the right
            t.moved(np.zeros((1, 2)), np.full(1, 0.5), yes)
        self.assertEqual(np.flatnonzero(t.sectors()[0] < C.RANGE_M).tolist(), [3])       # -60 .. -40 degrees
        t.reset(yes)
        t.heard(np.full(1, 0.5), ~yes)                              # no sensor, no obstacle
        self.assertTrue((t.sectors() == C.RANGE_M).all())

    def test_arrived_needs_the_target_in_front(self):
        yes, no = np.ones(1, bool), np.zeros(1, bool)
        far, near = np.full(1, 2.0), np.full(1, 0.4)
        self.assertTrue(C.arrived(yes, np.zeros(1), near, yes, far, yes)[0])
        self.assertTrue(C.arrived(yes, np.zeros(1), far, no, near, yes)[0])
        self.assertFalse(C.arrived(yes, np.zeros(1), far, yes, near, yes)[0])     # an obstacle beside the line
        self.assertFalse(C.arrived(yes, np.full(1, 0.6), near, yes, near, yes)[0])
        self.assertFalse(C.arrived(no, np.zeros(1), near, yes, near, yes)[0])
        self.assertFalse(C.arrived(yes, np.zeros(1), far, yes, near, no)[0])

    def test_policy_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "p.npz")
            np.savez(path, w0=np.zeros((4, C.OBS_DIM)), b0=np.zeros(4), w1=np.zeros((2, 4)), b1=np.array([-5.0, 5.0]))
            np.testing.assert_allclose(C.Policy(path)(np.zeros((3, C.OBS_DIM))), [[C.VX_MIN, 1.0]] * 3)
            np.savez(path, w0=np.zeros((2, 7)), b0=np.zeros(2))
            with self.assertRaises(ValueError):
                C.Policy(path)


@unittest.skipIf(np is None, "numpy missing")
class RoomsTest(unittest.TestCase):

    def room(self):
        r = W.Rooms(1, np.random.default_rng(0))
        r.half[:], r.pose[:] = 2.0, 0.0
        r.obst[:], r.target[:], r.target_r[:], r.target_h[:] = W.FAR, (1.066, 0.0), 0.1, 0.3
        for name in ("tilt_err", "bearing_err", "miss", "us_miss", "us_echo"):
            getattr(r, name)[:] = 0.0
        return r

    def test_cast_and_detect(self):
        r = self.room()
        np.testing.assert_allclose(r.cast(np.array([[0.0, np.pi / 2, np.pi]]))[0], [0.9, 2.0, 2.066], atol=1e-6)
        seen, bearing, dist, ok, _ = r.detect()
        self.assertTrue(seen[0] and ok[0])
        self.assertAlmostEqual(float(bearing[0]), 0.0, delta=0.08)
        self.assertAlmostEqual(float(dist[0]), 0.9, delta=0.25)
        r.obst[0, 0], r.obst_r[0, 0] = (0.6, 0.0), 0.15             # hidden behind an obstacle
        self.assertFalse(any(r.detect()[0][0] for _ in range(20)))
        r.obst[:], r.pose[0, 2] = W.FAR, np.pi                      # behind the robot
        self.assertFalse(any(r.detect()[0][0] for _ in range(20)))

    def test_column_errors_stay_with_the_room(self):
        """As measured on the robot: too near by about the same in every picture, sometimes things that are not there."""
        from learned_locomotion.goto.world import ColumnErrors
        errors = ColumnErrors(200, np.random.default_rng(0))
        for i in range(200):
            errors.reset(i)
        d = np.stack([errors(np.full((200, 8), 1.0)) for _ in range(60)])
        middle = d[:, :, 3:5]
        self.assertTrue(0.88 < np.nanmedian(middle) < 0.97)
        self.assertLess(np.nanmedian(np.nanstd(middle, axis=0)), 0.05)              # within a room
        self.assertGreater(np.nanstd(np.nanmean(middle, axis=0)), 0.05)             # from room to room
        self.assertGreater(np.nanmin(middle), 0.6)                                  # nothing invented in the middle
        near = (d[:, :, [0, 7]] < 0.6).any(axis=(0, 2))
        self.assertTrue(0.3 < near.mean() < 0.6)

    def test_rooms_start_free(self):
        for kind in ("open", "behind", "blocked"):
            r = W.Rooms(64, np.random.default_rng(1), hard=kind)
            around, target = r.clearance()
            self.assertGreater(min(around.min(), target.min()), 0.0)


@unittest.skipIf(np is None, "numpy missing")
class GotoSimTest(unittest.TestCase):

    def test_steps_and_restarts(self):
        sim, ends = GotoSim(32, seed=3), 0
        for _ in range(460):                                        # one more than a whole episode
            obs, reward, done, info = sim.step(np.tile([0.0, 1.0], (32, 1)))
            self.assertTrue(np.isfinite(obs).all() and np.abs(obs).max() <= 1.0 + 1e-6)
            self.assertTrue(np.isfinite(reward).all())
            ends += int(done.sum())
        self.assertGreaterEqual(ends, 32)

    def test_walks_as_measured(self):
        sim = GotoSim(1, seed=0, hard="open", randomize=False)
        sim.rooms.half[:], sim.rooms.pose[:], sim.rooms.obst[:], sim.rooms.target[:] = 9.0, 0.0, W.FAR, (8.0, 0.0)
        for _ in range(25):
            sim.step(np.array([[1.0, 0.0]]))
        self.assertAlmostEqual(float(sim.rooms.pose[0, 0]), 5 * C.VX_GAIN, delta=0.03)


if __name__ == "__main__":
    unittest.main()
