"""learned_locomotion.route: homes, the report from the map and the fast environment (no PyBullet)."""
import unittest

try:
    import numpy as np
    from learned_locomotion.route import world as W
    from learned_locomotion.route.env import RouteSim
    from learned_locomotion.route.evaluate import Map
except ImportError:
    np = None


def home(kind, seed=0):
    h = W.Homes(1, np.random.default_rng(seed), hard=kind)
    h.err[:], h.err_scale[:], h.err_turn[:] = 0.0, 0.0, 0.0  # exact position
    return h


@unittest.skipIf(np is None, "numpy missing")
class HomesTest(unittest.TestCase):

    def test_start_is_free_and_the_goal_not_a_thing(self):
        for kind in W.KINDS:
            h = W.Homes(32, np.random.default_rng(1), hard=kind)
            self.assertGreater(h.clearance()[0].min(), 0.0)
            self.assertFalse(h.there().any())
            self.assertEqual((~h.mapped & (h.obst[:, :, 0] < W.FAR)).any(axis=1).all(), kind == "new")

    def test_a_closed_wall_is_not_passable(self):
        half, start, goal = np.array([1.5, 1.0]), np.array([-1.0, 0.0]), np.array([1.0, 0.0])
        ys = np.arange(-1.0, 1.01, 0.09)
        wall = np.stack([np.zeros(len(ys)), ys], axis=1)
        self.assertFalse(W.passable(half, wall, np.full(len(ys), 0.05), start, goal))
        door = wall[np.abs(ys) > 0.4]
        self.assertTrue(W.passable(half, door, np.full(len(door), 0.05), start, goal))

    def test_reports_come_once_a_second_and_point_at_the_door(self):
        h = home("door")
        h.look[:] = 10.0
        seen, bearing, dist, _, _ = h.detect()
        self.assertTrue(seen[0])
        way = h.nodes[0, 0] - h.pose[0, :2]
        self.assertAlmostEqual(float(dist[0]), float(np.hypot(*way)), delta=0.03)
        off = float(bearing[0]) - (np.arctan2(way[1], way[0]) - h.pose[0, 2])
        self.assertLess(abs((off + np.pi) % (2 * np.pi) - np.pi), 0.25)
        self.assertEqual([bool(h.detect()[0][0]) for _ in range(5)], [False] * 4 + [True])

    def test_position_error_grows_with_the_way(self):
        h = home("open")
        h.err_scale[:] = 0.1
        h.localize()
        before = h.err[0, 0]
        h.pose[0, 0] += 1.0
        h.localize()
        self.assertAlmostEqual(float(h.err[0, 0] - before), 0.1, delta=0.02)


@unittest.skipIf(np is None, "numpy missing")
class MapTest(unittest.TestCase):

    def test_new_things_are_not_on_the_map_until_seen(self):
        h = home("new")
        known = Map(h)
        c, r = h.obst[0][W.WALL_SLOTS + W.FURNITURE], h.obst_r[0][W.WALL_SLOTS + W.FURNITURE]
        cell = known.grid.key(*(c * 100))
        self.assertLess(known.grid.cells[cell], 0)
        h.pose[0] = (c[0] - r - 0.3, c[1], 0.0)                     # 30 cm in front of it
        for _ in range(5):
            known.feed(0.3)
        self.assertGreater(known.grid.cells[known.grid.key((c[0] - r) * 100, c[1] * 100)], known.logic.SHOW)

    def test_route_bearing_is_positive_to_the_left(self):
        h = home("open")
        h.half[:], h.obst[:], h.pose[:], h.target[:] = 2.0, W.FAR, 0.0, (0.0, 1.5)
        route = Map(h).route()
        self.assertEqual(route["status"], "target")
        self.assertAlmostEqual(route["bearing_deg"], 90.0, delta=6.0)


@unittest.skipIf(np is None, "numpy missing")
class RouteSimTest(unittest.TestCase):

    def test_steps_and_restarts(self):
        sim, ends = RouteSim(16, seed=3), 0
        for _ in range(sim.episode_steps + 1):
            obs, reward, done, _ = sim.step(np.tile([0.0, 1.0], (16, 1)))
            self.assertTrue(np.isfinite(obs).all() and np.abs(obs).max() <= 1.0 + 1e-6)
            self.assertTrue(np.isfinite(reward).all())
            ends += int(done.sum())
        self.assertGreaterEqual(ends, 16)


if __name__ == "__main__":
    unittest.main()
