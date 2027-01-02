"""Live map: dead reckoning from IMU yaw and walking commands, fading grid."""
import math
import unittest

from services.mapper.logic import DeadReckoning, Grid, WorldMapper


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


class DeadReckoningTest(unittest.TestCase):

    def walk(self, pose, cmd_id, name="forward", steps=10, speed=100):
        pose.on_command({"id": cmd_id, "name": name, "steps": steps, "speed": speed})

    def test_finished_walk_counts_all_steps(self):
        pose = DeadReckoning(step_cm=4.5, step_s=0.5)
        pose.on_yaw(30.0)                       # the first yaw is the reference: heading 0
        self.walk(pose, "a")
        pose.on_motion({"status": "running", "command_id": "a"}, 0.0)
        pose.on_motion({"status": "idle", "command_id": "a"}, 1.0)    # faster than the assumed pace
        self.assertAlmostEqual(pose.y, 45.0)
        self.assertAlmostEqual(pose.x, 0.0)
        self.assertAlmostEqual(pose.distance, 45.0)

    def test_stopped_walk_keeps_what_was_covered(self):
        pose = DeadReckoning(step_cm=4.5, step_s=0.5)          # 9 cm/s at speed 100
        pose.on_yaw(0.0)
        self.walk(pose, "a")
        pose.on_motion({"status": "running", "command_id": "a"}, 0.0)
        pose.on_stop(2.0)
        pose.on_motion({"status": "idle", "command_id": "a"}, 2.5)
        self.assertAlmostEqual(pose.y, 18.0)

    def test_heading_left_and_backward(self):
        pose = DeadReckoning(step_cm=5.0)
        pose.on_yaw(0.0)
        pose.on_yaw(90.0)                       # turned left: ahead is now -x
        self.walk(pose, "a", steps=2)
        pose.on_motion({"status": "running", "command_id": "a"}, 0.0)
        pose.on_motion({"status": "idle", "command_id": "a"}, 0.1)
        self.assertAlmostEqual(pose.x, -10.0)
        self.walk(pose, "b", name="backward", steps=1)
        pose.on_motion({"status": "running", "command_id": "b"}, 1.0)
        pose.on_motion({"status": "idle", "command_id": "b"}, 1.1)
        self.assertAlmostEqual(pose.x, -5.0)
        self.assertAlmostEqual(pose.distance, 15.0)

    def test_turns_and_unknown_commands_do_not_move(self):
        pose = DeadReckoning()
        pose.on_yaw(0.0)
        pose.on_command({"id": "t", "name": "turn left", "steps": 3})
        pose.on_motion({"status": "running", "command_id": "t"}, 0.0)
        pose.on_motion({"status": "running", "command_id": "x"}, 0.5)
        pose.on_motion({"status": "idle", "command_id": "t"}, 1.0)
        self.assertEqual((pose.x, pose.y, pose.distance), (0.0, 0.0, 0.0))


class GridTest(unittest.TestCase):

    def test_cone_free_then_occupied(self):
        g = Grid(cell_cm=5.0)
        for _ in range(2):
            g.cone(0.0, 0.0, 0.0, 52.0, 15.0, 200.0)
        rows = g.window(0.0, 0.0, 100.0)        # 40 x 40, row r covers y (19 - r) * 5 .. (20 - r) * 5
        self.assertEqual(rows[9][20], "#")                        # 50-55 cm ahead
        self.assertEqual(rows[15][20], ".")                       # 20-25 cm ahead
        self.assertEqual(rows[30][20], "?")                       # behind: never seen

    def test_no_echo_only_free(self):
        g = Grid(cell_cm=5.0)
        for _ in range(2):
            g.cone(0.0, 0.0, 0.0, None, 15.0, 100.0)
        rows = g.window(0.0, 0.0, 150.0)
        self.assertNotIn("#", "".join(rows))
        self.assertIn(".", "".join(rows))

    def test_decay_forgets(self):
        g = Grid()
        g.cone(0.0, 0.0, 0.0, 50.0, 15.0, 200.0)
        g.decay(0.01)
        self.assertEqual(g.cells, {})


class WorldMapperTest(unittest.TestCase):

    def setUp(self):
        self.sent = []
        self.mono = Clock(100.0)
        self.mapper = WorldMapper(lambda *m: self.sent.append(m), {"step_cm": 5.0, "publish_s": 1.0},
                                  mono=self.mono, wall=Clock(1_762_900_000.0))

    def maps(self):
        return [m[1] for m in self.sent if m[0] == "map/world"]

    def yaw(self, yaw, tilt=0.0):
        self.mapper.on_message("sensor/imu/attitude", {"yaw": yaw, "tilt": tilt, "roll": 0, "pitch": 0})

    def test_waits_for_the_imu(self):
        self.mapper.tick()
        self.mono.t += 2
        self.mapper.tick()
        self.assertEqual(self.maps(), [{"status": "waiting_imu", "ts": 1_762_900_000.0}])
        self.mapper.on_message("sensor/ultrasonic/distance", {"cm": 40.0})
        self.assertEqual(self.mapper.grid.cells, {})                 # no heading, nothing drawn

    def test_maps_while_walking(self):
        self.yaw(10.0)
        self.mapper.on_message("sensor/ultrasonic/distance", {"cm": 42.0})
        self.mapper.on_message("cmd/action", {"id": "a", "name": "forward", "steps": 4, "speed": 50})
        self.mapper.on_message("state/motion", {"status": "running", "command_id": "a"})
        self.mono.t += 0.5
        self.yaw(10.0)
        self.mapper.on_message("state/motion", {"status": "idle", "command_id": "a"})
        self.mapper.tick()
        m = self.maps()[-1]
        self.assertEqual(m["status"], "mapping")
        self.assertEqual(m["pose"], {"x_cm": 0.0, "y_cm": 20.0, "heading_deg": 0.0})
        self.assertEqual(m["distance_cm"], 20.0)
        self.assertEqual(len(m["grid"]), 60)
        # the obstacle seen 42 cm ahead of the start (cell 40-45) is now 20-25 cm ahead
        self.assertEqual(m["grid"][25][30], "#")
        self.assertEqual(self.sent[-1][2:], (0, True))                # retained

    def test_depth_is_drawn_only_while_the_echo_confirms_it(self):
        for echo, drawn in ((50.0, True), (180.0, False), ("no sensor", False)):
            self.setUp()
            for _ in range(8):                          # the camera says: walls at 52 cm, ahead and at the side
                self.mono.t += 0.5
                self.yaw(0.0)
                if echo != "no sensor":
                    self.mapper.on_message("sensor/ultrasonic/distance", {"cm": echo})
                self.mapper.on_message("sensor/vision/depth", {
                    "status": "ok", "columns": [{"bearing_deg": b, "cm": 52.0} for b in (-6.0, 6.0, 45.0)]})
            side = [k for k, v in self.mapper.grid.cells.items() if v > 0 and k[0] < -5]
            self.assertEqual(bool(side), drawn, echo)

    def test_depth_obstacles_are_drawn_free_columns_are_not(self):
        self.mapper.depth_check.trusted = lambda now: True     # confirmed by the echo: tested on its own
        self.yaw(0.0)
        self.mapper.on_message("sensor/vision/depth", {
            "status": "ok", "columns": [{"bearing_deg": 0.0, "cm": 52.0}, {"bearing_deg": 20.0, "cm": None}]})
        occupied = sorted(k for k, v in self.mapper.grid.cells.items() if v > 0)
        self.assertIn((0, 10), occupied)                               # 50-55 cm straight ahead
        self.assertEqual({y for _, y in occupied}, {10})               # nothing from the free column
        self.mapper.on_message("sensor/vision/depth", {"status": "no_floor", "columns": [{"bearing_deg": 0, "cm": 30}]})
        self.mono.t += 1
        self.mapper.on_message("sensor/vision/depth", {"status": "no_floor", "columns": [{"bearing_deg": 0, "cm": 30}]})
        self.assertEqual(sorted(k for k, v in self.mapper.grid.cells.items() if v > 0), occupied)

    def test_tipped_over_draws_nothing(self):
        self.yaw(0.0, tilt=60.0)
        self.mapper.on_message("sensor/ultrasonic/distance", {"cm": 40.0})
        self.assertEqual(self.mapper.grid.cells, {})

    def test_imu_restart_starts_a_new_map(self):
        self.mapper.on_message("sensor/imu/status", {"status": "online"})
        self.yaw(0.0)
        self.mapper.on_message("sensor/ultrasonic/distance", {"cm": 40.0})
        self.assertTrue(self.mapper.grid.cells)
        self.mapper.on_message("sensor/imu/status", {"status": "offline"})
        self.mapper.on_message("sensor/imu/status", {"status": "online"})
        self.assertEqual(self.mapper.grid.cells, {})
        self.assertIsNone(self.mapper.pose.last_yaw)

    def test_imu_lost_pauses(self):
        self.yaw(0.0)
        self.mapper.tick()
        self.mono.t += 6
        self.mapper.tick()
        self.assertEqual([m["status"] for m in self.maps()], ["mapping", "waiting_imu"])


class CorrectionTest(unittest.TestCase):

    def setUp(self):
        self.sent = []
        self.mono = Clock(100.0)
        self.mapper = WorldMapper(lambda *m: self.sent.append(m), {"step_cm": 4.5, "step_s": 0.5},
                                  mono=self.mono, wall=Clock(1_762_900_000.0))
        self.yaw(0.0)

    def yaw(self, yaw):
        self.mapper.on_message("sensor/imu/attitude", {"yaw": yaw, "tilt": 0.0})

    def walk(self, during, steps=10, name="forward", cmd_id="w"):
        """Walk for 1 s; during(t) is called every 0.1 s and may send readings."""
        m = self.mapper
        m.on_message("cmd/action", {"id": cmd_id, "name": name, "steps": steps, "speed": 100})
        m.on_message("state/motion", {"status": "running", "command_id": cmd_id})
        for k in range(11):
            during(k / 10.0)
            if k < 10:
                self.mono.t += 0.1
                self.yaw(0.0)
        m.on_message("state/motion", {"status": "idle", "command_id": cmd_id})

    def test_echo_toward_a_wall_measures_the_walk_and_learns_the_step(self):
        # counted 45 cm, but the wall came only 30 cm closer: the legs slipped
        self.walk(lambda t: self.mapper.on_message("sensor/ultrasonic/distance", {"cm": 120.0 - 30.0 * t}))
        p = self.mapper.pose
        self.assertAlmostEqual(p.y, 30.0, places=3)
        self.assertAlmostEqual(p.step_cm, 4.5 + 0.3 * (3.0 - 4.5), places=3)
        self.assertEqual(self.mapper.corrections["ultrasonic"], 1)

    def test_backward_away_from_a_wall(self):
        self.walk(lambda t: self.mapper.on_message("sensor/ultrasonic/distance", {"cm": 60.0 + 36.0 * t}),
                  name="backward")
        self.assertAlmostEqual(self.mapper.pose.y, -36.0, places=3)

    def test_floor_flow_when_there_is_no_wall(self):
        def during(t):
            self.mapper.on_message("sensor/ultrasonic/distance", {"cm": None})
            if t > 0:
                self.mapper.on_message("sensor/vision/flow", {"ahead_cm": 3.6, "right_cm": 0.1,
                                                              "quality": 0.5, "dt_s": 0.1})
        self.walk(during)
        self.assertAlmostEqual(self.mapper.pose.y, 36.0, places=3)
        self.assertEqual(self.mapper.corrections["flow"], 1)

    def test_weak_flow_and_wobbly_echoes_change_nothing(self):
        def during(t):
            self.mapper.on_message("sensor/ultrasonic/distance", {"cm": 100.0 + (8 if int(t * 10) % 2 else -8)})
            self.mapper.on_message("sensor/vision/flow", {"ahead_cm": 9.0, "quality": 0.05, "dt_s": 0.1})
        self.walk(during)
        self.assertAlmostEqual(self.mapper.pose.y, 45.0, places=3)
        self.assertEqual(self.mapper.pose.step_cm, 4.5)

    def test_held_back_the_echo_does_not_change_an_obstacle_goes_in_front(self):
        self.walk(lambda t: self.mapper.on_message("sensor/ultrasonic/distance",
                                                   {"cm": 90.0 + (0.3 if t > 0.5 else 0)}))
        m = self.mapper
        self.assertAlmostEqual(m.pose.y, 0.0, places=0)          # it did not move
        self.assertEqual(m.corrections["stuck"], 1)
        self.assertGreater(m.grid.cells[(0, 2)], 0)               # 10-15 cm ahead
        blocked = [a[1] for a in self.sent if a[0] == "map/blocked"]
        self.assertEqual(len(blocked), 1)
        self.assertEqual((blocked[0]["source"], blocked[0]["counted_cm"], blocked[0]["heading_deg"]),
                         ("ultrasonic", 45.0, 0.0))
        self.assertEqual(m.pose.step_cm, 4.5)                     # nothing learned from it

    def test_a_jolt_while_walking_forward_marks_an_obstacle_once(self):
        def during(t):
            self.mapper.on_message("sensor/ultrasonic/distance", {"cm": None})
            if 0.45 < t < 0.75:
                self.mapper.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0, "bump_ms2": 8.0})
        self.walk(during)
        m = self.mapper
        self.assertEqual(m.corrections["bump"], 1)
        blocked = [a[1] for a in self.sent if a[0] == "map/blocked"]
        self.assertEqual([(b["source"], b["jolt_ms2"]) for b in blocked], [("bump", 8.0)])
        y = blocked[0]["y_cm"]
        self.assertGreater(m.grid.cells[m.grid.key(0.0, y + 12.0)], 0)

    def test_small_jolts_and_backward_walks_mark_nothing(self):
        def during(t):
            self.mapper.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0,
                                                           "bump_ms2": 9.0 if t > 0.5 else 3.0})
        self.walk(during, name="backward")
        self.walk(lambda t: self.mapper.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0, "bump_ms2": 3.0}),
                  cmd_id="w2")
        self.assertNotIn("bump", self.mapper.corrections)

    def test_stuck_on_the_floor_flow_alone(self):
        def during(t):
            self.mapper.on_message("sensor/ultrasonic/distance", {"cm": None})
            if t > 0:
                self.mapper.on_message("sensor/vision/flow", {"ahead_cm": 0.1, "quality": 0.5, "dt_s": 0.1})
        self.walk(during)
        self.assertEqual(self.mapper.corrections["stuck"], 1)
        self.assertAlmostEqual(self.mapper.pose.y, 1.0, places=1)

    def test_stair_edge_from_the_depth_grid_is_an_obstacle(self):
        self.mapper.on_message("sensor/vision/depth", {
            "status": "ok", "cm": [[None, None]], "obstacle": [[False, False]], "height_cm": [[None, None]],
            "drop": [[42.0, None]], "drop_cm": 42.0,
            "columns": [{"bearing_deg": 0.0, "cm": None}, {"bearing_deg": -20.0, "cm": None}]})
        cells = self.mapper.grid.cells
        self.assertGreater(cells[(0, 8)], 0)                      # 40-45 cm ahead
        self.assertLess(cells[(0, 4)], 0)                         # floor before it

    def test_implausible_measurement_is_rejected(self):
        self.walk(lambda t: self.mapper.on_message("sensor/ultrasonic/distance", {"cm": 120.0 - 100.0 * t}))
        self.assertAlmostEqual(self.mapper.pose.y, 45.0, places=3)
        self.assertEqual(self.mapper.corrections["rejected"], 1)

    def test_drift_learned_while_standing_still(self):
        m = self.mapper
        m.on_message("state/motion", {"status": "idle", "command_id": None})
        self.mono.t += 2.0
        for _ in range(200):                  # standing: the IMU creeps 0.2 deg/s
            self.mono.t += 0.1
            self.yaw(m.pose.last_yaw + 0.02)
        self.assertEqual(m.pose.heading, 0.0)                     # held while still
        self.assertAlmostEqual(m.pose.bias, 0.2, places=2)
        m.on_message("cmd/action", {"id": "t", "name": "turn left", "steps": 1})
        m.on_message("state/motion", {"status": "running", "command_id": "t"})
        start = m.pose.last_yaw
        for _ in range(10):                   # a real 30 degree turn in 1 s, plus the same creep
            self.mono.t += 0.1
            self.yaw(m.pose.last_yaw + 3.02)
        self.assertAlmostEqual(m.pose.last_yaw - start, 30.2, places=3)
        self.assertAlmostEqual(m.pose.heading, 30.0, delta=0.1)   # the creep is taken out

    def test_scan_fitted_against_the_old_map(self):
        m = self.mapper
        for i in range(-12, 12):              # a wall known from before: cells 102.5 cm ahead
            m.grid.cells[(i, 20)] = 2.0
        # the crawler believes it is at (0, 0) but walked 10 cm further: the wall is 92.5 cm away
        m.on_message("map/local", {"status": "scanning", "samples": []})
        samples = [{"heading_deg": h, "cm": 92.5 / math.cos(math.radians(h))} for h in range(-30, 31, 5)]
        m.on_message("map/local", {"status": "done", "samples": samples, "floor": []})
        self.assertAlmostEqual(m.pose.y, 10.0)
        self.assertAlmostEqual(m.pose.x, 0.0)
        self.assertEqual(m.corrections["scan"], 1)

    def test_a_drop_to_the_side_is_as_far_as_its_column_looks(self):
        (bearing, cm), = WorldMapper._drop_columns({"columns": [{"bearing_deg": 45.0}], "drop": [[50.0]]})
        self.assertAlmostEqual(cm, 70.7, delta=0.1)

    def test_scan_fitted_with_depth_columns(self):
        m = self.mapper
        m.depth_check.trusted = lambda now: True     # confirmed by the echo: tested on its own
        for i in range(-12, 12):              # the same wall from before, 102.5 cm ahead
            m.grid.cells[(i, 20)] = 2.0
        m.on_message("map/local", {"status": "scanning", "samples": []})

        def grid(at_heading, bearings, far=None):
            cols = [{"bearing_deg": b, "cm": 92.5 / math.cos(math.radians(at_heading + b)) * math.cos(math.radians(b))} for b in bearings]
            cols += [{"bearing_deg": 0.0, "cm": far}] if far else []
            m.on_message("sensor/vision/depth", {"status": "ok", "columns": cols})

        grid(0.0, [-30, -20, -10, 0, 10, 20, 30], far=140.0)         # 140 cm: too rough, left out
        m.on_message("cmd/action", {"id": "t", "name": "turn left", "steps": 1})     # the scan turns
        m.on_message("state/motion", {"status": "running", "command_id": "t"})
        for _ in range(5):
            self.mono.t += 0.1
            self.yaw(m.pose.last_yaw + 3.0)
        m.on_message("state/motion", {"status": "idle", "command_id": None})
        self.assertAlmostEqual(m.pose.heading, 15.0, delta=0.1)
        grid(15.0, [-40, -30, -20, -10, 0])
        self.assertEqual(len(m._scan["depth"]), 12)
        # ultrasonic alone (two echoes) is too little to fit
        m.on_message("map/local", {"status": "done", "samples": [{"heading_deg": 0, "cm": 92.5}] * 2, "floor": []})
        self.assertAlmostEqual(m.pose.y, 10.0)
        self.assertAlmostEqual(m.pose.x, 0.0)
        self.assertEqual(m.corrections["scan"], 1)

    def test_first_scan_has_nothing_to_fit(self):
        m = self.mapper
        m.on_message("map/local", {"status": "scanning", "samples": []})
        m.on_message("map/local", {"status": "done", "samples": [{"heading_deg": 0, "cm": 50.0}] * 10})
        self.assertEqual((m.pose.x, m.pose.y, m.corrections["scan"]), (0.0, 0.0, 0))


if __name__ == "__main__":
    unittest.main()
