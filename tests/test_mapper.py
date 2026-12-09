"""Live map: dead reckoning from IMU yaw and walking commands, fading grid."""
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
        self.assertIsNone(self.mapper.pose.yaw0)

    def test_imu_lost_pauses(self):
        self.yaw(0.0)
        self.mapper.tick()
        self.mono.t += 6
        self.mapper.tick()
        self.assertEqual([m["status"] for m in self.maps()], ["mapping", "waiting_imu"])


if __name__ == "__main__":
    unittest.main()
