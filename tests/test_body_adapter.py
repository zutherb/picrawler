import unittest

from picrawler.executor import ExecutorState, Priority
from services.body.adapter import BodyAdapter

NOW = 1_762_900_000.0


class FakeExecutor:
    def __init__(self):
        self.submitted = []
        self.stops = []
        self.accept = True
        self.state = ExecutorState("idle")

    def submit(self, cmd):
        if self.accept:
            self.submitted.append(cmd)
        return self.accept

    def stop(self, priority=Priority.SAFETY, sit=False, speed=40):
        self.stops.append((priority, sit))

    up = True

    def is_up(self):
        return self.up


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


class SitWhenIdleTest(unittest.TestCase):

    def stand(self, seconds, sit_idle_s=90.0, up=True, busy_at=None):
        ex, mono = FakeExecutor(), Clock(0.0)
        ex.up = up
        body = BodyAdapter(ex, lambda *m: None, {"watchdog": {"sit_idle_s": sit_idle_s}}, wall=Clock(NOW), mono=mono)
        for t in range(seconds):
            mono.t = float(t)
            body._last_heartbeat = mono.t
            ex.state = ExecutorState("running" if t == busy_at else "idle")
            body.tick()
        return [c.name for c in ex.submitted]

    def test_sits_down_after_a_while_without_a_command(self):
        self.assertEqual(self.stand(80), [])
        self.assertEqual(self.stand(100), ["sit"])
        self.assertEqual(self.stand(100, busy_at=50), [])           # a command starts the wait again
        self.assertEqual(self.stand(300, up=False), [])             # sits already
        self.assertEqual(self.stand(300, sit_idle_s=0.0), [])


class BodyAdapterTest(unittest.TestCase):

    def setUp(self):
        self.ex = FakeExecutor()
        self.sent = []
        self.wall = Clock(NOW)
        self.mono = Clock(500.0)
        cfg = {"watchdog": {"heartbeat_timeout_s": 1.0, "sit_after_disconnect_s": 5.0}}
        self.body = BodyAdapter(self.ex, lambda *m: self.sent.append(m), cfg, wall=self.wall, mono=self.mono)
        self.body.on_connect()
        self.sent.clear()

    def action(self, **kw):
        payload = {"id": "a1", "name": "forward", "steps": 2, "speed": 70, "ts": NOW}
        payload.update(kw)
        return payload

    def rejected(self):
        return [m[1]["reason"] for m in self.sent if m[0] == "event/rejected"]

    def test_connect_announces_online_and_state(self):
        self.sent.clear()
        self.body.on_connect()
        self.assertEqual(self.sent[0][0], "status")
        self.assertEqual(self.sent[0][1]["status"], "online")
        self.assertEqual(self.sent[0][2:], (1, True))
        self.assertEqual(self.sent[1][0], "state/motion")

    def test_goal_action_needs_heartbeat(self):
        self.body.on_message("cmd/action", self.action())
        self.assertEqual(self.ex.submitted, [])
        self.assertIn("no heartbeat from a controller", self.rejected())

        self.body.on_message("cmd/heartbeat", {"ts": NOW})
        self.body.on_message("cmd/action", self.action(id="a2"))
        cmd = self.ex.submitted[0]
        self.assertEqual((cmd.kind, cmd.name, cmd.steps, cmd.speed, cmd.priority, cmd.id),
                         ("action", "forward", 2, 70, Priority.GOAL, "a2"))

    def test_reflex_does_not_need_heartbeat(self):
        self.body.on_message("cmd/action", self.action(priority="reflex"))
        self.assertEqual(self.ex.submitted[0].priority, Priority.REFLEX)

    def test_frame(self):
        self.body.on_message("cmd/frame", {"id": "f", "frame": [[50, 50, -50]] * 4, "priority": "reflex", "ts": NOW})
        self.assertEqual(self.ex.submitted[0].frame, [[50, 50, -50]] * 4)

    def test_retained_commands_are_ignored(self):
        self.body.on_message("cmd/stop", {"sit": True}, retain=True)
        self.body.on_message("cmd/action", self.action(priority="reflex"), retain=True)
        self.assertEqual((self.ex.stops, self.ex.submitted), ([], []))
        self.assertEqual(self.rejected(), ["retained command ignored"] * 2)

    def test_invalid_and_duplicate_are_reported(self):
        self.body.on_message("cmd/action", self.action(name="rm -rf", priority="reflex"))
        self.body.on_message("cmd/action", self.action(priority="reflex"))
        self.body.on_message("cmd/action", self.action(priority="reflex"))
        self.assertEqual(len(self.ex.submitted), 1)
        self.assertEqual(self.rejected(), ["action not allowed", "duplicate id"])

    def test_executor_refusal_is_reported(self):
        self.ex.accept = False
        self.body.on_message("cmd/action", self.action(priority="reflex"))
        self.assertIn("busy or locked out by a higher priority", self.rejected())

    def test_stop_always_goes_through(self):
        self.body.on_message("cmd/stop", None)
        self.body.on_message("cmd/stop", {"sit": True, "ts": 0})
        self.assertEqual(self.ex.stops, [(Priority.SAFETY, False), (Priority.SAFETY, True)])

    def test_watchdog_stops_goal_motion_without_heartbeat(self):
        self.body.on_message("cmd/heartbeat", {})
        self.ex.state = ExecutorState("running", priority=Priority.GOAL)
        self.mono.t += 0.9
        self.body.tick()
        self.assertEqual(self.ex.stops, [])
        self.mono.t += 0.2
        self.body.tick()
        self.assertEqual(self.ex.stops, [(Priority.SAFETY, False)])
        self.assertIn("event/watchdog", [m[0] for m in self.sent])

    def test_watchdog_leaves_reflex_alone(self):
        self.ex.state = ExecutorState("running", priority=Priority.REFLEX)
        self.mono.t += 5
        self.body.tick()
        self.assertEqual(self.ex.stops, [])

    def test_disconnect_stops_then_sits_once(self):
        self.body.on_disconnect()
        self.assertEqual(self.ex.stops, [(Priority.SAFETY, False)])
        self.mono.t += 4.9
        self.body.tick()
        self.assertEqual(len(self.ex.stops), 1)
        self.mono.t += 0.2
        self.body.tick()
        self.body.tick()
        self.assertEqual(self.ex.stops, [(Priority.SAFETY, False), (Priority.SAFETY, True)])
        self.body.on_connect()
        self.mono.t += 10
        self.body.tick()
        self.assertEqual(len(self.ex.stops), 2)

    def test_state_is_published(self):
        self.body.on_state(ExecutorState("idle", command_id="a", name="forward", priority=Priority.GOAL,
                                         legs=[[60, 0, -30]] * 4))
        topics = {m[0]: m for m in self.sent}
        self.assertEqual(topics["state/motion"][1]["priority"], "goal")
        self.assertEqual(topics["state/motion"][2:], (1, True))
        self.assertEqual(topics["state/legs"][1]["legs"], [[60, 0, -30]] * 4)

    def test_unrelated_topics_ignored(self):
        self.body.on_message("sensor/ultrasonic/distance", {"cm": 3})
        self.assertEqual((self.sent, self.ex.stops), ([], []))


class InterlockTest(unittest.TestCase):

    def setUp(self):
        self.ex = FakeExecutor()
        self.sent = []
        self.wall = Clock(NOW)
        self.mono = Clock(500.0)
        self.body = BodyAdapter(self.ex, lambda *m: self.sent.append(m), {}, wall=self.wall, mono=self.mono)
        self.body.on_message("cmd/heartbeat", {"ts": NOW})

    def distance(self, *values):
        for cm in values:
            self.body.on_message("sensor/ultrasonic/distance", {"cm": cm, "ts": NOW})

    def forward(self, cmd_id="a1", name="forward"):
        self.body.on_message("cmd/action", {"id": cmd_id, "name": name, "ts": NOW})

    def rejected(self):
        return [m[1]["reason"] for m in self.sent if m[0] == "event/rejected"]

    def test_subscribes_to_the_sensor(self):
        self.assertIn("sensor/ultrasonic/distance", self.body.topics)
        off = BodyAdapter(self.ex, lambda *m: None, {"interlock": {"enabled": False}})
        self.assertNotIn("sensor/ultrasonic/distance", off.topics)

    def test_climbing_goes_closer_but_still_stops(self):
        self.body.interlock.climb(True)
        self.distance(11, 11, 11)                    # the sill, as heard on the robot
        self.body.on_message("cmd/action", {"id": "c1", "name": "forward", "speed": 90, "ts": NOW})
        self.assertEqual(self.rejected(), [])
        self.assertEqual(self.ex.submitted[-1].speed, 60)
        self.distance(7, 7, 7)
        self.forward("c2")
        self.assertEqual(self.rejected(), ["obstacle 7 cm ahead"])
        self.body.interlock.climb(False)
        self.distance(11, 11, 11)
        self.forward("c3")
        self.assertEqual(self.rejected()[-1], "obstacle 11 cm ahead")

    def test_the_action_climb_goes_closer_in_every_gait(self):
        self.distance(11, 11, 11)
        self.body.on_message("cmd/action", {"id": "c1", "name": "climb", "speed": 90, "ts": NOW})
        self.assertEqual((self.rejected(), self.ex.submitted[-1].name, self.ex.submitted[-1].speed), ([], "climb", 60))
        self.ex.state = ExecutorState("running", command_id="c1", name="climb", priority=Priority.GOAL)
        self.distance(30, 30, 30)                    # over the sill, the wall behind it is no reason to stop
        self.assertIsNone(self.body.interlock.blocks("forward"))
        self.distance(7, 7, 7)
        self.assertEqual([m[0] for m in self.sent if m[0] == "event/stop"], ["event/stop"])

    def test_refuses_forward_but_not_turning_near_an_obstacle(self):
        self.distance(10, 11, 40)                     # median 11
        self.forward("a1")
        self.forward("a2", name="turn left")
        self.assertEqual(self.rejected(), ["obstacle 11 cm ahead"])
        self.assertEqual([c.name for c in self.ex.submitted], ["turn left"])

    def test_stops_a_running_forward_once(self):
        self.ex.state = ExecutorState("running", command_id="a1", name="forward", priority=Priority.GOAL)
        self.distance(30, 12, 12, 12)
        self.assertEqual(self.ex.stops, [(Priority.SAFETY, False)])
        stops = [m[1]["reason"] for m in self.sent if m[0] == "event/stop"]
        self.assertEqual(stops, ["obstacle 12 cm (body interlock)"])

    def test_a_detour_echo_does_not_clear_the_way(self):
        self.distance(14.8, 14.8, 14.8, 29.1, 29.1, 29.1)       # both as on the robot, standing still
        self.forward("a1")
        self.distance(12.8, 12.8, 12.8, 36.4, 36.4, 36.4)
        self.forward("a1b")
        self.assertEqual(self.rejected(), ["obstacle 15 cm ahead", "obstacle 13 cm ahead"])
        self.distance(80, 80, 80)                               # really taken away
        self.forward("a2")
        self.assertEqual([c.id for c in self.ex.submitted], ["a2"])

    def test_turning_away_clears_the_way(self):
        self.distance(14, 14, 14)
        self.ex.state = ExecutorState("running", command_id="t", name="turn left", priority=Priority.GOAL)
        self.distance(14, 30, 30, 30)
        self.ex.state = ExecutorState("idle")
        self.forward("a1")
        self.assertEqual(self.rejected(), [])
        self.distance(14, 14)                                   # still near after the turn: refused again
        self.forward("a2")
        self.assertEqual(self.rejected(), ["obstacle 14 cm ahead"])

    def test_leaves_other_actions_alone(self):
        self.ex.state = ExecutorState("running", command_id="a1", name="backward", priority=Priority.GOAL)
        self.distance(5, 5, 5)
        self.assertEqual(self.ex.stops, [])

    def test_stale_or_missing_readings_block_nothing(self):
        self.forward("a1")
        self.distance(5, 5, 5)
        self.mono.t += 1.5
        self.body.on_message("cmd/heartbeat", {"ts": NOW})
        self.forward("a2")
        self.body.on_message("sensor/ultrasonic/distance", {"cm": 5}, retain=True)
        self.forward("a3")
        self.assertEqual(self.rejected(), [])
        self.assertEqual(len(self.ex.submitted), 3)


if __name__ == "__main__":
    unittest.main()


class FakeSensors:
    def __init__(self):
        self.imu = []

    def feed_imu(self, msg):
        self.imu.append(msg)


class FakeDrive:
    command = walked = (0.0, 0.0)

    def set(self, vx, wz):
        self.command = (vx, wz)

    def finish(self):
        self.command = None

    def no_forward(self):
        self.command = (min(self.command[0], 0.0), self.command[1])


class FakeWalker:
    def handles(self, name):
        return self.gait == "policy"

    def __init__(self, loads=True):
        self.drive = FakeDrive()
        self.gait = "classic"
        self.loads = loads
        self.sensors = FakeSensors()

    def select(self, gait):
        if gait == "policy" and not self.loads:
            return "FileNotFoundError: no model"
        self.gait = gait
        return None

    def state(self):
        return {"gait": self.gait}


class GaitTest(unittest.TestCase):

    def make(self, walker, cfg=None):
        self.sent = []
        body = BodyAdapter(FakeExecutor(), lambda *m: self.sent.append(m), cfg or {}, wall=Clock(NOW),
                           mono=Clock(500.0), walker=walker)
        body.on_connect()
        return body

    def gait_states(self):
        return [m[1]["gait"] for m in self.sent if m[0] == "state/gait"]

    def test_subscribes_to_gait_and_imu_only_with_a_walker(self):
        self.assertNotIn("config/gait", BodyAdapter(FakeExecutor(), lambda *m: None).topics)
        topics = self.make(FakeWalker()).topics
        self.assertIn("config/gait", topics)
        self.assertIn("sensor/imu/attitude", topics)

    def test_retained_gait_switches_and_is_reported(self):
        walker = FakeWalker()
        body = self.make(walker)
        self.assertEqual(self.gait_states(), ["classic"])
        body.on_message("config/gait", {"gait": "policy"}, retain=True)
        self.assertEqual(walker.gait, "policy")
        self.assertEqual(self.gait_states()[-1], "policy")
        state = [m for m in self.sent if m[0] == "state/gait"][-1]
        self.assertEqual(state[2:], (1, True))

    def test_policy_that_cannot_load_stays_classic_with_an_event(self):
        walker = FakeWalker(loads=False)
        body = self.make(walker)
        body.on_message("config/gait", {"gait": "policy"})
        self.assertEqual(walker.gait, "classic")
        self.assertTrue(any(m[0] == "event/gait" for m in self.sent))

    def test_default_gait_from_config(self):
        walker = FakeWalker()
        self.make(walker, {"gait": {"default": "policy"}})
        self.assertEqual(walker.gait, "policy")

    def test_imu_goes_to_the_walker_sensors(self):
        walker = FakeWalker()
        body = self.make(walker)
        body.on_message("sensor/imu/attitude", {"roll": 1.0, "pitch": 0.0})
        body.on_message("sensor/imu/attitude", {"roll": 2.0, "pitch": 0.0}, retain=True)   # old: ignored
        self.assertEqual(walker.sensors.imu, [{"roll": 1.0, "pitch": 0.0}])


class CrookedTest(unittest.TestCase):
    """A leg gave way (2027-01-02: 15 degrees crooked with a weak thigh servo)."""

    def setUp(self):
        self.ex, self.mono, self.sent = FakeExecutor(), Clock(0.0), []
        self.body = BodyAdapter(self.ex, lambda *m: self.sent.append(m), {"crooked": {"max_deg": 12}},
                                wall=Clock(NOW), mono=self.mono)

    def lean(self, roll, pitch, seconds):
        for _ in range(int(seconds * 20)):
            self.mono.t += 0.05
            self.body.on_message("cmd/heartbeat", {})
            self.body.on_message("sensor/imu/attitude", {"roll": roll, "pitch": pitch})
            self.body.tick()

    def ask(self, name):
        del self.sent[:], self.ex.submitted[:]
        self.body.on_message("cmd/action", {"id": "%s%s" % (name, self.mono.t), "name": name, "steps": 1, "speed": 50,
                                            "ts": NOW, "priority": "goal"})
        return [m[1]["reason"] for m in self.sent if m[0] == "event/rejected"]

    def test_no_walking_but_sitting_down(self):
        self.assertIn("sensor/imu/attitude", self.body.topics)
        self.lean(13.0, 8.4, 2.0)
        self.assertEqual(self.ask("forward"), ["standing crooked (15 degrees), front right is low"])
        self.assertEqual((self.ask("sit"), len(self.ex.submitted)), ([], 1))
        self.lean(1.0, -4.0, 0.1)
        self.assertEqual(self.ask("forward"), [])

    def test_a_short_jolt_and_old_readings_do_not_count(self):
        self.lean(13.0, 8.4, 1.0)
        self.assertEqual(self.ask("forward"), [])
        self.lean(13.0, 8.4, 2.0)
        self.mono.t += 2.0                          # the IMU is gone
        self.body.on_message("cmd/heartbeat", {})
        self.assertEqual(self.ask("forward"), [])

    def test_stops_a_walk_once_a_leg_gives_way(self):
        self.ex.state = ExecutorState("running", command_id="w", name="forward", priority=Priority.GOAL)
        self.lean(2.0, -9.0, 3.0)                   # as far as walking itself rocks it
        self.assertEqual(self.ex.stops, [])
        self.lean(12.0, -10.0, 2.0)
        self.assertTrue(self.ex.stops)
        self.assertIn("rear right is low", [m[1]["message"] for m in self.sent if m[0] == "event/crooked"][0])

    def test_corners(self):
        from services.body.crooked import corner
        self.assertEqual([corner(*a) for a in ((10, 9), (-10, 9), (10, -9), (-10, -9), (13, 1), (0, -14))],
                         ["front right", "front left", "rear right", "rear left", "right", "rear"])


class DriveTest(unittest.TestCase):
    """cmd/drive: speed and turn rate of a policy above the gait."""

    def setUp(self):
        self.sent, self.ex, self.walker = [], FakeExecutor(), FakeWalker()
        self.mono = Clock(500.0)
        self.walker.gait = "policy"
        self.body = BodyAdapter(self.ex, lambda *m: self.sent.append(m), {"gait": {"default": "policy"}},
                                wall=Clock(NOW), mono=self.mono, walker=self.walker)
        self.body.on_connect()
        self.body.on_message("cmd/heartbeat", {})

    def drive(self, cmd_id="d1", vx=1.0, wz=0.0, **kw):
        self.body.on_message("cmd/drive", {"id": cmd_id, "vx": vx, "wz": wz, "ts": NOW, **kw})

    def state(self, status, cmd_id="d1", name="drive"):
        self.ex.state = ExecutorState(status, command_id=cmd_id, name=name, priority=Priority.GOAL)
        self.body.on_state(self.ex.state)

    def rejected(self):
        return [m[1]["reason"] for m in self.sent if m[0] == "event/rejected"]

    def distance(self, *cms):
        for cm in cms:
            self.body.on_message("sensor/ultrasonic/distance", {"cm": cm})

    def test_a_new_drive_does_not_report_the_last_ones_speed(self):
        self.walker.drive.walked = (-0.5, -1.0)     # the robot sat down since (2027-01-02: "stuck" while standing up)
        self.drive("d2")
        self.state("running", "d2")
        self.drive("d2")
        self.assertEqual([(m[1]["vx"], m[1]["wz"]) for m in self.sent if m[0] == "state/drive"], [(0.0, 0.0)])

    def test_starts_once_and_then_only_changes_the_speed(self):
        self.drive()
        self.state("running")
        self.walker.drive.walked = (0.7, 0.0)
        self.drive(vx=0.4, wz=-3.0)
        self.assertEqual([(m[1]["id"], m[1]["vx"]) for m in self.sent if m[0] == "state/drive"], [("d1", 0.7)])
        self.assertEqual([(c.name, c.id) for c in self.ex.submitted], [("drive", "d1")])
        self.assertEqual(self.walker.drive.command, (0.4, -1.0))

    def test_updates_after_a_stop_never_start_it_again(self):
        self.drive()
        self.state("running")
        self.body.on_message("cmd/stop", {})
        self.drive()
        self.state("idle")
        self.drive()
        self.drive()
        self.assertEqual(len(self.ex.submitted), 1)
        self.assertEqual(self.rejected(), ["this drive has ended"])      # reported once
        self.drive("d2")
        self.assertEqual(len(self.ex.submitted), 2)

    def test_ends_when_the_heartbeat_is_lost(self):
        self.drive()
        self.state("running")
        self.mono.t += 2
        self.body.tick()
        self.body.on_message("cmd/heartbeat", {})
        self.drive()
        self.assertEqual((len(self.ex.stops), len(self.ex.submitted)), (1, 1))

    def test_obstacle_takes_the_forward_speed_but_lets_it_turn(self):
        self.drive()
        self.state("running")
        self.distance(14, 14, 14)
        self.assertEqual((self.walker.drive.command, self.ex.stops), ((0.0, 0.0), []))
        self.drive(vx=1.0, wz=0.8)
        self.assertEqual(self.walker.drive.command, (0.0, 0.8))
        self.distance(80, 80, 80)
        self.drive(vx=1.0, wz=0.8)
        self.assertEqual(self.walker.drive.command, (1.0, 0.8))

    def test_the_sender_ends_it(self):
        self.drive(vx=0.5, end=True)                     # one that never started
        self.assertEqual(self.ex.submitted, [])
        self.drive()
        self.state("running")
        self.drive(vx=0.0, end=True)
        self.assertIsNone(self.walker.drive.command)
        self.assertEqual((self.ex.stops, self.rejected()), ([], []))
        self.drive()                                     # an update that was still on its way
        self.assertEqual((len(self.ex.submitted), self.rejected()), (1, ["this drive has ended"]))

    def test_does_not_start_straight_into_an_obstacle(self):
        self.distance(12, 12, 12)
        self.drive()
        self.assertEqual((self.ex.submitted, self.rejected()), ([], ["obstacle 12 cm ahead"]))
        self.drive("d2", vx=1.0, wz=0.8)                 # it may turn away
        self.assertEqual(len(self.ex.submitted), 1)

    def test_refused(self):
        self.drive(vx="fast")
        self.drive(ts=NOW - 10)
        self.ex.state = ExecutorState("running", command_id="a", name="forward", priority=Priority.GOAL)
        self.drive()
        self.ex.state = ExecutorState("idle")
        self.walker.gait = "classic"
        self.drive()
        self.assertEqual(self.ex.submitted, [])
        self.assertEqual(self.rejected(), ["vx must be a number", "stale or future ts (clocks in sync?)", "busy",
                                           "driving needs the auto, policy or trot gait"])
        self.walker.gait = "policy"
        self.drive()                                                    # none of them used up the id
        self.assertEqual(len(self.ex.submitted), 1)
