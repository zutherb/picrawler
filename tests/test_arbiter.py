import unittest

from services.arbiter import scan as localmap
from services.arbiter.arbiter import Arbiter, parse_condition

NOW = 1_762_900_000.0

OBSTACLE_RULE = {
    "name": "obstacle_stop",
    "when": "sensor/ultrasonic/distance",
    "condition": "cm < 15",
    "then": {"kind": "stop", "reason": "obstacle"},
    "priority": "safety",
    "cooldown_s": 1.0,
}

TIPOVER_RULE = {   # as in deploy/ansible/roles/picrawler/templates/arbiter.toml.j2
    "name": "tipover_stop",
    "when": "sensor/imu/attitude",
    "condition": "tilt > 60",
    "then": {"kind": "stop", "reason": "tipped_over"},
    "priority": "safety",
    "cooldown_s": 0.5,
    "median_of": 5,
}

CLIFF_RULE = {     # as in arbiter.toml.j2 (with the depth grid)
    "name": "cliff_stop",
    "when": "sensor/vision/depth",
    "condition": "drop_cm < 30",
    "then": {"kind": "stop", "reason": "cliff"},
    "priority": "safety",
    "cooldown_s": 1.0,
    "median_of": 2,
    "null_clears": True,
    "when_motion": ["forward"],
}

NOSE_DOWN_RULE = {  # as in arbiter.toml.j2 (with the IMU)
    "name": "nose_down_stop",
    "when": "sensor/imu/attitude",
    "condition": "pitch > 15",
    "then": {"kind": "stop", "reason": "nose_down"},
    "priority": "safety",
    "cooldown_s": 1.0,
    "median_of": 3,
    "when_motion": ["forward"],
}

BUMP_RULE = {  # as in arbiter.toml.j2 (with the IMU)
    "name": "bump_stop",
    "when": "sensor/imu/attitude",
    "condition": "bump_ms2 > 5",
    "then": {"kind": "stop", "reason": "bump"},
    "priority": "safety",
    "cooldown_s": 1.0,
    "when_motion": ["forward"],
}


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


class ArbiterTestBase(unittest.TestCase):

    def make(self, cfg):
        self.sent = []
        self.mono = Clock(100.0)
        self.arbiter = Arbiter(lambda *m: self.sent.append(m), cfg, wall=Clock(NOW), mono=self.mono)

    def distance(self, cm):
        self.arbiter.on_message("sensor/ultrasonic/distance", {"cm": cm, "ts": NOW})

    def topics(self, name):
        return [m for m in self.sent if m[0] == name]


class RuleTest(ArbiterTestBase):

    def setUp(self):
        self.make({"rule": [OBSTACLE_RULE]})

    def test_climb_gait_leaves_the_near_stop_to_the_body(self):
        from services.arbiter.__main__ import SUBSCRIPTIONS
        self.assertIn("state/gait", SUBSCRIPTIONS)
        self.make({"rule": [dict(OBSTACLE_RULE, except_gaits=["climb"])]})
        self.arbiter.on_message("state/motion", {"status": "running", "name": "forward"})
        for gait, stops in (("climb", 0), ("classic", 1)):
            self.arbiter.on_message("state/gait", {"gait": gait}, retain=True)
            for _ in range(3):
                self.arbiter.on_message("sensor/ultrasonic/distance", {"cm": 11, "ts": NOW})
            self.assertEqual(len(self.topics("cmd/stop")), stops, gait)

    def test_parse_condition(self):
        field, compare, value = parse_condition("cm <= 12.5")
        self.assertEqual((field, value), ("cm", 12.5))
        self.assertTrue(compare(12.5, value))
        for bad in ("cm < 15; import os", "__import__('os')", "cm < x", "", None):
            with self.assertRaises(ValueError):
                parse_condition(bad)

    def test_stop_after_median_of_three(self):
        self.distance(10)
        self.distance(10)
        self.assertEqual(self.topics("cmd/stop"), [])
        self.distance(10)
        stop = self.topics("cmd/stop")
        self.assertEqual(len(stop), 1)
        self.assertEqual(stop[0][1]["reason"], "obstacle")
        self.assertEqual(stop[0][1]["sit"], False)
        self.assertEqual(stop[0][2:], (1, False))

    def test_single_outlier_does_not_stop(self):
        for cm in (50, 5, 50, 50, 4, 50):
            self.distance(cm)
        self.assertEqual(self.topics("cmd/stop"), [])

    def test_cooldown(self):
        for _ in range(5):
            self.distance(5)
        self.assertEqual(len(self.topics("cmd/stop")), 1)
        self.mono.t += 1.1
        self.distance(5)
        self.assertEqual(len(self.topics("cmd/stop")), 2)

    def test_offline_sensor_resets_window(self):
        self.distance(5)
        self.distance(5)
        self.arbiter.on_message("sensor/ultrasonic/status", {"status": "offline"})
        self.distance(5)
        self.assertEqual(self.topics("cmd/stop"), [])

    def test_retained_reading_is_ignored(self):
        for _ in range(3):
            self.arbiter.on_message("sensor/ultrasonic/distance", {"cm": 5}, retain=True)
        self.assertEqual(self.topics("cmd/stop"), [])

    def test_garbage_reading_is_ignored(self):
        for payload in (None, {"cm": "near"}, {"cm": True}, {}):
            self.arbiter.on_message("sensor/ultrasonic/distance", payload)
        self.assertEqual(self.topics("cmd/stop"), [])

    def test_heartbeat_at_4_hz(self):
        for _ in range(20):          # 1 s in 50 ms ticks
            self.arbiter.tick()
            self.mono.t += 0.05
        self.assertEqual(len(self.topics("cmd/heartbeat")), 4)

    def test_invalid_rules_are_refused(self):
        for bad in ({"then": {"kind": "action", "name": "forward"}},
                    {"priority": "panic"},
                    {"when": "state/motion"},
                    {"then": {"kind": "explode"}}):
            with self.assertRaises(ValueError):
                Arbiter(lambda *m: None, {"rule": [dict(OBSTACLE_RULE, **bad)]})

    def test_action_rule(self):
        self.make({"rule": [{
            "name": "back_off", "when": "sensor/ultrasonic/distance", "condition": "cm < 8",
            "then": {"kind": "action", "name": "backward", "steps": 1, "speed": 80},
            "priority": "reflex", "median_of": 1,
        }]})
        self.distance(5)
        action = self.topics("cmd/action")[0][1]
        self.assertEqual((action["name"], action["priority"], action["speed"]), ("backward", "reflex", 80))


class WanderTest(ArbiterTestBase):

    def setUp(self):
        self.make({"rule": [OBSTACLE_RULE], "wander": {"enabled": True, "clear_cm": 25}})
        self.arbiter.on_message("status", {"status": "online"})
        self.arbiter.on_message("state/motion", {"status": "idle", "queue_len": 0})

    def actions(self):
        return [m[1] for m in self.topics("cmd/action")]

    def test_walks_forward_when_clear_and_waits_for_completion(self):
        self.distance(80)
        self.arbiter.tick()
        self.arbiter.tick()
        self.assertEqual([a["name"] for a in self.actions()], ["forward"])
        cmd_id = self.actions()[0]["id"]
        self.arbiter.on_message("state/motion", {"status": "running", "command_id": cmd_id})
        self.arbiter.tick()
        self.arbiter.on_message("state/motion", {"status": "idle", "command_id": cmd_id, "queue_len": 0})
        self.distance(80)
        self.arbiter.tick()
        self.assertEqual([a["name"] for a in self.actions()], ["forward", "forward"])

    def test_turns_when_something_is_close(self):
        self.distance(20)
        self.arbiter.tick()
        self.assertEqual(self.actions()[0]["name"], "turn left")

    def test_backs_off_after_rejection(self):
        self.distance(20)
        self.arbiter.tick()
        self.arbiter.on_message("event/rejected", {"id": self.actions()[0]["id"], "reason": "locked out"})
        self.arbiter.tick()
        self.assertEqual(len(self.actions()), 1)
        self.mono.t += 0.6
        self.distance(20)
        self.arbiter.tick()
        self.assertEqual(len(self.actions()), 2)

    def test_does_nothing_without_fresh_sensor_or_body(self):
        self.arbiter.tick()
        self.assertEqual(self.actions(), [])          # no reading yet
        self.distance(80)
        self.mono.t += 1.5
        self.arbiter.tick()
        self.assertEqual(self.actions(), [])          # reading too old
        self.arbiter.on_message("status", {"status": "offline"})
        self.distance(80)
        self.arbiter.tick()
        self.assertEqual(self.actions(), [])          # body offline

    def test_pauses_while_an_mcp_client_moves(self):
        self.arbiter.on_message("mcp/status", {"status": "online", "busy": True}, retain=True)
        self.distance(80)
        self.arbiter.tick()
        self.assertEqual(self.actions(), [])
        self.arbiter.on_message("mcp/status", {"status": "offline"}, retain=True)    # last will
        self.distance(80)
        self.arbiter.tick()
        self.assertEqual([a["name"] for a in self.actions()], ["forward"])

    def test_off_by_default(self):
        self.make({"rule": [OBSTACLE_RULE]})
        self.arbiter.on_message("status", {"status": "online"})
        self.distance(80)
        self.arbiter.tick()
        self.assertEqual(self.actions(), [])


class AgentGoalTest(ArbiterTestBase):

    def setUp(self):
        self.make({"rule": [OBSTACLE_RULE], "wander": {"enabled": True}})
        self.arbiter.on_message("status", {"status": "online"})
        self.arbiter.on_message("state/motion", {"status": "idle", "queue_len": 0})

    def goal(self, cmd_id="g1", name="forward", steps=3, speed=60):
        self.arbiter.on_message("agent/goal", {"id": cmd_id, "name": name, "steps": steps, "speed": speed, "ts": NOW})

    def rejected(self):
        return [(m[1]["id"], m[1]["reason"]) for m in self.topics("arbiter/rejected")]

    def test_goal_becomes_command_with_the_agents_id(self):
        self.goal()
        self.arbiter.tick()
        action = self.topics("cmd/action")[0][1]
        self.assertEqual((action["id"], action["name"], action["steps"], action["speed"], action["priority"]),
                         ("g1", "forward", 3, 60, "goal"))

    def test_waits_for_idle_body_and_gives_up(self):
        self.arbiter.on_message("state/motion", {"status": "running", "command_id": "other", "queue_len": 0})
        self.goal()
        self.arbiter.tick()
        self.assertEqual(self.topics("cmd/action"), [])
        self.mono.t += 6
        self.arbiter.tick()
        self.assertEqual(self.rejected(), [("g1", "body busy or offline")])

    def test_manual_control_wins(self):
        self.arbiter.on_message("remote/state", {"x": 0, "y": -1})
        self.goal()
        self.arbiter.tick()
        self.assertEqual(self.rejected(), [("g1", "manual control active")])
        self.assertEqual([m[1]["name"] for m in self.topics("cmd/action")], ["forward"])
        self.assertNotEqual(self.topics("cmd/action")[0][1]["id"], "g1")

    def test_invalid_and_replaced_goals(self):
        self.arbiter.on_message("agent/goal", {"id": "bad", "name": "forward", "steps": 99, "ts": NOW})
        self.arbiter.on_message("state/motion", {"status": "running", "command_id": "x", "queue_len": 0})
        self.goal("g1")
        self.goal("g2")
        self.assertEqual(self.rejected(), [("bad", "invalid goal"), ("g1", "replaced by a newer goal")])

    def test_wander_pauses_while_a_goal_waits_or_runs(self):
        self.distance(80)
        self.goal()
        self.arbiter.tick()
        names = [m[1]["id"] for m in self.topics("cmd/action")]
        self.assertEqual(names, ["g1"])
        self.arbiter.on_message("state/motion", {"status": "running", "command_id": "g1", "queue_len": 0})
        self.arbiter.on_message("state/motion", {"status": "idle", "command_id": "g1", "queue_len": 0})
        self.distance(80)
        self.arbiter.tick()
        self.assertEqual(len(self.topics("cmd/action")), 2)   # wander resumes


class ManualDriveTest(ArbiterTestBase):
    """With the policy gait and the trot the stick is one drive, not a row of single steps."""

    def setUp(self):
        self.make({"manual": {"speed": 75}, "rule": [CLIFF_RULE | {"when_motion": ["drive forward"]}]})
        self.arbiter.on_message("status", {"status": "online"})
        self.arbiter.on_message("state/gait", {"gait": "policy"})

    def stick(self, x=0, y=0, seconds=0.1, **more):
        self.mono.t += seconds
        self.arbiter.on_message("remote/state", {"x": x, "y": y, **more})
        self.arbiter.tick()

    def drives(self):
        return [m[1] for m in self.topics("cmd/drive")]

    def motion(self, status):
        self.arbiter.on_message("state/motion", {"status": status, "name": "drive", "command_id": self.drives()[-1]["id"]})

    def test_one_drive_until_the_stick_is_let_go(self):
        self.stick(y=-1)
        self.motion("running")
        for _ in range(5):
            self.stick(y=-1)
        self.stick(x=1)                                        # another direction without stopping
        self.stick()
        sent = self.drives()
        self.assertEqual({(d["vx"], d["wz"]) for d in sent[:-2]}, {(1.0, 0.0)})
        self.assertGreaterEqual(len(sent), 5)
        self.assertEqual(len({d["id"] for d in sent}), 1)
        self.assertEqual((sent[-2]["wz"], sent[-1].get("end")), (-1.0, True))
        self.assertEqual(self.topics("cmd/action"), [])
        self.stick()
        self.assertEqual(len(self.drives()), len(sent))         # ended once

    def test_the_push_counts_and_a_diagonal_is_a_curve(self):
        turns = []
        for x in (0.2, 0.5, 0.75, 1.0):
            self.stick(x=x, seconds=0.15)                      # as often as the web page sends
            turns.append(-self.drives()[-1]["wz"])
        self.assertEqual(turns, sorted(turns))
        self.assertLess(turns[0], 0.15)                        # a small correction is possible
        self.assertLess(turns[1], 0.3)                         # half a push is far from half the rate
        self.assertEqual(turns[-1], 1.0)
        self.stick(x=0.4, y=-0.9, seconds=0.15)
        curve = self.drives()[-1]
        self.assertTrue(0.8 < curve["vx"] < 1.0 and -0.3 < curve["wz"] < 0)
        self.stick(x=0.1, y=-0.9, seconds=0.15)                              # not quite straight up: still straight, the heading is held
        self.assertEqual(self.drives()[-1]["wz"], 0.0)
        self.assertEqual(len({d["id"] for d in self.drives()}), 1)

    def test_auto_climbs_over_an_edge_only_when_pushed_on(self):
        def step(cm, seconds=0.3, x=0.0, y=-1.0):
            self.arbiter.on_message("sensor/ultrasonic/distance", {"cm": cm})
            self.stick(x=x, y=y, seconds=seconds)

        def climbed():
            return [m[1]["name"] for m in self.topics("cmd/action")]

        self.arbiter.on_message("state/gait", {"gait": "auto"})
        step(80)
        self.motion("running")
        for _ in range(4):
            step(12)
        self.assertEqual(climbed(), [])                        # not at once
        for _ in range(5):
            step(12)
        self.assertTrue(self.drives()[-1]["end"])
        self.motion("idle")
        self.arbiter.tick()
        self.assertEqual(climbed(), ["climb"])
        for n in range(30):                                    # over it: the sill is below the sensor's cone
            action = self.topics("cmd/action")[-1][1]
            if self.drives()[-1].get("end"):
                self.arbiter.on_message("state/motion", {"status": "idle", "name": "climb", "command_id": action["id"]})
            step(150)
        self.assertEqual(climbed(), ["climb"] * 15)
        self.assertGreater(self.drives()[-1]["vx"], 0.9)       # and the learned gait goes on

    def test_climbs_from_where_the_slowed_drive_only_drags(self):
        from learned_locomotion.common import effective_vx
        for cm, climbs in ((16.0, True), (18.5, True), (22.0, True), (30.0, False)):      # 18.5: where the robot stuck
            self.assertEqual(effective_vx(1.0, cm / 100) < 0.3, climbs, cm)
            self.setUp()
            self.arbiter.on_message("state/gait", {"gait": "auto"})
            for _ in range(8):
                self.arbiter.on_message("sensor/ultrasonic/distance", {"cm": cm})
                self.stick(y=-1, seconds=0.2)
            self.assertEqual(self.arbiter.manual.climbs(), climbs, cm)

    def test_only_auto_climbs_and_a_turn_ends_it(self):
        for gait, climbs in (("policy", False), ("auto", True)):
            self.arbiter.on_message("state/gait", {"gait": gait})
            for _ in range(8):
                self.arbiter.on_message("sensor/ultrasonic/distance", {"cm": 12})
                self.stick(y=-1, seconds=0.2)
            self.assertEqual(self.arbiter.manual.climbs(), climbs, gait)
        self.stick(x=1)
        self.assertEqual(self.arbiter.manual.climb_left, 0)

    def test_a_light_push_moves_and_noise_does_not(self):
        self.stick(y=-0.1)
        self.assertEqual(self.drives(), [])
        self.stick(y=-0.25)
        self.assertTrue(0.3 <= self.drives()[-1]["vx"] < 0.45)

    def test_speed_and_dead_man(self):
        self.stick(y=1, speed=50)
        self.motion("running")
        self.assertEqual((self.drives()[-1]["vx"], self.drives()[-1]["wz"]), (-0.375, 0.0))
        self.mono.t += 1.1                                     # the browser tab is gone
        self.arbiter.tick()
        self.assertTrue(self.drives()[-1]["end"])

    def test_a_button_waits_until_it_stands(self):
        self.stick(y=-1)
        self.motion("running")
        self.stick(y=-1, action="sit")
        self.assertTrue(self.drives()[-1]["end"])
        self.assertEqual(self.topics("cmd/action"), [])
        self.motion("idle")
        self.arbiter.tick()
        self.assertEqual([m[1]["name"] for m in self.topics("cmd/action")], ["sit"])

    def test_refused_waits_and_takes_a_new_id(self):
        self.stick(y=-1)
        first = self.drives()[-1]["id"]
        self.arbiter.on_message("event/rejected", {"topic": "cmd/drive", "id": first, "reason": "obstacle 12 cm ahead"})
        self.stick(y=-1)
        self.assertEqual(len(self.drives()), 1)
        self.stick(y=-1, seconds=0.6)
        self.assertNotEqual(self.drives()[-1]["id"], first)

    def test_cliff_stops_it_only_forward(self):
        self.stick(x=1)
        self.motion("running")
        for _ in range(2):
            self.arbiter.on_message("sensor/vision/depth", {"drop_cm": 20})
        self.assertEqual(self.topics("cmd/stop"), [])
        self.stick(y=-1)
        for _ in range(2):
            self.arbiter.on_message("sensor/vision/depth", {"drop_cm": 20})
        self.assertEqual([m[1]["reason"] for m in self.topics("cmd/stop")], ["cliff"])

    def test_classic_goes_step_by_step(self):
        self.arbiter.on_message("state/gait", {"gait": "classic"})
        self.stick(y=-1)
        self.assertEqual(([m[1]["name"] for m in self.topics("cmd/action")], self.drives()), (["forward"], []))


class AgentDriveTest(ArbiterTestBase):

    def setUp(self):
        self.make({"rule": [OBSTACLE_RULE | {"when_motion": ["forward"]},
                            CLIFF_RULE | {"when_motion": ["forward", "drive forward"]}], "wander": {"enabled": True}})
        self.arbiter.on_message("status", {"status": "online"})

    def drive(self, cmd_id="d1", vx=0.8, wz=0.1):
        self.arbiter.on_message("agent/drive", {"id": cmd_id, "vx": vx, "wz": wz, "ts": NOW - 1})

    def cliff(self):
        for _ in range(2):
            self.arbiter.on_message("sensor/vision/depth", {"drop_cm": 20})

    def test_passed_on_with_its_own_time_and_wander_waits(self):
        self.drive()
        self.assertEqual(self.topics("cmd/drive"), [("cmd/drive", {"id": "d1", "vx": 0.8, "wz": 0.1, "ts": NOW - 1}, 0, False)])
        self.distance(80)
        self.arbiter.tick()
        self.assertEqual(self.topics("cmd/action"), [])

    def test_manual_control_ends_the_drive_for_good(self):
        self.arbiter.on_message("remote/state", {"x": 0, "y": -1})
        self.drive()
        self.mono.t += 10
        self.drive()
        self.assertEqual(self.topics("cmd/drive"), [])
        self.assertEqual([m[1]["reason"] for m in self.topics("arbiter/rejected")], ["manual control active"])
        self.drive("d2")
        self.assertEqual(len(self.topics("cmd/drive")), 1)

    def test_cliff_stops_a_drive_forward_but_not_turning_away(self):
        self.arbiter.on_message("state/motion", {"status": "running", "name": "drive", "command_id": "d1"})
        self.drive(vx=0.0, wz=1.0)
        self.cliff()
        self.assertEqual(self.topics("cmd/stop"), [])
        self.drive(vx=0.5)
        self.cliff()
        self.assertEqual([m[1]["reason"] for m in self.topics("cmd/stop")], ["cliff"])

    def test_obstacle_is_left_to_the_body(self):
        self.arbiter.on_message("state/motion", {"status": "running", "name": "drive", "command_id": "d1"})
        self.drive()
        for _ in range(4):
            self.distance(10)
        self.assertEqual(self.topics("cmd/stop"), [])


class ScanTest(ArbiterTestBase):

    def setUp(self):
        self.make({"rule": [OBSTACLE_RULE], "wander": {"enabled": True},
                   "scan": {"turns": 4, "turn_deg": 90, "settle_s": 0.4, "readings": 3}})
        self.arbiter.on_message("status", {"status": "online"})
        self.arbiter.on_message("state/motion", {"status": "idle", "queue_len": 0})
        self.distance(100)

    def maps(self):
        return [m[1] for m in self.topics("map/local")]

    def turns(self):
        return [m[1] for m in self.topics("cmd/action")]

    def measure(self, cm):
        self.mono.t += 0.5                            # settled
        for _ in range(3):
            self.distance(cm)
        self.arbiter.tick()

    def finish_turn(self):
        self.arbiter.tick()                           # sends the turn
        turn = self.turns()[-1]
        self.arbiter.on_message("state/motion", {"status": "running", "command_id": turn["id"], "queue_len": 0})
        self.arbiter.on_message("state/motion", {"status": "idle", "command_id": turn["id"], "queue_len": 0})
        self.arbiter.tick()                           # back to measuring

    def test_full_sweep(self):
        self.arbiter.on_message("map/scan", {"id": "s1", "user": "admin", "ts": NOW})
        self.assertEqual(self.maps()[-1]["status"], "scanning")
        for i, cm in enumerate((80, 30, 120, 50)):
            self.measure(cm)
            if i < 3:
                self.finish_turn()
        result = self.maps()[-1]
        self.assertEqual(result["status"], "done")
        self.assertEqual([(s["heading_deg"], s["cm"]) for s in result["samples"]],
                         [(0, 80), (90, 30), (180, 120), (270, 50)])
        self.assertEqual(result["nearest"], (90, 30))
        self.assertEqual(result["clearest_deg"], 180)
        self.assertEqual([t["name"] for t in self.turns()][:3], ["turn left"] * 3)   # then wander resumes
        self.assertEqual(len(result["grid"]), 60)
        self.assertEqual(self.topics("map/local")[-1][2:], (1, True))   # retained

    def measure_with_yaw(self, cm, yaw):
        self.mono.t += 0.5                            # settled
        if yaw is not None:
            self.arbiter.on_message("sensor/imu/attitude", {"roll": 0, "pitch": 0, "yaw": yaw, "tilt": 0})
        for _ in range(3):
            self.distance(cm)
        self.arbiter.tick()

    def test_imu_measures_short_turns_and_completes_the_circle(self):
        self.arbiter.on_message("map/scan", {"id": "s1", "user": "admin", "ts": NOW})
        # each step turns only 80 instead of 90 degrees; yaw wraps from +150 to -130
        yaws = [150, -130, -50, 30, 110]
        for i, yaw in enumerate(yaws):
            self.measure_with_yaw(100, yaw)
            if i < len(yaws) - 1:
                self.assertEqual(self.maps()[-1]["status"], "scanning")
                self.finish_turn()
        result = self.maps()[-1]
        self.assertEqual(result["status"], "done")
        self.assertEqual([s["heading_deg"] for s in result["samples"]], [0, 80, 160, 240, 320])
        self.assertEqual((result["heading_source"], result["turn_deg_measured"]), ("imu", 80))
        self.assertEqual([t["name"] for t in self.turns()].count("turn left"), 4)
        progress = [m["progress"] for m in self.maps() if m["status"] == "scanning"]
        self.assertEqual(progress[-1], [4, 5])        # a fifth stop was needed

    def test_imu_lost_mid_scan_falls_back_to_turn_deg(self):
        self.arbiter.on_message("map/scan", {"id": "s1", "user": "admin", "ts": NOW})
        for i, yaw in enumerate((0, 85, None, None)):
            self.measure_with_yaw(100, yaw)
            if i < 3:
                self.finish_turn()
        result = self.maps()[-1]
        self.assertEqual(result["status"], "done")
        self.assertEqual([s["heading_deg"] for s in result["samples"]], [0, 85, 175, 265])
        self.assertEqual(result["heading_source"], "mixed")

    def test_without_imu_headings_are_steps(self):
        self.arbiter.on_message("map/scan", {"id": "s1", "user": "admin", "ts": NOW})
        for i in range(4):
            self.measure(100)
            if i < 3:
                self.finish_turn()
        result = self.maps()[-1]
        self.assertEqual((result["heading_source"], result["turn_deg_measured"]), ("steps", None))

    def test_waits_for_the_body_to_settle(self):
        self.arbiter.on_message("map/scan", {"id": "s1"})
        for _ in range(3):
            self.distance(40)                         # too early, body may still sway
        self.arbiter.tick()
        self.assertEqual(self.maps()[-1]["progress"], [0, 4])
        self.measure(40)
        self.assertEqual(self.maps()[-1]["progress"], [1, 4])

    def test_no_echo_counts_as_free(self):
        self.arbiter.on_message("map/scan", {"id": "s1"})
        self.mono.t += 0.5
        self.arbiter.tick()
        self.mono.t += 1.5
        self.distance(100)                            # keeps the sensor fresh, too few readings
        self.mono.t += 0.7
        self.arbiter.tick()
        self.assertEqual(self.maps()[-1]["samples"], [{"heading_deg": 0, "cm": None}])

    def test_manual_control_aborts_and_others_wait(self):
        self.arbiter.on_message("map/scan", {"id": "s1"})
        self.arbiter.on_message("agent/goal", {"id": "g1", "name": "forward", "ts": NOW})
        self.arbiter.tick()
        self.assertEqual([m[1]["reason"] for m in self.topics("arbiter/rejected")], ["scan in progress"])
        self.assertEqual(self.turns(), [])            # wander waits too
        self.arbiter.on_message("remote/state", {"x": 0, "y": -1})
        self.arbiter.tick()
        self.assertEqual((self.maps()[-1]["status"], self.maps()[-1]["message"]), ("aborted", "manual control"))

    def test_refused_without_sensor_or_body(self):
        self.mono.t += 2
        self.arbiter.on_message("map/scan", {"id": "s1"})
        self.assertEqual((self.maps()[-1]["status"], self.maps()[-1]["message"]),
                         ("refused", "no ultrasonic readings"))

    def test_rejected_turn_aborts(self):
        self.arbiter.on_message("map/scan", {"id": "s1"})
        self.measure(60)
        self.arbiter.tick()
        self.arbiter.on_message("event/rejected", {"id": self.turns()[-1]["id"], "reason": "battery critical"})
        self.assertEqual(self.maps()[-1]["message"], "body refused the turn: battery critical")
        self.assertFalse(self.arbiter.scan.active())


class OccupancyTest(unittest.TestCase):

    def test_echo_marks_free_then_occupied(self):
        grid = localmap.occupancy([(0, 50)], cell_cm=10, radius_cm=100, beam_deg=0.1)
        column = "".join(row[10] for row in grid)     # straight ahead, from the far end to the robot
        self.assertEqual(column[:5], "?????")
        self.assertEqual(column[5], "#")
        self.assertEqual(column[6:10], "....")

    def test_no_echo_is_free_to_the_edge(self):
        grid = localmap.occupancy([(90, None)], cell_cm=10, radius_cm=100, beam_deg=0.1, max_cm=200)
        self.assertEqual(grid[9][:10], "." * 10)      # to the left
        self.assertEqual(grid[9][11:], "?" * 9)


class ScanWithCameraTest(ArbiterTestBase):

    def setUp(self):
        self.make({"scan": {"turns": 2, "turn_deg": 90, "settle_s": 0.4, "readings": 3}})
        self.arbiter.on_message("status", {"status": "online"})
        self.arbiter.on_message("state/motion", {"status": "idle", "queue_len": 0})
        self.distance(100)
        self.floor([])                                # vision is alive

    def floor(self, bands):
        self.arbiter.on_message("sensor/vision/floor", {"bands": bands, "max_cm": 150, "ts": NOW})

    def last_map(self):
        return [m[1] for m in self.sent if m[0] == "map/local"][-1]

    def test_waits_for_a_settled_frame_and_uses_it(self):
        self.arbiter.on_message("map/scan", {"id": "s1"})
        self.mono.t += 0.5
        for _ in range(3):
            self.distance(70)
        self.arbiter.tick()
        self.assertEqual(self.last_map()["progress"], [0, 2])       # no camera frame yet
        self.floor([{"bearing_deg": 20, "cm": 60.0}, {"bearing_deg": -20, "cm": None}])
        self.arbiter.on_message("sensor/vision/detections", {"objects": [
            {"label": "chair", "score": 0.8, "bearing_deg": -15, "floor_cm": 55.0},
            {"label": "cat", "score": 0.6, "bearing_deg": 3, "floor_cm": None},
            {"label": "old", "score": 0.9}]})
        self.arbiter.tick()
        m = self.last_map()
        self.assertEqual(m["floor"], [{"heading_deg": 20, "cm": 60.0}, {"heading_deg": 340, "cm": None}])
        self.assertEqual([(o["label"], o["heading_deg"], o["cm"]) for o in m["objects"]],
                         [("cat", 3, 70.0), ("chair", 345, 55.0)])  # cat: centered, ultrasonic distance
        self.assertEqual(m["nearest"], (20, 60.0))                  # the camera saw it closer than the sonar

    def test_goes_on_without_camera_after_the_timeout(self):
        self.arbiter.on_message("map/scan", {"id": "s1"})
        self.mono.t += 0.5
        for _ in range(3):
            self.distance(70)
        self.arbiter.tick()
        self.mono.t += 2.0
        self.distance(70)
        self.arbiter.tick()
        self.assertEqual(self.last_map()["progress"], [1, 2])
        self.assertEqual(self.last_map()["floor"], [])


class OccupancyWithFloorTest(unittest.TestCase):

    def test_floor_edge_marks_obstacle_the_ultrasonic_missed(self):
        grid = localmap.occupancy([(0, None)], cell_cm=10, radius_cm=100, beam_deg=0.1, max_cm=200,
                                  floor=[(0, 40.0)], floor_beam_deg=0.1)
        column = "".join(row[10] for row in grid)
        self.assertEqual(column[6], "#")              # 40 cm ahead
        self.assertEqual(column[:6], "......")        # ultrasonic: no echo, free beyond

    def test_objects_are_merged_per_label_and_direction(self):
        merged = localmap.merge_objects([
            {"label": "chair", "heading_deg": 350, "cm": 50, "score": 0.5},
            {"label": "chair", "heading_deg": 5, "cm": 52, "score": 0.9},
            {"label": "chair", "heading_deg": 180, "cm": 80, "score": 0.7},
            {"label": "cat", "heading_deg": 0, "cm": None, "score": 0.6}])
        self.assertEqual([(o["label"], o["heading_deg"]) for o in merged],
                         [("cat", 0), ("chair", 5), ("chair", 180)])


class TipoverTest(ArbiterTestBase):

    def setUp(self):
        self.make({"rule": [OBSTACLE_RULE, TIPOVER_RULE]})

    def attitude(self, tilt):
        self.arbiter.on_message("sensor/imu/attitude", {"roll": tilt, "pitch": 0, "yaw": 0, "tilt": tilt, "ts": NOW})

    def test_stops_when_tipped_over_even_while_idle(self):
        for _ in range(4):
            self.attitude(95)
        self.assertEqual(self.topics("cmd/stop"), [])
        self.attitude(95)
        stop = self.topics("cmd/stop")
        self.assertEqual(len(stop), 1)
        self.assertEqual(stop[0][1]["reason"], "tipped_over")
        self.assertEqual(stop[0][1]["sit"], False)

    def test_walking_sway_and_a_jolt_do_not_stop(self):
        for tilt in (5, 8, 70, 6, 4, 80, 7, 5, 3):
            self.attitude(tilt)
        self.assertEqual(self.topics("cmd/stop"), [])

    def test_keeps_stopping_while_lying_there(self):
        for _ in range(5):
            self.attitude(170)
        for _ in range(3):
            self.mono.t += 0.6
            self.attitude(170)
        self.assertEqual(len(self.topics("cmd/stop")), 4)

    def test_upright_again_ends_it(self):
        for _ in range(5):
            self.attitude(120)
        for _ in range(5):
            self.mono.t += 0.6
            self.attitude(2)
        self.assertEqual(len(self.topics("cmd/stop")), 3)   # median drops below 60 after 3 upright readings


class EdgeTest(ArbiterTestBase):

    def setUp(self):
        self.make({"rule": [CLIFF_RULE, NOSE_DOWN_RULE, BUMP_RULE]})

    def moving(self, name):
        self.arbiter.on_message("state/motion", {"status": "running", "name": name, "queue_len": 0})

    def depth(self, drop_cm):
        self.arbiter.on_message("sensor/vision/depth", {"status": "ok", "drop_cm": drop_cm, "ts": NOW})

    def pitch(self, deg, bump=0.0):
        self.arbiter.on_message("sensor/imu/attitude", {"roll": 0, "pitch": deg, "yaw": 0, "tilt": abs(deg),
                                                        "bump_ms2": bump, "ts": NOW})

    def test_a_jolt_stops_a_forward_walk_only(self):
        self.moving("turn left")
        self.pitch(2, bump=9.0)
        self.moving("forward")
        self.pitch(2, bump=3.0)
        self.assertEqual(self.topics("cmd/stop"), [])
        self.pitch(2, bump=7.5)
        self.assertEqual([m[1]["reason"] for m in self.topics("cmd/stop")], ["bump"])

    def test_floor_ending_ahead_stops_a_forward_walk(self):
        self.moving("forward")
        self.depth(25.0)
        self.assertEqual(self.topics("cmd/stop"), [])            # one frame is not enough
        self.depth(22.0)
        self.assertEqual([m[1]["reason"] for m in self.topics("cmd/stop")], ["cliff"])

    def test_single_false_edges_seconds_apart_do_not_add_up(self):
        self.moving("forward")                                   # seen on flat floor, 2026-12-24
        for cm in (10.3, None, None, 18.3, None, 12.0, None):
            self.depth(cm)
        self.assertEqual(self.topics("cmd/stop"), [])
        self.depth(12.0)
        self.depth(11.0)
        self.assertEqual([m[1]["reason"] for m in self.topics("cmd/stop")], ["cliff"])

    def test_no_edge_far_edge_or_turning_do_not_stop(self):
        self.moving("forward")
        for cm in (None, None, 80.0, 75.0):
            self.depth(cm)
        self.moving("turn left")
        self.depth(20.0)
        self.depth(20.0)
        self.assertEqual(self.topics("cmd/stop"), [])

    def test_nose_dipping_while_walking_forward_stops(self):
        self.moving("forward")
        for deg in (4, -3, 18, 5, 3):                            # rocking and a jolt
            self.pitch(deg)
        self.assertEqual(self.topics("cmd/stop"), [])
        for deg in (20, 24, 27):
            self.pitch(deg)
        self.assertEqual([m[1]["reason"] for m in self.topics("cmd/stop")], ["nose_down"])


if __name__ == "__main__":
    unittest.main()
