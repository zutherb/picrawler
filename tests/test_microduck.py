"""services/body_microduck and services/sensor_microduck against tests/fake_duck.py."""
import json
import math
import os
import pathlib
import re
import shutil
import tempfile
import time
import unittest

from picrawler.executor import Command
from services.body.adapter import BodyAdapter
from services.body_microduck.__main__ import connect, read_volts
from services.body_microduck.motion import ACTIONS, Duck, DuckExecutor, Speeds
from services.body_microduck.rpc import DuckError, DuckLink, Latest
from services.body_microduck.shadow import Shadow, parse
from services.common import topics
from services.sensor_microduck.__main__ import ATTITUDE_TOPIC, DISTANCE_TOPIC, Reporter
from services.sensor_microduck.distance import NOTHING, ahead_cm, level_from_gravity
from services.sensor_imu.attitude import rotate
from tests.fake_duck import FakeDuck

ROOT = pathlib.Path(__file__).resolve().parent.parent


def wait_for(condition, timeout=3.0):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if condition():
            return True
        time.sleep(0.01)
    return False


class DuckCase(unittest.TestCase):

    def setUp(self):
        folder = tempfile.mkdtemp(prefix="duck", dir="/tmp")        # a socket path has 104 characters at most
        self.addCleanup(shutil.rmtree, folder)
        self.fake = FakeDuck().start(folder)
        self.addCleanup(self.fake.stop)
        self.link, self.state = connect({"socket": self.fake.robotd})
        self.link.log = lambda text: None
        self.link.start()
        self.addCleanup(self.link.stop)
        self.assertTrue(wait_for(lambda: self.link.connected and self.state.get(1)))


class MotionTest(DuckCase):

    def setUp(self):
        super().setUp()
        self.duck = Duck(self.link, self.state, Speeds(coast_cm=0.0, coast_deg=0.0))
        self.errors = []
        self.executor = DuckExecutor(self.duck, on_state=lambda s: s.error and self.errors.append(s.error), lockout_s=0.1)
        self.executor.start()
        self.addCleanup(self.executor.shutdown, sit=False)

    def run_action(self, name, steps=1, speed=100):
        self.assertTrue(self.executor.submit(Command("action", name, steps, speed)))
        self.executor.wait_idle(10)
        return self.errors.pop() if self.errors else None

    def test_walks_the_steps_after_standing_up(self):
        self.assertIsNone(self.run_action("forward", steps=4))
        self.assertAlmostEqual(self.fake.x, 0.18, delta=0.05)
        self.assertEqual(self.fake.move, (0.0, 0.0))

    def test_turns_left_and_right(self):
        self.assertIsNone(self.run_action("turn left", steps=2))
        self.assertAlmostEqual(math.degrees(self.fake.yaw), 50, delta=12)
        self.assertIsNone(self.run_action("turn right", steps=2))
        self.assertAlmostEqual(math.degrees(self.fake.yaw), 0, delta=20)

    def test_sit_is_a_toggle_and_not_sent_twice(self):
        self.run_action("stand")
        self.run_action("sit")
        self.assertTrue(self.fake.sitting)
        self.run_action("sit")
        self.assertTrue(self.fake.sitting)
        self.run_action("stand")
        self.assertTrue(self.fake.up)

    def test_stop_reaches_the_duck_at_once(self):
        self.executor.submit(Command("action", "forward", 10, 100))
        self.assertTrue(wait_for(lambda: self.fake.x > 0.02))
        self.executor.stop()
        self.assertTrue(wait_for(lambda: self.fake.calls[-1][0] == "robot.stop", 0.2))
        self.assertTrue(wait_for(lambda: self.executor.state.status == "idle", 0.5))
        self.assertLess(self.fake.x, 0.2)

    def test_stop_ends_the_ducks_own_walk(self):
        self.fake.extra["autonomous"] = True
        self.assertTrue(wait_for(lambda: self.state.get(1).get("autonomous")))
        self.executor.stop()
        self.assertTrue(wait_for(lambda: self.fake.extra["autonomous"] is False))

    def test_stop_without_a_link_does_not_raise(self):
        self.link.stop()
        self.executor.stop()

    def test_an_action_that_goes_nowhere_ends_with_an_error(self):
        self.run_action("stand")
        self.fake.stuck = True
        self.duck._mono = lambda: time.monotonic() * 20           # its patience, twenty times shorter
        self.assertIn("did not get there", self.run_action("forward", steps=1) or "")

    def test_a_fall_ends_the_action(self):
        self.executor.submit(Command("action", "forward", 10, 100))
        self.assertTrue(wait_for(lambda: self.fake.x > 0.02))
        self.fake.safety["fallen"] = True
        self.executor.wait_idle(3)
        self.assertIn("fell over", " ".join(self.errors))

    def test_the_link_comes_back(self):
        self.fake.drop()
        self.assertTrue(wait_for(lambda: not self.link.connected))
        self.assertTrue(wait_for(lambda: self.link.connected and self.state.get(0.2), 5))
        self.assertIsNone(self.run_action("stand"))


class NotReadyTest(DuckCase):

    def reason(self, **state):
        latest = Latest()
        latest.set(state)
        return Duck(self.link, latest).not_ready()

    def test_reasons(self):
        self.assertIsNone(self.reason(safety={}, move={}))
        self.assertIn("held", self.reason(safety={"picked_up": True}))
        self.assertIn("on its own", self.reason(autonomous=True))
        self.assertIn("padd", self.reason(move={"source": "padd", "limited_by": []}))
        self.assertIsNone(self.reason(move={"source": "padd", "limited_by": ["deadman"]}))
        self.assertIsNone(self.reason(move={"source": "picrawler", "limited_by": []}))
        self.assertIn("does not answer", Duck(self.link, Latest()).not_ready())

    def test_the_adapter_refuses_with_the_reason_but_never_a_stop(self):
        sent, stops = [], []

        class Executor:
            state = type("S", (), {"status": "idle", "name": None, "priority": None, "error": None, "command_id": None})()

            def submit(self, cmd):
                raise AssertionError("must not move")

            def stop(self, *args, **kwargs):
                stops.append(args)

        duck = Duck(self.link, self.state)
        body = BodyAdapter(Executor(), lambda *m, **k: sent.append(m), {"gait": {"default": "duck"}}, walker=duck,
                           not_ready=lambda: "the duck is being held")
        body.on_message("cmd/heartbeat", {"ts": time.time()})
        body.on_message("cmd/action", {"id": "a", "name": "forward", "steps": 1, "speed": 50, "ts": time.time()})
        self.assertIn("the duck is being held", [m[1].get("reason") for m in sent if m[0] == "event/rejected"])
        body.on_message("cmd/stop", {"reason": "user"})
        self.assertTrue(stops)

    def test_battery(self):
        self.assertEqual(read_volts(self.link), 7.6)


class ShadowTest(DuckCase):
    """The crawler's messages as `picrawler mqtt` prints them, copied by the duck."""

    def setUp(self):
        super().setUp()
        self.lines = []
        self.shadow = Shadow(Duck(self.link, self.state), self.state, out=self.lines.append)
        self.shadow.executor.start()
        self.addCleanup(self.shadow.executor.shutdown, sit=False)
        self.shadow.body.on_connect()

    def feed(self, topic, payload, retained=False):
        line = "12:00:00 %s%s %s" % (topic, " (retained)" if retained else "", json.dumps(payload))
        self.shadow.on_message(*parse(line))

    def walk(self, command_id="a1", steps=10, name="forward"):
        self.feed("cmd/heartbeat", {"ts": 1.0})                  # another clock than ours
        self.feed("cmd/action", {"id": command_id, "name": name, "steps": steps, "speed": 100, "ts": 1.0})

    def test_copies_a_command_whatever_the_crawlers_clock_says(self):
        self.walk(steps=3)
        self.shadow.executor.wait_idle(5)
        self.assertGreater(self.fake.x, 0.05)
        self.assertIn("duck     forward", self.lines)
        self.assertTrue(any("duck     done after" in line and "moved" in line for line in self.lines), self.lines)

    def test_stops_with_the_crawler(self):
        for number, (topic, payload) in enumerate((
                ("cmd/stop", {"reason": "user"}), ("event/stop", {"reason": "obstacle 14 cm (body interlock)"}),
                ("event/watchdog", {"message": "heartbeat lost, stopped"}),
                ("event/rejected", {"topic": "cmd/action", "id": "s3", "reason": "obstacle 14 cm ahead"}))):
            with self.subTest(topic=topic):
                self.walk("s%d" % number)
                self.assertTrue(wait_for(lambda: self.shadow.executor.state.status == "running"))
                self.feed(topic, payload)
                self.assertTrue(wait_for(lambda: self.shadow.executor.state.status == "idle", 0.5))
                time.sleep(1.1)                                  # the lockout after a stop

    def test_a_refusal_of_something_else_does_not_stop_it(self):
        self.walk("a1")
        self.assertTrue(wait_for(lambda: self.shadow.executor.state.status == "running"))
        self.feed("event/rejected", {"topic": "cmd/action", "id": "other", "reason": "busy"})
        self.feed("event/stop", {"reason": "old"}, retained=True)
        self.assertEqual(self.shadow.executor.state.status, "running")

    def test_stops_when_the_connection_ends(self):
        self.walk()
        self.assertTrue(wait_for(lambda: self.fake.x > 0.01))
        self.shadow.lost()
        self.assertTrue(wait_for(lambda: self.shadow.executor.state.status == "idle", 0.5))

    def test_what_the_duck_cannot_do_is_reported(self):
        self.walk(name="wave", steps=1)
        self.assertTrue(any(line.startswith("duck     refused cmd/action") for line in self.lines), self.lines)

    def test_other_output_is_skipped(self):
        for line in ("", "picrawler: MQTT broker not reachable", "12:00:00 cmd/action {\"id\": \"cut o"):
            self.assertIsNone(parse(line))


class LinkTest(DuckCase):

    def test_refusal_and_unknown_method(self):
        with self.assertRaisesRegex(DuckError, "not enabled"):
            self.link.intent("robot.do", {"skill": "yes"})
        with self.assertRaisesRegex(DuckError, "unknown method"):
            self.link.request("robot.fly")

    def test_a_daemon_that_is_not_there_is_reported_once(self):
        lines = []
        link = DuckLink("/tmp/no-such-duck.sock", "x", log=lines.append)
        link.start()
        time.sleep(1.8)                                       # three attempts
        link.stop()
        self.assertEqual(len(lines), 1, lines)
        with self.assertRaises(DuckError):
            link.notify("robot.stop")


class SpeedsTest(unittest.TestCase):

    def test_never_below_what_the_gait_follows(self):
        speeds = Speeds()
        self.assertEqual(speeds.twist(0.3, 0, walking=False), (0.25, 0))
        self.assertEqual(speeds.twist(0.3, 0), (0.15, 0))
        self.assertEqual(speeds.twist(-0.2, 0), (-0.40, 0))
        self.assertEqual(speeds.twist(0, -0.1), (0, -1.5))
        self.assertAlmostEqual(speeds.twist(1.0, 0.1)[1], 0.18)
        self.assertEqual(speeds.twist(0.01, 0.01), (0, 0))


STATE = {"odom": {"position": [0, 0, 0.12], "yaw": 0}, "safety": {"gravity": [0, 0, -1]},
         "frames": {"tof": {"pos": [0.08, 0, 0.11], "quat": [1, 0, 0, 0]}}}


def depth(cells):
    distance, status = [0] * 64, [NOTHING] * 64
    for (row, col), mm in cells.items():
        distance[row * 8 + col], status[row * 8 + col] = mm, 5
    return {"distance_mm": distance, "status": status}


class DistanceTest(unittest.TestCase):

    def test_wall_clear_and_blind(self):
        wall = {(row, col): 520 for row in (3, 4) for col in range(8)}
        self.assertAlmostEqual(ahead_cm(depth(wall), STATE), 41, delta=2)      # beak 0.18 m ahead of the trunk
        self.assertEqual(ahead_cm(depth({}), STATE), 150.0)
        self.assertIsNone(ahead_cm({"distance_mm": [0] * 64, "status": [0] * 64}, STATE))
        self.assertIsNone(ahead_cm(depth(wall), {"odom": STATE["odom"]}))

    def test_a_single_zone_is_noise(self):
        self.assertEqual(ahead_cm(depth({(3, 3): 400}), STATE), 150.0)

    def test_the_floor_is_no_obstacle(self):
        down = math.sin(math.radians(22.5 - 45 / 16))
        floor = {(7, col): int(0.23 / down * 1000) for col in range(8)}
        self.assertEqual(ahead_cm(depth(floor), STATE), 150.0)
        # leaning 10 degrees forward the same reading is still the floor's
        lean = math.radians(10)
        tilted = dict(STATE, safety={"gravity": [math.sin(lean), 0, -math.cos(lean)]})
        nearer = {(7, col): int(0.215 / math.sin(math.radians(22.5 - 45 / 16) + lean) * 1000) for col in range(8)}
        self.assertEqual(ahead_cm(depth(nearer), tilted), 150.0)

    def test_level_turns_gravity_down(self):
        for gravity in ([0.3, -0.2, -0.9], [0, 0, -1], [0, 1, 0]):
            n = math.sqrt(sum(c * c for c in gravity))
            x, y, z = rotate(level_from_gravity(gravity), tuple(c / n for c in gravity))
            self.assertAlmostEqual(z, -1.0, places=6)


class FakeBus:
    def __init__(self):
        self.sent, self.status = [], []

    def publish(self, topic, payload):
        self.sent.append((topic, payload))

    def publish_status(self, status):
        self.status.append(status)


class ReporterTest(unittest.TestCase):

    def test_messages_and_status(self):
        state, frames, distance, attitude = Latest(), Latest(), FakeBus(), FakeBus()
        reporter = Reporter(state, frames, distance, attitude)
        reporter.tick()
        self.assertEqual((distance.status, attitude.status), (["absent"], ["absent"]))
        state.set(dict(STATE, policy="walk", imu={"gyro": [0, 0, 0], "quat": [math.cos(0.2), 0, 0, math.sin(0.2)]}))
        frames.set(depth({}))
        reporter.tick()
        reporter.tick()
        self.assertEqual([m[0] for m in distance.sent], [DISTANCE_TOPIC])          # a frame goes out once
        self.assertAlmostEqual(attitude.sent[0][1]["yaw"], math.degrees(0.4), delta=0.2)
        self.assertEqual(distance.status, ["absent", "online"])
        state.set(dict(STATE, policy="rise"))                                      # its height is unknown
        frames.set(depth({}))
        reporter.tick()
        self.assertEqual(len(distance.sent), 1)

    def test_each_account_stays_in_its_subtree(self):
        self.assertTrue(topics.allowed("sensor", "write", DISTANCE_TOPIC, "ultrasonic"))
        self.assertTrue(topics.allowed("sensor", "write", ATTITUDE_TOPIC, "imu"))


class DeployTest(unittest.TestCase):

    def test_ansible_allows_what_the_duck_can(self):
        text = (ROOT / "deploy/ansible/roles/microduck/vars/main.yml").read_text()
        block = re.search(r"^picrawler_allowed_actions:\n((?:  - .*\n)+)", text, re.M).group(1)
        self.assertEqual(sorted(re.findall(r"  - (.*)", block)), sorted(ACTIONS))

    def test_every_service_exists(self):
        text = (ROOT / "deploy/ansible/roles/microduck/vars/main.yml").read_text()
        for module in re.findall(r"module: (\S+)", text):
            self.assertTrue(os.path.exists(ROOT / module.replace(".", "/") / "__main__.py"), module)


if __name__ == "__main__":
    unittest.main()
