"""The Microduck behind services/body, sensor_ultrasonic and sensor_imu, against tests/fake_duck.py."""
import asyncio
import contextlib
import io
import json
import math
import os
import pathlib
import re
import shutil
import tempfile
import threading
import time
import tomllib
import unittest
import unittest.mock

from picrawler.executor import Command
from services.body.adapter import BodyAdapter
from services.body.microduck.motion import ACTIONS, DANCE_S, PUSH_UPS, TICK_S, Duck, DuckExecutor, Speeds, dance
from services.body.microduck.robot import read_volts
from services.body.microduck.shadow import Shadow, parse
from services.common.microduck import DuckError, DuckLink, Latest, robot_link
from services.common.presence import Absent, Presence
from services.sensor_imu.__main__ import make_hardware as make_imu
from services.sensor_imu.attitude import Attitude, rotate
from services.sensor_imu.microduck import DuckImu
from services.sensor_ultrasonic.__main__ import GRID_TOPIC, step
from services.sensor_ultrasonic.__main__ import TOPIC as DISTANCE_TOPIC
from services.sensor_ultrasonic.distance import NOTHING, ahead_cm, grid, level_from_gravity
from services.sensor_ultrasonic.microduck import DuckDepth
from spikes.microduck import units, voice
from spikes.microduck.mirror import INPUTS, Eyes, Relay, vision_config
from spikes.microduck.vm import window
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
        self.link, self.state = robot_link({"socket": self.fake.robotd}, "picrawler", log=lambda text: None)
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
        self.assertTrue(wait_for(lambda: self.fake.move == (0.0, 0.0)))      # the stop is still on its way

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

    def test_dance_ends_straight_also_when_stopped(self):
        self.run_action("stand")
        self.executor.submit(Command("action", "dance", 1, 100))
        self.assertTrue(wait_for(lambda: sum(m == "robot.pose" for m, _ in self.fake.calls) > 5))
        self.executor.stop()
        self.assertTrue(wait_for(lambda: ("robot.pose", {"active": False}) in self.fake.calls, 1.0))

    def test_the_dance_stays_inside_what_the_policy_knows(self):
        frames = [dance(i * TICK_S) for i in range(int(DANCE_S / TICK_S) + 2)]
        for pose, head, mouth, turn in frames:
            self.assertTrue(-0.025 <= pose["z"] <= 0.010 and abs(pose["roll"]) < 0.26 and abs(pose["pitch"]) < 0.26)
            self.assertTrue(max(abs(head[k]) for k in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")) <= 0.5)
            self.assertTrue(0.0 <= mouth <= 1.0)
            self.assertTrue(turn == 0 or (abs(turn) >= Speeds().turn_min and pose["roll"] == pose["pitch"] == 0))
            self.assertFalse(pose["active"] and turn)         # with a pose the legs do not step
        for (a, _, _, _), (b, _, _, _) in zip(frames, frames[1:]):         # no jerks
            self.assertLess(max(abs(a[k] - b[k]) for k in ("roll", "pitch")), 0.06)
        self.assertAlmostEqual(sum(f[3] for f in frames) * TICK_S, 0.0, delta=0.5)       # ends about as it began
        pose, head, mouth, turn = dance(DANCE_S)
        self.assertEqual((pose["roll"], round(pose["pitch"], 6), round(mouth, 6), turn), (0, 0, 0, 0))

    def test_push_ups_are_ground_picks(self):
        self.assertIsNone(self.run_action("push up"))
        self.assertEqual(self.fake.picks, PUSH_UPS)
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
        self.executor.wait_idle(5)
        self.assertIn("fell over", " ".join(self.errors))
        self.assertTrue(wait_for(lambda: self.fake.up))
        self.assertEqual(self.fake.falls, 1)

    def test_a_command_gets_the_fallen_duck_up(self):
        self.run_action("stand")
        self.fake.safety["fallen"] = True
        self.assertTrue(wait_for(lambda: self.duck.not_ready() == "the duck fell over"))
        self.assertIsNone(self.duck.refuses())
        self.assertIsNone(self.run_action("forward", steps=1))
        self.assertEqual((self.fake.falls, self.fake.up), (1, True))

    def test_nobody_gets_up_in_somebodys_hand(self):
        self.run_action("stand")
        self.fake.safety.update(fallen=True, picked_up=True)
        self.assertTrue(wait_for(lambda: self.duck.refuses() == "the duck is being held"))
        self.assertIn("held", self.run_action("forward", steps=1) or "")
        self.assertEqual(self.fake.falls, 0)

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


class MirrorTest(unittest.TestCase):
    """spikes/microduck/mirror.py: the duck gets what people tell the crawler, and decides for itself."""

    def setUp(self):
        self.sent = []
        self.relay = Relay(lambda *a: self.sent.append(a), out=lambda text: None, wall=lambda: 50.0)

    def test_words_and_sticks_go_over_with_our_clock(self):
        self.relay.on_message("sensor/speech/text", {"text": "such die flasche", "wake": True, "ts": 1.0})
        self.relay.on_message("remote/state", {"x": 0, "y": -1, "ts": 1.0})
        self.relay.on_message("config/language", {"language": "de", "ts": 1.0}, True)
        self.assertEqual(self.sent, [("sensor/speech/text", {"text": "such die flasche", "wake": True, "ts": 50.0}, 1, False),
                                     ("remote/state", {"x": 0, "y": -1, "ts": 50.0}, 0, False),
                                     ("config/language", {"language": "de", "ts": 1.0}, 0, True)])

    def test_not_what_the_crawler_makes_of_it(self):
        for topic in ("cmd/action", "cmd/drive", "agent/goal", "agent/reply", "state/motion", "sensor/vision/detections"):
            self.assertNotIn(topic, INPUTS)
            self.relay.on_message(topic, {"name": "forward"})
        self.relay.on_message("cmd/stop", {"reason": "obstacle"})
        self.relay.on_message("sensor/speech/text", {"text": "old"}, True)
        self.assertEqual(self.sent, [])
        self.relay.on_message("cmd/stop", {"reason": "web:admin"})
        self.assertEqual(len(self.sent), 1)

    def test_the_duck_sees_the_crawlers_picture(self):
        try:
            from services.vision.mediad import read_frame
            from spikes.microduck.vm import webcam
        except ImportError:
            self.skipTest("numpy missing")
        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch.object(Eyes, "watch"):
            path = pathlib.Path(folder) / "media.sock"
            eyes = Eyes(path, "http://127.0.0.1:1/")
            self.addCleanup(eyes.stop)
            with self.assertRaisesRegex(OSError, "no picture"):
                read_frame(str(path))
            eyes.newest, eyes.at = bytes(webcam.BYTES), time.monotonic()
            header, pairs = read_frame(str(path))
            self.assertEqual((header["rotate"], pairs.shape), (90, (360, 320, 4)))
            eyes.at -= 10                       # the crawler is gone: no old picture
            with self.assertRaisesRegex(OSError, "no picture"):
                read_frame(str(path))
        geometry = vision_config(path.parent, path.parent, {})["geometry"]
        self.assertAlmostEqual(geometry["hfov_deg"], 42.7, delta=0.5)


class SimVoiceTest(unittest.TestCase):
    """spikes/microduck/voice.py: our services around the simulated duck."""

    def test_configs_are_toml_for_services_that_exist(self):
        for module, tables in voice.configs(pathlib.Path("/run/x"), "/m/vosk", 'Mic "ä"').items():
            with self.subTest(module=module):
                self.assertEqual(tomllib.loads(voice.toml(tables)), tables)
                self.assertTrue((voice.REPO / module.replace(".", "/") / "__main__.py").exists())

    def test_reports_what_was_heard_and_done(self):
        out = io.StringIO()
        dialogue = voice.Dialogue(None, aloud=False)
        with contextlib.redirect_stdout(out):
            for suffix, payload, retain in (
                    ("agent/status", {"status": "online"}, True),
                    ("sensor/speech/text", {"text": "roboter geh vor"}, False),
                    ("state/motion", {"status": "running", "name": "forward"}, False),
                    ("state/motion", {"status": "running", "name": "forward"}, False),
                    ("state/motion", {"status": "idle"}, False),
                    ("agent/reply", {"text": "Okay.", "brain": "intent"}, False)):
                dialogue.on_message(suffix, payload, retain)
        self.assertEqual([line.split(None, 1) for line in out.getvalue().splitlines()],
                         [["heard", "roboter geh vor"], ["duck", "forward"], ["duck", "done"], ["agent", "Okay.  (intent)"]])
        self.assertEqual(dialogue.online, {"agent/status"})


class HeadImuTest(DuckCase):

    def test_the_same_service_reads_either_imu(self):
        cfg = {"board": "microduck", "duck": {"socket": self.fake.robotd}}
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            trunk = make_imu(cfg, False)
            head = make_imu(dict(cfg, sensor={"name": "imu-head", "source": "head"}), False, "imu-head")
            self.assertTrue(wait_for(lambda: trunk.samples.get(1) and head.samples.get(1)))
        self.assertAlmostEqual(Attitude().message(*trunk.open().read())["pitch"], 0.0, delta=0.1)
        message = Attitude().message(*head.open().read())
        self.assertAlmostEqual(abs(message["pitch"]), 20.0, delta=0.1)
        self.assertEqual(message["accel"], [0.0, 0.0, 9.81])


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

    def publish_status(self, status, reason=None):
        self.status.append(status)


class SensorTest(unittest.TestCase):

    def test_distance_and_status(self):
        state, frames, bus = Latest(), Latest(), FakeBus()
        depth_sensor, presence = DuckDepth(state, frames), Presence(bus)
        step(depth_sensor, bus, presence)
        step(depth_sensor, bus, presence)
        self.assertEqual(bus.status, ["absent"])
        presence.announce()                                                        # the broker came back
        self.assertEqual(bus.status, ["absent", "absent"])
        state.set(dict(STATE, policy="walk"))
        frames.set(depth({}))
        step(depth_sensor, bus, presence)
        step(depth_sensor, bus, presence)
        self.assertEqual([m[0] for m in bus.sent], [GRID_TOPIC, DISTANCE_TOPIC])   # a frame goes out once
        self.assertEqual(bus.status[2:], ["online"])
        state.set(dict(STATE, policy="rise"))                                      # its height is unknown
        depth_sensor._grid_at = None
        frames.set(depth({}))
        step(depth_sensor, bus, presence)
        self.assertEqual([m[0] for m in bus.sent[2:]], [GRID_TOPIC])               # the zones are there in any posture

    def test_touching_a_wall_is_a_distance(self):
        class Wall:
            def read(self):
                return 0.0, None
        bus = FakeBus()
        step(Wall(), bus, Presence(bus))
        self.assertEqual(bus.sent[0][1]["cm"], 0.0)

    def test_attitude(self):
        state = Latest()
        imu = DuckImu(state)
        with self.assertRaises(Absent):
            imu.open()
        state.set(dict(STATE, imu={"gyro": [0, 0, 0], "quat": [math.cos(0.2), 0, 0, math.sin(0.2)]}))
        message = Attitude().message(*imu.open().read())
        self.assertAlmostEqual(message["yaw"], math.degrees(0.4), delta=0.2)
        self.assertNotIn("accel", message)
        with self.assertRaises(ValueError):
            DuckImu(state, "tail")

    def test_the_grid_shows_zones_and_gaps(self):
        frame = {"distance_mm": [1234] + [0] * 63, "status": [5] + [255] * 63}
        zones = grid(frame)
        self.assertEqual((zones["cm"][0][:2], len(zones["cm"]), len(zones["cm"][7])), ([123, None], 8, 8))
        self.assertIsNone(grid({"distance_mm": [1], "status": [5]}))


class DeployTest(unittest.TestCase):

    def test_ansible_allows_what_the_duck_can(self):
        text = (ROOT / "deploy/ansible/roles/microduck/vars/main.yml").read_text()
        block = re.search(r"^picrawler_allowed_actions:\n((?:  - .*\n)+)", text, re.M).group(1)
        self.assertEqual(sorted(re.findall(r"  - (.*)", block)), sorted(ACTIONS))

    def test_every_service_exists(self):
        text = (ROOT / "deploy/ansible/roles/microduck/vars/main.yml").read_text()
        for module in re.findall(r"module: (\S+)", text):
            self.assertTrue(os.path.exists(ROOT / module.replace(".", "/") / "__main__.py"), module)


class UnitsTest(unittest.TestCase):

    def test_the_web_ui_sees_the_simulations_services(self):
        from services.web.system import System, SystemActionError
        with tempfile.TemporaryDirectory() as folder:
            run = pathlib.Path(folder)
            (run / "pids.json").write_text(json.dumps({"sensor_speech": os.getpid()}))
            (run / "sensor_speech.log").write_text("one\ntwo\nheard 'tanz'\n")
            speech = "picrawler-sensor_speech.service"
            system = System([speech, "picrawler-agent.service"])
            path = "%s:%s" % (voice.pretend_systemd(run), os.environ["PATH"])
            with unittest.mock.patch.dict(os.environ, PATH=path):
                here, gone = asyncio.run(system.services())
                self.assertEqual((here["active"], gone["active"]), ("active", "inactive"))
                self.assertGreater(here["memory"], 0)
                self.assertIn("heard 'tanz'", asyncio.run(system.journal(speech)))
                with self.assertRaises(SystemActionError):
                    asyncio.run(system.restart(speech))

    def test_a_service_on_another_computer_is_there_while_its_log_arrives(self):
        with tempfile.TemporaryDirectory() as folder:
            run, speech = pathlib.Path(folder), "picrawler-sensor_speech.service"
            (run / "pids.json").write_text("{}")
            self.assertIn("inactive", units.show(run, speech))
            (run / "sensor_speech.pid").write_text("%d\n" % os.getpid())
            shown = units.show(run, speech)
            self.assertIn("ActiveState=active", shown)
            self.assertNotIn("Memory", shown)       # that would be the receiver's, not the service's


class WindowTest(unittest.TestCase):

    def test_the_second_duck_walks_its_points_and_then_stands(self):
        from spikes.microduck.vm import stage
        friend = stage.Friend([0.0, 0.0, 0.12, 1.0, 0.0, 0.0, 0.0] + [0.0] * 30)
        self.assertEqual(friend.step(0.02)[:3], [stage.START[0], stage.START[1], 0.12])
        friend.told({"walk": [[-1.0, 0.6]], "face": 0.0})
        poses = [friend.step(0.02) for _ in range(900)]
        self.assertAlmostEqual(poses[-1][0], -1.0, delta=0.06)
        self.assertAlmostEqual(friend.heading % 6.2832, 0.0, delta=0.04)
        self.assertEqual(poses[-1][7:], [0.0] * 30)
        self.assertLess(max(abs(b[0] - a[0]) for a, b in zip(poses, poses[1:])), 0.005)

    def test_what_is_nearer_counts_in_every_zone(self):
        try:
            from spikes.microduck.vm import webcam
        except ImportError as e:
            self.skipTest(str(e))
        camera = [900, 0, 700, 0], [5, 255, 5, 0]
        simulator = [400, 300, 0, 0], [5, 5, 255, 255]
        self.assertEqual(webcam.nearer(camera, simulator), ([400, 300, 700, 0], [5, 5, 5, 0]))

    def test_a_window_elsewhere_gets_the_newest_state(self):
        state = window.State()
        server = window.Server(("127.0.0.1", 0), window.Handler)
        server.state = state
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        state.put([0.0, 0.0])
        state.put([1.0, 2.5])
        states = window.states(server.server_address[1])
        self.addCleanup(states.close)
        self.assertEqual(list(next(states)), [1.0, 2.5])
        state.put([3.0, 4.0])
        self.assertEqual(list(next(states)), [3.0, 4.0])


if __name__ == "__main__":
    unittest.main()
