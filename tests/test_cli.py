import importlib.util
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from services.cli import logic
from services.cli.__main__ import GAITS, main, parser


def facts(**topics):
    f = logic.Facts(wall=lambda: 1000.0)
    for suffix, payload in topics.items():
        f.on_message(suffix.replace("__", "/"), payload)
    return f


class UnitTest(unittest.TestCase):

    def test_service_names(self):
        units = ["picrawler-body.service", "picrawler-sensor@hat.service"]
        self.assertEqual(logic.unit_for("body", units), "picrawler-body.service")
        self.assertEqual(logic.unit_for("hat", units), "picrawler-sensor@hat.service")
        self.assertEqual(logic.unit_for("speech"), "picrawler-sensor@speech.service")
        self.assertEqual(logic.unit_for("web"), "picrawler-web.service")
        self.assertEqual(logic.unit_for("x.service"), "x.service")
        self.assertEqual(logic.short_unit("picrawler-sensor@hat.service"), "hat")


class StatusTest(unittest.TestCase):

    def test_fan_text(self):
        self.assertEqual(logic.fan_text(None, color=False), "")
        self.assertEqual(logic.fan_text({"rpm": 0, "percent": 0}, color=False), "off")
        self.assertEqual(logic.fan_text({"rpm": 0, "percent": 69}, color=True), "69 % " + logic.paint("0 rpm", "warn", True))
        self.assertEqual(logic.fan_text({"rpm": None, "percent": 30}, color=False), "30 %")

    def render(self, f, services=(), components=(), interfaces=(("wlan0", "192.168.178.58", "-40 dBm"),)):
        info = {"uptime_s": 3700, "cpu_temp_c": 52.0, "cpu_percent": 12.0, "fan": {"rpm": 3100, "percent": 49},
                "throttled": {"under_voltage": False, "under_voltage_since_boot": True}}
        return "\n".join(logic.render_status(f, list(services), info, list(components), list(interfaces),
                                             now=1000.0, color=False))

    def test_overview(self):
        f = facts(status={"status": "online"},
                  state__motion={"status": "running", "name": "forward", "priority": "goal", "queue_len": 0},
                  state__battery={"present": True, "voltage": 7.31, "percent": 31, "level": "ok",
                                  "board": "fusion_hat"},
                  sensor__ultrasonic__distance={"cm": 42.0},
                  sensor__speech__status={"status": "online", "recording": True, "error": "stalled"},
                  sensor__speech__level={"rms_db": -57.0, "threshold_db": -50.0, "ts": 999.0},
                  agent__status={"status": "online", "busy": True})
        text = self.render(f, services=[{"unit": "picrawler-body.service", "active": "active"},
                                        {"unit": "picrawler-sensor@speech.service", "active": "failed"}],
                           components=[{"name": "Battery", "status": "ok", "detail": "7.31 V"}])
        self.assertIn("up 1h01", text)
        self.assertIn("fan 49 % 3100 rpm", text)
        self.assertIn("Fusion HAT+", text)
        self.assertIn("under-voltage since boot", text)
        self.assertIn("7.31 V  31 %", text)
        self.assertIn("running forward (goal)", text)
        self.assertIn("42 cm", text)
        self.assertIn("busy", text)
        self.assertIn("-57 dBFS · speech above -50 · archiving", text)
        self.assertIn("wlan0  192.168.178.58  -40 dBm", text)
        self.assertIn("speech       failed", text)
        self.assertIn("stalled", text)            # the service's own error from its MQTT status
        self.assertIn("✓ Battery", text)

    def test_missing_battery_and_silent_microphone(self):
        f = facts(state__battery={"present": False},
                  sensor__speech__status={"status": "online"},
                  sensor__speech__level={"rms_db": -60.0, "ts": 900.0})       # 100 s old
        text = self.render(f, interfaces=())
        self.assertIn("not detected", text)
        self.assertIn("no audio from the microphone", text)
        self.assertIn("body offline", text)
        self.assertIn("no network interface", text)

    def test_statuses_by_service_name(self):
        f = facts(status={"status": "online"}, sensor__hat__status={"status": "offline"},
                  agent__status={"status": "online"})
        self.assertEqual(sorted(f.statuses()), ["agent", "body", "hat"])
        self.assertEqual(f.age("status", now=1010.0), 10.0)


class DriveTest(unittest.TestCase):

    def test_keys(self):
        d = logic.Drive(speed=70)
        self.assertEqual(d.key("w"), ("move", None))
        self.assertEqual(d.direction, "forward")
        self.assertEqual(d.payload("cli:me", wall=lambda: 5.0),
                         {"x": 0.0, "y": -1.0, "speed": 70, "user": "cli:me", "ts": 5.0})   # up is negative
        d.key("left")
        self.assertEqual(d.direction, "turn left")
        self.assertEqual(d.key("+"), ("speed", 80))
        self.assertEqual(d.key(" "), ("stop", None))
        self.assertEqual(d.stick, (0.0, 0.0))
        self.assertEqual(d.key("3"), ("action", "wave"))
        self.assertEqual(d.payload("cli:me", wall=lambda: 5.0, action="wave")["action"], "wave")
        self.assertEqual(d.key("?"), (None, None))
        d.key("d")
        self.assertEqual(d.key("q"), ("quit", None))
        self.assertEqual(d.stick, (0.0, 0.0))     # quitting centers the stick
        for _ in range(12):
            d.key("-")
        self.assertEqual(d.speed, 10)

    def test_action_keys_are_arbiter_actions(self):
        self.assertTrue(set(logic.Drive.ACTION_KEYS.values()) <= set(logic.ACTIONS))
        from services.arbiter.arbiter import Manual
        self.assertEqual(logic.ACTIONS, Manual.REMOTE_ACTIONS)

    def test_replies_are_matched_by_source(self):
        self.assertTrue(logic.reply_for({"source": "cli:me", "text": "ok"}, "cli:me"))
        self.assertFalse(logic.reply_for({"source": "speech"}, "cli:me"))
        self.assertFalse(logic.reply_for(None, "cli:me"))
        with mock.patch.dict("os.environ", {"USER": "picrawler"}, clear=True):
            self.assertEqual(logic.cli_user(), "cli:picrawler")


class CommandTest(unittest.TestCase):
    """End to end with --fake (NullBus): no broker, no hardware."""

    def run_cli(self, *argv):
        out = io.StringIO()
        with redirect_stdout(out):
            main(["--fake", "--config", "/nonexistent.toml", *argv])
        return out.getvalue()

    def test_status_ask_do_stop(self):
        self.assertIn("7.62 V", self.run_cli("status", "--no-hardware"))
        self.assertIn("(fake) Okay: wie spät ist es", self.run_cli("ask", "wie", "spät", "ist", "es"))
        self.assertIn("look left sent", self.run_cli("do", "look", "left"))
        self.assertIn("fold sent", self.run_cli("fold"))
        self.assertIn("stop sent (sit down)", self.run_cli("stop", "--sit"))
        with self.assertRaises(SystemExit):
            self.run_cli("do", "fly")

    def test_gait_shows_switches_and_refuses_unknown_ones(self):
        self.assertIn("gait: classic", self.run_cli("gait"))
        for gait in GAITS:
            self.assertIn("gait: %s" % gait, self.run_cli("gait", gait))
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            self.run_cli("gait", "gallop")

    @unittest.skipIf(importlib.util.find_spec("numpy") is None, "numpy missing")
    def test_the_body_knows_the_same_gaits(self):
        from services.body.walker import GAITS as BODY
        self.assertEqual(GAITS, BODY)

    def test_status_is_the_default(self):
        args = parser().parse_args([])
        self.assertIsNone(args.command)


if __name__ == "__main__":
    unittest.main()


class HardwareTestMapsTest(unittest.TestCase):
    """picrawler test: the maps shown while checking the wiring (no hardware)."""

    def test_every_servo_channel_has_one_leg_and_joint(self):
        from services.cli import hwtest
        seen = [hwtest.channel_info(ch)[:1] + hwtest.channel_info(ch)[2:] for ch in range(12)]
        self.assertEqual(len(set(seen)), 12)
        self.assertEqual(hwtest.channel_info(9), ("RF", "right front", 0))
        self.assertEqual(hwtest.channel_info(2), ("LR", "left rear", 2))
        with self.assertRaises(ValueError):
            hwtest.channel_info(12)

    def test_servo_map_marks_the_active_channel_and_keeps_the_columns(self):
        from services.cli import hwtest
        plain = hwtest.servo_map().splitlines()
        marked = hwtest.servo_map(4).splitlines()
        self.assertIn("Channels 3, [4], 5", marked[3])
        self.assertIn("[left front (LF)]", marked[2])
        # the right column starts where it did without a mark
        self.assertEqual(marked[3].index("Channels 9"), plain[3].index("Channels 9"))
        self.assertEqual(marked[2].index("right front"), plain[2].index("right front"))

    def test_board_map_says_where_the_plugs_go(self):
        from services.cli import hwtest
        text = hwtest.board_map()
        self.assertIn("ultrasonic TRIG  DIGITAL D1, SIG", text)
        self.assertIn("DIGITAL 4 (3rd column), SIG", text)
        self.assertIn("DIGITAL 17 (4th column), SIG", text)
        sonar = hwtest.ultrasonic_map()
        self.assertIn("GPIO4, pin 7", sonar)
        self.assertIn("GPIO17, pin 11", sonar)
        self.assertIn("GPIO27, pin 13", hwtest.ultrasonic_map(trig="D2", echo="D3"))

    def test_maps_take_gpio_numbers(self):
        from services.cli import hwtest
        sonar = hwtest.ultrasonic_map(trig="27", echo="22")      # as typed on the command line
        self.assertIn("GPIO27, pin 13", sonar)
        self.assertIn("GPIO22, pin 15", sonar)
        self.assertIn("D3", sonar)                                 # the Robot HAT's name for GPIO22
        self.assertNotIn("Warning", sonar)
        self.assertIn("DIGITAL 22, 3V3 row", hwtest.board_map(trig="27", echo="22"))

    def test_maps_warn_about_the_fusion_hats_own_pins(self):
        from services.cli import hwtest
        sonar = hwtest.ultrasonic_map(trig="21", echo="22")
        self.assertIn("GPIO21, pin 40", sonar)
        self.assertIn("GPIO21 (not on DIGITAL)", sonar)
        self.assertIn("Warning: TRIG on GPIO21, which the Fusion HAT+ uses (I2S audio)", sonar)
        board = hwtest.board_map(trig="21", echo="20")
        self.assertIn("3V3, Pi pin 1", board)                      # neither pin on DIGITAL
        with self.assertRaises(ValueError):
            hwtest.ultrasonic_map(trig="D7")

    def test_distance_bar(self):
        from services.cli import hwtest
        self.assertEqual(hwtest.distance_bar(None), "no echo")
        self.assertIn("42.0 cm", hwtest.distance_bar(42.0))

    def test_map_command(self):
        out = io.StringIO()
        with redirect_stdout(out):
            main(["--fake", "test", "map"])
        self.assertIn("FRONT", out.getvalue())
        self.assertIn("Fusion HAT+", out.getvalue())
