import unittest

from services.arbiter.arbiter import Arbiter
from services.sensor_gamepad.gamepad import BUTTON_NAMES, RAW_DPAD, PadState, dpad_from_report, normalize

NOW = 1_762_900_000.0


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


class NormalizeTest(unittest.TestCase):

    def test_range_and_deadzone(self):
        self.assertEqual(normalize(0, 0, 255, 0.15), -1.0)
        self.assertEqual(normalize(255, 0, 255, 0.15), 1.0)
        self.assertEqual(normalize(130, 0, 255, 0.15), 0.0)
        self.assertEqual(normalize(-32768, -32768, 32767, 0.1), -1.0)
        self.assertGreater(normalize(200, 0, 255, 0.15), 0.4)
        self.assertEqual(normalize(5, 0, 0, 0.1), 0.0)

    def test_pad_state(self):
        pad = PadState(axis_x=0, axis_y=1)
        pad.set_range(0, 0, 255)
        pad.set_range(1, 0, 255)
        self.assertTrue(pad.on_axis(1, 0))
        self.assertFalse(pad.on_axis(1, 0))
        self.assertFalse(pad.on_axis(5, 0))         # unknown axis
        self.assertTrue(pad.on_button("BTN_SOUTH", True))
        payload = pad.payload()
        self.assertEqual((payload["x"], payload["y"], payload["buttons"]), (0.0, -1.0, ["BTN_SOUTH"]))

    def test_inverted_axis_for_the_nimbus(self):
        from services.sensor_gamepad.gamepad import inverted_axes
        self.assertEqual(inverted_axes(0x0111, 0x1420, {}), {"y"})               # SteelSeries Nimbus
        self.assertEqual(inverted_axes(0x045e, 0x02e0, {}), set())               # any other pad
        self.assertEqual(inverted_axes(0x0111, 0x1420, {"invert_y": False}), set())
        self.assertEqual(inverted_axes(0x045e, 0x02e0, {"invert_ry": True}), {"ry"})
        pad = PadState(axis_x=0, axis_y=1, invert={"y"})
        pad.set_range(0, 0, 255)
        pad.set_range(1, 0, 255)
        pad.on_axis(1, 255)                  # the Nimbus reports forward as positive
        self.assertEqual(pad.payload()["y"], -1.0)
        pad.on_axis(1, 128)
        self.assertEqual(pad.payload()["y"], 0.0)    # no -0.0 in the dead zone

    def test_right_stick_and_dpad(self):
        pad = PadState(axis_x=0, axis_y=1, axis_rx=2, axis_ry=5, hat_x=16, hat_y=17)
        for code in (0, 1, 2, 5):
            pad.set_range(code, -127, 127)
        self.assertTrue(pad.on_axis(2, 127))
        self.assertTrue(pad.on_axis(17, -1))            # D-pad up
        p = pad.payload()
        self.assertEqual((p["rx"], p["ry"], p["dpad"]), (1.0, 0.0, [0, -1]))
        self.assertEqual((p["x"], p["y"]), (0.0, -1.0))  # stick centered: the D-pad drives
        pad.on_axis(0, 127)                              # stick wins over the D-pad
        self.assertEqual((pad.payload()["x"], pad.payload()["y"]), (1.0, 0.0))
        self.assertFalse(pad.on_axis(None, 3))

    def test_nimbus_buttons_by_position(self):
        names = BUTTON_NAMES[(0x0111, 0x1420)]
        self.assertEqual(names[306], "BTN_WEST")        # X, kernel says BTN_C
        self.assertEqual(names[308], "BTN_TL")          # L1, kernel says BTN_WEST
        self.assertNotIn(304, names)                    # A is already BTN_SOUTH
        self.assertEqual(len(set(names.values())), len(names))

    def test_raw_dpad_of_the_nimbus(self):
        layout = RAW_DPAD[(0x0111, 0x1420)]

        def report(up=0, right=0, down=0, left=0):
            return bytes([up, right, down, left] + [0] * 13)

        self.assertEqual(dpad_from_report(report(), layout), (0, 0))
        self.assertEqual(dpad_from_report(report(up=0xe8), layout), (0, -1))
        self.assertEqual(dpad_from_report(report(down=0x8b, right=0xa5), layout), (1, 1))
        self.assertEqual(dpad_from_report(report(left=0x74), layout), (-1, 0))
        self.assertEqual(dpad_from_report(report(up=0x11), layout), (0, 0))     # light touch
        self.assertIsNone(dpad_from_report(b"\x01\x02", layout))
        # without HAT axes the stale start value of the kernel never shows up
        pad = PadState(axis_x=0, axis_y=1)
        pad.set_dpad(*dpad_from_report(report(left=0xff), layout))
        self.assertEqual(pad.payload()["x"], -1.0)


class ManualTest(unittest.TestCase):

    def setUp(self):
        self.sent = []
        self.mono = Clock(100.0)
        self.arbiter = Arbiter(lambda *m: self.sent.append(m), {
            "rule": [{"name": "obstacle_stop", "when": "sensor/ultrasonic/distance", "condition": "cm < 15",
                      "then": {"kind": "stop", "reason": "obstacle"}, "priority": "safety",
                      "when_motion": ["forward"], "median_of": 1}],
            "wander": {"enabled": True},
            "manual": {"buttons": {"BTN_NORTH": "wave"}},
        }, wall=Clock(NOW), mono=self.mono)
        self.arbiter.on_message("status", {"status": "online"})
        self.arbiter.on_message("state/motion", {"status": "idle", "queue_len": 0})

    def pad(self, x=0.0, y=0.0, buttons=()):
        self.arbiter.on_message("sensor/gamepad/state", {"x": x, "y": y, "buttons": list(buttons), "ts": NOW})

    def actions(self):
        return [m[1]["name"] for m in self.sent if m[0] == "cmd/action"]

    def finish_last(self):
        last = [m[1] for m in self.sent if m[0] == "cmd/action"][-1]
        self.arbiter.on_message("state/motion", {"status": "idle", "command_id": last["id"], "queue_len": 0})

    def test_stick_directions(self):
        for (x, y), expected in (((0, -1), "forward"), ((0, 1), "backward"),
                                 ((-1, 0.2), "turn left"), ((0.9, 0), "turn right")):
            self.pad(x, y)
            self.arbiter.tick()
            self.assertEqual(self.actions()[-1], expected)
            self.finish_last()

    def test_center_sends_nothing(self):
        self.pad(0.3, -0.2)
        self.arbiter.tick()
        self.assertEqual(self.actions(), [])

    def test_button_edge_and_stop_button(self):
        self.pad(buttons=["BTN_NORTH"])
        self.arbiter.tick()
        self.finish_last()
        self.pad(buttons=["BTN_NORTH"])              # still held: no repeat
        self.arbiter.tick()
        self.assertEqual(self.actions(), ["wave"])
        self.pad(buttons=["BTN_SELECT"])
        self.assertEqual([m[1]["reason"] for m in self.sent if m[0] == "cmd/stop"], ["gamepad"])

    def test_manual_pauses_wander(self):
        self.arbiter.on_message("sensor/ultrasonic/distance", {"cm": 80})
        self.pad(0, 0.9)                             # backward
        self.arbiter.tick()
        self.finish_last()
        self.pad()                                   # released, still within hold_s
        self.arbiter.on_message("sensor/ultrasonic/distance", {"cm": 80})
        self.mono.t += 2
        self.pad()
        self.arbiter.on_message("sensor/ultrasonic/distance", {"cm": 80})
        self.arbiter.tick()
        self.assertEqual(self.actions(), ["backward"])
        self.mono.t += 1.5                           # hold_s (3 s) over: wander resumes
        self.pad()
        self.arbiter.on_message("sensor/ultrasonic/distance", {"cm": 80})
        self.arbiter.tick()
        self.assertEqual(self.actions(), ["backward", "forward"])

    def test_obstacle_stop_only_while_walking_forward(self):
        self.arbiter.on_message("sensor/ultrasonic/distance", {"cm": 5})
        self.assertEqual([m for m in self.sent if m[0] == "cmd/stop"], [])
        self.arbiter.on_message("state/motion", {"status": "running", "name": "turn left"})
        self.arbiter.on_message("sensor/ultrasonic/distance", {"cm": 5})
        self.assertEqual([m for m in self.sent if m[0] == "cmd/stop"], [])
        self.arbiter.on_message("state/motion", {"status": "running", "name": "forward"})
        self.arbiter.on_message("sensor/ultrasonic/distance", {"cm": 5})
        self.assertEqual(len([m for m in self.sent if m[0] == "cmd/stop"]), 1)

    def test_garbage_pad_payload(self):
        for payload in ({"x": "left"}, {"x": True, "y": 0}, {"buttons": "BTN_NORTH"}, None):
            self.arbiter.on_message("sensor/gamepad/state", payload)
        self.arbiter.tick()
        self.assertEqual(self.actions(), [])


if __name__ == "__main__":
    unittest.main()


class AgentPausesWanderTest(unittest.TestCase):

    def test_wander_waits_while_agent_busy(self):
        sent = []
        arbiter = Arbiter(lambda *m: sent.append(m), {"wander": {"enabled": True}}, wall=Clock(NOW), mono=Clock(100.0))
        arbiter.on_message("status", {"status": "online"})
        arbiter.on_message("state/motion", {"status": "idle", "queue_len": 0})
        arbiter.on_message("agent/status", {"status": "online", "busy": True})
        arbiter.on_message("sensor/ultrasonic/distance", {"cm": 80})
        arbiter.tick()
        self.assertEqual([m for m in sent if m[0] == "cmd/action"], [])
        arbiter.on_message("agent/status", {"status": "online", "busy": False})
        arbiter.tick()
        self.assertEqual(len([m for m in sent if m[0] == "cmd/action"]), 1)


class RemoteTest(unittest.TestCase):

    def setUp(self):
        self.sent = []
        self.mono = Clock(100.0)
        self.arbiter = Arbiter(lambda *m: self.sent.append(m), {"wander": {"enabled": True}},
                               wall=Clock(NOW), mono=self.mono)
        self.arbiter.on_message("status", {"status": "online"})
        self.arbiter.on_message("state/motion", {"status": "idle", "queue_len": 0})

    def remote(self, **payload):
        self.arbiter.on_message("remote/state", dict({"x": 0, "y": 0, "user": "anna", "ts": NOW}, **payload))

    def actions(self):
        return [(m[1]["name"], m[1]["speed"]) for m in self.sent if m[0] == "cmd/action"]

    def finish_last(self):
        last = [m[1] for m in self.sent if m[0] == "cmd/action"][-1]
        self.arbiter.on_message("state/motion", {"status": "idle", "command_id": last["id"], "queue_len": 0})

    def test_stick_with_speed_and_action(self):
        self.remote(y=-1, speed=40)
        self.arbiter.tick()
        self.finish_last()
        self.remote(action="wave", speed=90)
        self.arbiter.tick()
        self.assertEqual(self.actions(), [("forward", 40), ("wave", 90)])

    def test_dead_man_when_the_browser_goes_quiet(self):
        self.remote(x=1)
        self.arbiter.tick()
        self.finish_last()
        self.mono.t += 1.5                       # no more remote messages
        self.arbiter.tick()
        self.assertEqual(self.actions(), [("turn right", 70)])

    def test_remote_pauses_wander_and_rejects_garbage(self):
        self.arbiter.on_message("sensor/ultrasonic/distance", {"cm": 80})
        self.remote(y=1)
        self.arbiter.tick()
        self.assertEqual(self.actions(), [("backward", 70)])
        self.remote(x="left")
        self.remote(action="self-destruct")
        self.remote(x=1, retain_is_ignored=True)
        self.arbiter.on_message("remote/state", {"x": 1, "y": 0}, retain=True)
        self.assertNotIn("self-destruct", [a for a, _ in self.actions()])

    def test_freshest_source_wins(self):
        self.arbiter.on_message("sensor/gamepad/state", {"x": 0, "y": -1, "buttons": []})
        self.mono.t += 0.2
        self.remote(x=-1)
        self.arbiter.tick()
        self.assertEqual(self.actions()[0][0], "turn left")
