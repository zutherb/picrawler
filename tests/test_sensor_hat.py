"""Robot HAT buttons and LED (services/sensor_hat/logic.py), no hardware."""
import unittest

from services.arbiter.arbiter import Arbiter
from services.sensor_hat.logic import BUTTONS_TOPIC, EVENT_TOPIC, Button, HatNode, lit

UP, DOWN = 1, 0          # raw levels: pulled up, read 0 while pressed


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class ButtonTest(unittest.TestCase):

    def test_debounce_press_long_press_release(self):
        b = Button("usr", pressed_level=0, debounce_s=0.03, long_press_s=2.0)
        self.assertEqual(b.feed(DOWN, 0.00), [])
        self.assertEqual(b.feed(UP, 0.01), [])            # bounce
        self.assertEqual(b.feed(DOWN, 0.02), [])
        self.assertEqual(b.feed(DOWN, 0.06), [("press", None)])
        self.assertTrue(b.pressed)
        self.assertEqual(b.feed(DOWN, 1.0), [])
        self.assertEqual(b.feed(DOWN, 2.1), [("long_press", 2.04)])
        self.assertEqual(b.feed(DOWN, 3.0), [])           # only once
        b.feed(UP, 3.0)
        events = b.feed(UP, 3.05)
        self.assertEqual(events[0][0], "release")
        self.assertAlmostEqual(events[0][1], 2.99)
        self.assertFalse(b.pressed)

    def test_pressed_level_high(self):
        b = Button("rst", pressed_level=1, debounce_s=0.0)
        self.assertEqual(b.feed(1, 0.0), [("press", None)])


class PatternTest(unittest.TestCase):

    def test_patterns(self):
        self.assertTrue(lit("busy", 0.3))
        self.assertTrue(lit("idle", 0.05) and not lit("idle", 1.0))
        self.assertTrue(lit("offline", 0.1) and not lit("offline", 0.3))
        self.assertTrue(lit("battery", 0.05) and lit("battery", 0.3) and not lit("battery", 0.15))


class NodeTest(unittest.TestCase):

    def setUp(self):
        self.sent = []
        self.mono = Clock()
        self.node = HatNode(lambda *m: self.sent.append(m), [Button("usr", debounce_s=0.0), Button("rst")],
                            rate_hz=5, wall=lambda: 1.0, mono=self.mono)

    def published(self, topic):
        return [m[1] for m in self.sent if m[0] == topic]

    def test_led_follows_the_robot_state(self):
        self.node.tick({"usr": UP, "rst": UP})
        self.assertEqual(self.node.pattern, "offline")
        self.node.on_message("status", {"status": "online"})
        self.node.tick({})
        self.assertEqual(self.node.pattern, "idle")
        self.node.on_message("state/motion", {"status": "running", "name": "forward"})
        self.node.tick({})
        self.assertEqual(self.node.pattern, "busy")
        self.node.on_message("state/battery", {"present": True, "level": "low"})
        self.node.tick({})
        self.assertEqual(self.node.pattern, "battery")
        self.node.on_message("status", {"status": "offline"})
        self.node.tick({})
        self.assertEqual(self.node.pattern, "offline")
        self.assertTrue(self.node.tick({"usr": DOWN}))   # pressed: solid
        self.assertEqual(self.node.pattern, "pressed")

    def test_state_on_change_and_at_rate(self):
        self.node.tick({"usr": UP, "rst": UP})
        self.mono.t += 0.02
        self.node.tick({"usr": UP, "rst": UP})
        self.assertEqual(len(self.published(BUTTONS_TOPIC)), 1)     # unchanged, period not over
        self.node.tick({"usr": DOWN, "rst": UP})
        state = self.published(BUTTONS_TOPIC)[-1]
        self.assertEqual((state["usr"], state["rst"]), (1, 0))
        self.assertEqual(self.published(EVENT_TOPIC), [{"button": "usr", "event": "press", "ts": 1.0}])
        self.mono.t += 0.2
        self.node.tick({"usr": DOWN, "rst": UP})
        self.assertEqual(len(self.published(BUTTONS_TOPIC)), 3)     # periodic

    def test_no_battery_means_no_buttons(self):
        # unpowered HAT: both pins read low ("pressed") from the start
        self.node.on_message("state/battery", {"present": False, "ts": 1.0})
        for _ in range(20):
            self.node.tick({"usr": DOWN, "rst": DOWN})
            self.mono.t += 0.05
        state = self.published(BUTTONS_TOPIC)[-1]
        self.assertEqual((state["usr"], state["rst"], state["powered"]), (0, 0, False))
        self.assertEqual(self.published(EVENT_TOPIC), [])
        self.assertNotEqual(self.node.pattern, "pressed")
        # battery back: the readings count again
        self.node.on_message("state/battery", {"present": True, "level": "ok", "voltage": 7.6})
        self.node.tick({"usr": UP, "rst": DOWN})
        self.mono.t += 0.05
        self.node.tick({"usr": UP, "rst": DOWN})
        state = self.published(BUTTONS_TOPIC)[-1]
        self.assertEqual((state["usr"], state["rst"], state["powered"]), (0, 1, True))

    def test_long_press_of_the_hotspot_button_requests_the_hotspot(self):
        t = [0.0]
        asked = []
        node = HatNode(lambda *m: None, [Button("usr", debounce_s=0.0, long_press_s=2.0), Button("rst")],
                       mono=lambda: t[0], wall=lambda: 0.0, hotspot_button="usr", on_hotspot=lambda: asked.append(t[0]))
        for step in range(40):                       # usr held 4 s, rst held too
            t[0] = step * 0.1
            node.tick({"usr": 0, "rst": 0})
        self.assertEqual(len(asked), 1)              # once per hold
        node.tick({"usr": 1, "rst": 1})
        t[0] = 5.0
        node.tick({"usr": 0, "rst": 1})               # a short press does nothing
        t[0] = 5.5
        node.tick({"usr": 1, "rst": 1})
        self.assertEqual(len(asked), 1)

    def test_arbiter_rule_stops_on_usr(self):
        # the rule as in deploy/ansible/roles/picrawler/templates/arbiter.toml.j2
        cmds = []
        arbiter = Arbiter(lambda *m: cmds.append(m), {"rule": [{
            "name": "button_stop", "when": BUTTONS_TOPIC, "condition": "usr == 1",
            "then": {"kind": "stop", "reason": "button"}, "priority": "safety", "cooldown_s": 1.0, "median_of": 1}]})
        self.node.tick({"usr": DOWN, "rst": UP})
        for topic, payload, *_ in self.sent:
            arbiter.on_message(topic, payload, False)
        self.assertEqual([c[1]["reason"] for c in cmds if c[0] == "cmd/stop"], ["button"])


if __name__ == "__main__":
    unittest.main()
