"""Power button (services/power/logic.py), no hardware, no broker."""
import unittest

from services.power.logic import BUTTONS_TOPIC, STATE_TOPIC, STOP_TOPIC, PowerNode


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class PowerTest(unittest.TestCase):

    def setUp(self):
        self.sent, self.off = [], []
        self.mono = Clock()
        self.node = PowerNode(lambda *m: self.sent.append(m), lambda: self.off.append(self.mono.t),
                              button="rst", hold_s=3.0, sit_s=2.0, mono=self.mono, wall=lambda: 1.0)
        self.buttons(0)                                 # released once: armed

    def buttons(self, rst, usr=0):
        self.node.on_message(BUTTONS_TOPIC, {"usr": usr, "rst": rst, "led": "idle", "ts": 1.0})

    def run_for(self, seconds, rst=1, step=0.1):
        """Tick for `seconds`, with the HAT sensor reporting every 0.2 s."""
        end = self.mono.t + seconds
        while self.mono.t < end - 1e-9:
            if round(self.mono.t * 10) % 2 == 0 and rst is not None:
                self.buttons(rst)
            self.node.tick()
            self.mono.t += step

    def states(self):
        return [m[1]["state"] for m in self.sent if m[0] == STATE_TOPIC]

    def test_hold_stops_sits_and_powers_off(self):
        self.run_for(3.2)
        stops = [m[1] for m in self.sent if m[0] == STOP_TOPIC]
        self.assertEqual(len(stops), 1)
        self.assertTrue(stops[0]["sit"])
        self.assertEqual(stops[0]["reason"], "button:poweroff")
        self.assertEqual(self.off, [])                  # sits first
        self.run_for(2.1, rst=0)                        # releasing now changes nothing
        self.assertEqual(len(self.off), 1)
        self.assertEqual(self.node.state, "poweroff")
        self.assertEqual([s for s in self.states() if s != "holding"], ["stopping", "poweroff"])

    def test_countdown_while_holding(self):
        self.run_for(1.05)
        counts = [m[1]["remaining_s"] for m in self.sent if m[0] == STATE_TOPIC]
        self.assertEqual(counts[0], 3.0)
        self.assertEqual(counts, sorted(counts, reverse=True))
        self.assertAlmostEqual(counts[-1], 2.0, places=1)

    def test_release_before_hold_cancels(self):
        self.run_for(2.0)
        self.run_for(2.0, rst=0)
        self.assertEqual(self.node.state, "idle")
        self.assertNotIn(STOP_TOPIC, [m[0] for m in self.sent])
        self.assertEqual(self.off, [])
        self.assertEqual(self.states()[-1], "idle")

    def test_stale_state_cancels(self):
        self.run_for(1.0)
        self.run_for(3.0, rst=None)                     # HAT sensor went quiet, button still "held"
        self.assertEqual(self.node.state, "idle")
        self.assertEqual(self.off, [])

    def test_pressed_from_start_never_powers_off(self):
        self.node = PowerNode(lambda *m: self.sent.append(m), lambda: self.off.append(self.mono.t),
                              button="rst", hold_s=3.0, sit_s=2.0, mono=self.mono, wall=lambda: 1.0)
        self.run_for(10.0)                              # reads pressed from boot on
        self.assertEqual(self.node.state, "idle")
        self.assertEqual(self.off, [])
        self.assertNotIn(STOP_TOPIC, [m[0] for m in self.sent])
        self.run_for(0.4, rst=0)                        # released once: a real hold works again
        self.run_for(5.5)
        self.assertEqual(len(self.off), 1)

    def test_other_button_and_retained_are_ignored(self):
        self.node.on_message(BUTTONS_TOPIC, {"usr": 1, "rst": 1}, retain=True)
        self.node.tick()
        self.assertEqual(self.node.state, "idle")
        for _ in range(40):
            self.node.on_message(BUTTONS_TOPIC, {"usr": 1, "rst": 0})
            self.node.tick()
            self.mono.t += 0.1
        self.assertEqual(self.node.state, "idle")


if __name__ == "__main__":
    unittest.main()
