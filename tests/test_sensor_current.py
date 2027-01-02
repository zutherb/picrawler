import unittest

from services.cli import logic
from services.common.presence import Absent
from services.sensor_current.__main__ import REOPEN_AFTER, Node
from services.sensor_current.ina226 import CONFIG, MANUFACTURER, SETTINGS, FakeIna226, Ina226
from services.sensor_current.meter import Meter
from services.web import hardware
from services.web.metrics import current_summary


class Chip:
    """Registers of an INA226 as it starts up."""

    def __init__(self, shunt=0, bus=6240, maker=0x5449):
        self.values, self.closed, self.broken = {0: 0x4127, 1: shunt & 0xFFFF, 2: bus, MANUFACTURER: maker}, False, False

    def read(self, register):
        if self.broken:
            raise OSError("Remote I/O error")
        return self.values[register]

    def write(self, register, value):
        self.values[register] = value

    def close(self):
        self.closed = True


def wired(chips):
    def registers(bus, address):
        if (bus, address) not in chips:
            raise OSError("nobody")
        return chips[bus, address]
    return registers


class Ina226Test(unittest.TestCase):

    def test_amps_from_the_shunt(self):
        for raw, shunt, cfg, amps in ((1600, 2.0, {}, 2.0), (1600, 10.0, {}, 0.4), (-800, 2.0, {}, -1.0),
                                      (1600, 2.0, {"reversed": True}, -2.0)):
            sensor = Ina226({"shunt_mohm": shunt, **cfg}, wired({(1, 0x40): Chip(raw)})).open()
            a, v, over = sensor.read()
            self.assertAlmostEqual(a, amps)
            self.assertAlmostEqual(v, 7.8)
            self.assertFalse(over)

    def test_range_and_a_missing_vbs_wire(self):
        sensor = Ina226({}, wired({(1, 0x40): Chip(0x7FFF, bus=3)})).open()
        a, v, over = sensor.read()
        self.assertAlmostEqual(a, 40.96, places=1)
        self.assertEqual((v, over), (None, True))

    def test_finds_it_at_another_address_and_leaves_other_chips_alone(self):
        other, chip = Chip(maker=0x1234), Chip()
        Ina226({}, wired({(1, 0x40): other, (1, 0x44): chip})).open()
        self.assertEqual((other.values[CONFIG], other.closed, chip.values[CONFIG]), (0x4127, True, SETTINGS))
        with self.assertRaises(Absent):
            Ina226({"address": "0x41"}, wired({(1, 0x40): chip})).open()

    def test_settings_come_back_after_a_dip_of_the_supply(self):
        chip = Chip()
        sensor = Ina226({}, wired({(1, 0x40): chip})).open()
        chip.values[CONFIG] = 0x4127
        sensor.check()
        self.assertEqual(chip.values[CONFIG], SETTINGS)

    def test_settings_mean_16_times_1100_us_continuous(self):
        self.assertEqual(SETTINGS, 0x4527)

    def test_a_shunt_of_zero_is_refused(self):
        with self.assertRaises(ValueError):
            Ina226({"shunt_mohm": 0})


class MeterTest(unittest.TestCase):

    def test_counts_charge_and_keeps_the_peak(self):
        meter = Meter()
        for i in range(3601):
            meter.feed(2.0 if i % 2 else 1.0, 7.5, False, i * 1.0)
        msg = meter.message()
        self.assertAlmostEqual(msg["out_mah"], 1500.0, delta=1.0)
        self.assertAlmostEqual(msg["out_wh"], 11.25, delta=0.01)
        self.assertEqual((msg["a_max"], msg["in_mah"]), (2.0, 0.0))
        self.assertNotIn("over", msg)
        self.assertIsNone(meter.message())

    def test_charging_a_gap_and_no_voltage(self):
        meter = Meter()
        meter.feed(-1.0, None, True, 0.0)
        meter.feed(-1.0, None, False, 0.9)
        meter.feed(-1.0, None, False, 100.0)             # unplugged in between
        msg = meter.message()
        self.assertEqual((msg["out_mah"], msg["in_mah"], msg["v"], msg["w"], msg["over"]), (0.0, 0.2, None, None, True))


class NodeTest(unittest.TestCase):

    def setUp(self):
        self.t, self.sent, self.states, test = 0.0, [], [], self

        class Bus:
            def publish(self, topic, payload):
                test.sent.append((topic, payload))

        class Presence:
            def set(self, status, **extra):
                news = not test.states or test.states[-1] != status
                if news:
                    test.states.append(status)
                return news
        self.make = lambda hardware: Node(hardware, Bus(), Presence(), mono=lambda: self.t)

    def run_for(self, node, steps):
        for _ in range(steps):
            self.t += max(node.step(), 0.001)

    def test_publishes_five_times_a_second(self):
        self.run_for(self.make(FakeIna226(lambda: self.t)), 50)
        self.assertEqual((len(self.sent), self.states), (10, ["online"]))
        self.assertEqual(set(self.sent[0][1]), {"a", "a_max", "v", "v_min", "w", "out_mah", "in_mah", "out_wh", "ts"})

    def test_absent_then_plugged_in_then_gone(self):
        chips = {}
        node = self.make(Ina226({}, wired(chips)))
        self.assertEqual(node.step(), 30.0)
        chips[1, 0x40] = chip = Chip(1600)
        self.run_for(node, 5)
        self.assertEqual(self.sent[-1][1]["a"], 2.0)
        chip.broken = True
        self.run_for(node, REOPEN_AFTER)
        self.assertTrue(chip.closed)
        del chips[1, 0x40]
        node.step()
        self.assertEqual(self.states, ["absent", "online", "error", "absent"])


READING = {"a": 0.64, "a_max": 0.9, "v": 7.62, "v_min": 7.6, "w": 4.9, "out_mah": 41.0, "in_mah": 0.0, "ts": 999.0}


class ShownTest(unittest.TestCase):

    def test_web_statistics(self):
        s = current_summary([READING, dict(READING, a=1.64, a_max=3.0, w=12.0, out_mah=42.0)])
        self.assertEqual(s, {"battery_a": 1.14, "battery_a_max": 3.0, "battery_w": 8.4, "battery_out_mah": 42.0})
        self.assertEqual(set(current_summary([]).values()), {None})
        self.assertEqual(current_summary([dict(READING, v=None, w=None)])["battery_w"], None)

    def test_command_line(self):
        facts = logic.Facts(wall=lambda: 1000.0)
        self.assertIsNone(logic.current_line(facts, color=False))
        facts.on_message("sensor/current/status", {"status": "online"})
        facts.on_message("sensor/current/reading", READING)
        self.assertEqual(logic.current_line(facts, color=False), "0.64 A   4.9 W  peak 0.90 A, 41 mAh used")
        facts.on_message("sensor/current/reading", dict(READING, a=-1.0, w=-7.9, in_mah=300.0))
        self.assertIn("charging, 300 mAh in", logic.current_line(facts, color=False))
        facts.on_message("sensor/current/reading", dict(READING, ts=900.0))
        self.assertIsNone(logic.current_line(facts, color=False))

    def test_hardware_check(self):
        for status, reading, expected in (("online", READING, "ok"), ("online", dict(READING, over=True), "bad"),
                                          ("online", dict(READING, v=None, w=None), "warn"), ("online", None, "warn"),
                                          ("absent", None, "unknown"), ("error", None, "warn"), ("offline", None, "unknown")):
            facts = {"sensor/current/status": ({"status": status}, 1000.0)}
            if reading:
                facts["sensor/current/reading"] = (reading, 1000.0)
            found = {c["name"]: c["status"] for c in hardware.assess({}, facts, 1000.0)}
            self.assertEqual(found["Battery current (INA226)"], expected, status)
        self.assertNotIn("Battery current (INA226)", [c["name"] for c in hardware.assess({}, {}, 1000.0)])
