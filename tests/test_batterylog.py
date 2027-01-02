import os
import tempfile
import time
import unittest

from services.cli import batterylog
from services.cli.__main__ import parser

PMIC = """     3V7_WL_SW_A current(0)=0.10000000A
       3V3_SYS_A current(1)=0.20000000A
     3V7_WL_SW_V volt(8)=3.70000000V
       3V3_SYS_V volt(9)=3.30000000V
       1V8_SYS_V volt(10)=1.80000000V
        EXT5V_V volt(24)=5.10000000V
"""


class ParseTest(unittest.TestCase):

    def test_pmic_sums_rails_with_current_and_voltage(self):
        watts, ext5v = batterylog.parse_pmic(PMIC)
        self.assertAlmostEqual(watts, 0.1 * 3.7 + 0.2 * 3.3, places=3)
        self.assertEqual(ext5v, 5.1)

    def test_pmic_missing(self):
        self.assertEqual(batterylog.parse_pmic(""), (None, None))
        self.assertEqual(batterylog.parse_pmic(None), (None, None))

    def test_supply_units(self):
        out = batterylog.supply_values({"voltage_now": "7812000", "current_now": "-450000", "capacity": "71",
                                        "status": "Discharging", "voltage_max": "8400"})
        self.assertEqual(out, {"ps_voltage_now": 7.812, "ps_current_now": -0.45, "ps_capacity": 71.0,
                               "ps_voltage_max": 8.4})


class GuardTest(unittest.TestCase):

    def test_fires_after_rest_and_hold(self):
        g = batterylog.LowGuard(6.9, hold_s=60, rest_s=10)
        self.assertFalse(g.feed(6.8, True, 0))
        self.assertFalse(g.feed(6.8, True, 9))       # not rested yet
        self.assertFalse(g.feed(6.8, True, 10))      # low from here
        self.assertFalse(g.feed(6.8, True, 69))
        self.assertTrue(g.feed(6.8, True, 70))

    def test_walking_and_recovery_start_over(self):
        g = batterylog.LowGuard(6.9, hold_s=60, rest_s=10)
        g.feed(6.8, True, 0)
        g.feed(6.8, True, 50)
        self.assertFalse(g.feed(6.5, False, 80))     # sag while walking never counts
        self.assertFalse(g.feed(6.8, True, 85))
        self.assertFalse(g.feed(6.8, True, 95))      # rested, low from here
        self.assertFalse(g.feed(6.8, True, 154))
        self.assertTrue(g.feed(6.8, True, 155))
        g2 = batterylog.LowGuard(6.9, hold_s=60, rest_s=0)
        g2.feed(6.8, True, 0)
        self.assertFalse(g2.feed(7.0, True, 30))
        self.assertFalse(g2.feed(6.8, True, 80))
        self.assertFalse(g2.feed(None, True, 200))


class TableTest(unittest.TestCase):

    def test_a_file_per_day_continued_after_a_restart_and_old_ones_deleted(self):
        noon = time.mktime((2026, 12, 24, 12, 0, 0, 0, 0, -1))
        with tempfile.TemporaryDirectory() as folder:
            for name in ("battery-20261201.csv", "battery-20261220.csv", "notes.csv"):
                open(os.path.join(folder, name), "w").close()
            for columns in (["t", "v_raw"], ["t", "v_raw", "new"]):        # the second one after a restart
                table = batterylog.Table(columns, folder=folder, keep_days=14)
                table.write({"t": 1, "v_raw": 7.5, "new": 3}, noon, 0.0)
                table.close()
            table.write({"t": 2, "v_raw": 7.4}, noon + 86400, 1.0)
            table.close()
            self.assertEqual(sorted(os.listdir(folder)), [
                "battery-20261220.csv", "battery-20261224.csv", "battery-20261225.csv", "notes.csv"])
            with open(os.path.join(folder, "battery-20261224.csv")) as f:
                self.assertEqual(f.read().split(), ["t,v_raw,new", "1,7.5,", "1,7.5,3"])


class RowTest(unittest.TestCase):

    def test_what_the_pack_delivers(self):
        reading = {"a": 2.1, "a_max": 4.0, "w": 16.0, "v": 7.6, "out_mah": 12.5, "in_mah": 0.0, "ts": 999.0}
        args = (7.6, {}, {}, None, (4.0, 5.1), "0x0", 50.0, 1.0, {})
        r = batterylog.row(1000.0, *args, current=reading)
        self.assertEqual((r["pack_a"], r["pack_a_max"], r["pack_w"], r["out_mah"]), (2.1, 4.0, 16.0, 12.5))
        self.assertIn("2.10 A", batterylog.summary(r))
        self.assertIsNone(batterylog.row(1010.0, *args, current=reading).get("pack_a"))       # old
        self.assertIsNone(batterylog.row(1000.0, *args).get("pack_a"))                        # no sensor

    def test_row_and_summary(self):
        r = batterylog.row(1000.0, 7.61, {"present": True, "voltage": 7.65, "percent": 58, "level": "ok"},
                           {"status": "running", "name": "forward"}, "policy", (4.2, 5.1), "0x0", 55.0, 1.2,
                           {"ps_voltage_now": 7.61})
        self.assertEqual((r["v_raw"], r["v_body"], r["action"], r["gait"], r["pi_w"]),
                         (7.61, 7.65, "forward", "policy", 4.2))
        self.assertIn("pack 7.61 V", batterylog.summary(r))
        idle = batterylog.row(1000.0, None, None, {"status": "idle", "name": "forward"}, None, (None, None),
                              None, None, None, {})
        self.assertEqual(idle["action"], "")
        self.assertIn("pack -", batterylog.summary(idle))

    def test_parser(self):
        args = parser().parse_args(["battery-log", "--poweroff-below", "6.9", "-n", "0.5"])
        self.assertEqual((args.command, args.poweroff_below, args.interval, args.hold), ("battery-log", 6.9, 0.5, 60.0))


if __name__ == "__main__":
    unittest.main()
