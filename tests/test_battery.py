import threading
import unittest

from services.body.power import PowerWatch
from services.common.metrics import parse_throttled

from services.body.battery import BatteryMonitor, SagGuard, RuntimeEstimator, adc_to_volts, charge, percent


class BatteryMonitorTest(unittest.TestCase):

    def test_conversion_and_percent(self):
        self.assertAlmostEqual(adc_to_volts(4095), 9.9)
        self.assertAlmostEqual(adc_to_volts(3102), 7.5, places=2)
        self.assertEqual([percent(v) for v in (8.5, 8.4, 7.55, 7.0, 6.4, 5.0)], [100, 100, 50, 8, 0, 0])
        self.assertTrue(all(percent(a) >= percent(b) for a, b in zip((8.2, 7.8, 7.4, 7.0), (7.8, 7.4, 7.0, 6.6))))

    def test_level_needs_to_hold(self):
        m = BatteryMonitor(low_v=7.0, critical_v=6.6, hold_s=20, window=1)
        self.assertIsNone(m.feed(6.9, 0))           # low candidate
        self.assertIsNone(m.feed(6.9, 10))
        self.assertEqual(m.feed(6.9, 21), "low")
        self.assertIsNone(m.feed(7.05, 30))         # hysteresis: still low just above 7.0
        self.assertEqual(m.level, "low")
        m.feed(7.3, 40)
        self.assertEqual(m.feed(7.3, 61), "ok")

    def test_short_sag_while_walking_is_ignored(self):
        m = BatteryMonitor(hold_s=20, window=5)
        for t, v in enumerate([7.6, 7.6, 6.4, 6.4, 7.6, 7.6, 7.6]):
            self.assertIsNone(m.feed(v, t * 5))
        self.assertEqual(m.state()["level"], "ok")

    def test_walking_does_not_make_a_half_full_pack_low(self):
        for load_v, level in ((0.25, "ok"), (0.0, "low")):
            m = BatteryMonitor(hold_s=20, window=5, load_v=load_v)
            for t in range(5):
                m.feed(7.54, t * 2.0, resting=True)
            for t in range(5, 60):
                m.feed(7.24, t * 2.0)
            self.assertEqual(m.level, level)
        m = BatteryMonitor(hold_s=20, window=5, load_v=0.25)
        for t in range(60):
            m.feed(6.9, t * 2.0)
        self.assertEqual((m.level, m.state()["voltage"]), ("low", 6.9))      # really empty: told while walking too

    def test_no_battery(self):
        m = BatteryMonitor()
        self.assertIsNone(m.feed(0.2, 0))
        self.assertEqual(m.state(), {"present": False})


def resting(minute, start=7.68, pct_per_min=0.5):
    """Resting voltage in the linear part of the curve (0.01 V per percent)."""
    return start - 0.01 * pct_per_min * minute


class RuntimeEstimatorTest(unittest.TestCase):

    def test_learns_the_standing_drain_and_the_minutes_left(self):
        est = RuntimeEstimator(critical_v=7.0)
        for k in range(0, 15 * 30):                      # 15 min, a reading every 2 s, standing
            est.feed(resting(k / 30.0), False, k * 2.0)
        self.assertAlmostEqual(est.standing, 0.5, delta=0.02)
        self.assertIsNone(est.walking)
        state = est.state()
        self.assertEqual(state["drain_pct_min"], {"standing": round(est.standing, 3)})
        left = (charge(resting(449 / 30.0)) - charge(7.0)) / est.standing
        self.assertAlmostEqual(state["minutes_left"]["standing"], left, delta=1)

    def test_walking_drain_from_busy_windows_sag_ignored(self):
        est = RuntimeEstimator(critical_v=7.0)
        est.standing = 0.5
        level = 7.68
        for k in range(0, 20 * 30):                      # 20 min: 30 s walking, 30 s standing
            t = k * 2.0
            moving = int(t // 30) % 2 == 0
            level -= 0.01 * (2.0 if moving else 0.5) * 2 / 60
            est.feed(level - (0.25 if moving else 0.0), moving, t)   # it sags while walking
        self.assertAlmostEqual(est.walking, 2.0, delta=0.3)
        self.assertIn("walking", est.state()["minutes_left"])

    def test_nothing_known_says_nothing_and_charging_is_not_a_drain(self):
        est = RuntimeEstimator()
        self.assertEqual(est.state(), {})
        for k in range(0, 15 * 30):
            est.feed(7.40 + 0.002 * k, False, k * 2.0)    # on the charger
        self.assertIsNone(est.standing)

    def test_unplugging_the_charger_is_not_drain(self):
        def walk(tell):
            est = RuntimeEstimator()
            for k in range(0, 30 * 30):                      # 20 min at the charger, then it settles and is used a little
                minute = k / 30.0
                v = 8.4 if minute < 20 else max(7.85, 8.4 - 0.25 * (minute - 20))
                est.feed(v, minute >= 20 and k % 30 < 5, k * 2.0, charging=tell and minute < 20)
            return est
        self.assertGreater(walk(False).standing, 0.9)
        fixed = walk(True)
        self.assertTrue(fixed.standing is None or fixed.standing < 0.5)
        est = RuntimeEstimator()
        est.from_dict({"standing": 1.7, "walking": 10.2, "windows": 729, "version": 1})      # learned the wrong way
        self.assertEqual((est.standing, est.walking), (None, None))

    def test_kept_across_restarts(self):
        est = RuntimeEstimator()
        est.from_dict({"standing": 0.4, "walking": 1.8, "windows": 5, "method": 2})
        self.assertEqual((est.standing, est.walking, est.windows), (0.4, 1.8, 5))
        est.from_dict({"standing": "x", "walking": -1, "method": 2})
        self.assertEqual((est.standing, est.walking), (0.4, 1.8))


class BodyBatteryTest(unittest.TestCase):

    def setUp(self):
        from tests.test_body_adapter import Clock, FakeExecutor
        from services.body.adapter import BodyAdapter
        self.ex = FakeExecutor()
        self.sent = []
        self.mono = Clock(0.0)
        self.body = BodyAdapter(self.ex, lambda *m: self.sent.append(m),
                                {"battery": {"low_v": 7.0, "critical_v": 6.6, "hold_s": 10}},
                                wall=Clock(1_762_900_000.0), mono=self.mono)
        for name in ("_readings", "_rested"):
            setattr(self.body.battery, name, __import__("collections").deque(maxlen=1))

    def test_publishes_state_and_sits_when_critical(self):
        self.body.on_battery(7.6)
        topic, payload, qos, retain = self.sent[-1]
        self.assertEqual((topic, payload["percent"], payload["level"], retain), ("state/battery", 55, "ok", True))
        self.body.on_battery(6.5)
        self.mono.t = 11
        self.body.on_battery(6.5)
        self.assertEqual(self.ex.stops[-1], (2, True))         # SAFETY, sit down
        self.assertIn("event/battery", [m[0] for m in self.sent])

    def test_learned_drain_is_published_and_kept_on_disk(self):
        import tempfile, os
        from tests.test_body_adapter import Clock
        from services.body.adapter import BodyAdapter
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "body", "battery.json")
            cfg = {"battery": {"critical_v": 6.6, "learn_path": path}}
            body = BodyAdapter(self.ex, lambda *m: self.sent.append(m), cfg, wall=Clock(1_762_900_000.0),
                               mono=self.mono)
            for name in ("_readings", "_rested"):
                setattr(body.battery, name, __import__("collections").deque(maxlen=1))
            for k in range(0, 15 * 30):
                self.mono.t = k * 2.0
                body.on_battery(resting(k / 30.0))
            payload = self.sent[-1][1]
            self.assertAlmostEqual(payload["drain_pct_min"]["standing"], 0.5, delta=0.02)
            self.assertGreater(payload["minutes_left"]["standing"], 60)
            again = BodyAdapter(self.ex, lambda *m: None, cfg, wall=Clock(0.0), mono=Clock(0.0))
            self.assertAlmostEqual(again.runtime.standing, 0.5, delta=0.02)

    def test_battery_gone_replaces_the_stale_state_once(self):
        self.body.on_battery(6.5)
        self.assertTrue(self.sent[-1][1]["present"])
        start = self.mono.t
        self.body.on_battery(0.0)                               # one odd reading: nothing yet
        self.body.on_battery(6.5)
        self.assertTrue(self.sent[-1][1]["present"])
        for i in range(5):                                      # 0..20 s of zeros: a brown-out, not gone
            self.mono.t = start + 100 + 5 * i
            self.body.on_battery(0.0)
        self.assertFalse([m for m in self.sent if m[0] == "state/battery" and not m[1]["present"]])
        for i in range(3):                                      # 30 s and more: gone
            self.mono.t = start + 125 + 5 * i
            self.body.on_battery(0.0)
        gone = [m for m in self.sent if m[0] == "state/battery" and not m[1]["present"]]
        self.assertEqual(len(gone), 1)                          # once, retained
        self.assertTrue(gone[0][3])
        for _ in range(5):
            self.body.on_battery(0.0)
        self.assertEqual(len([m for m in self.sent if m[0] == "state/battery" and not m[1]["present"]]), 1)
        self.body.on_battery(7.6)                               # battery back
        self.assertEqual((self.sent[-1][1]["present"], self.sent[-1][1]["level"]), (True, "ok"))

    def test_motion_refused_while_critical(self):
        self.body.on_battery(6.5)
        self.mono.t = 11
        self.body.on_battery(6.5)
        self.body.on_message("cmd/heartbeat", {})
        self.body.on_message("cmd/action", {"id": "a", "name": "forward", "ts": 1_762_900_000.0, "priority": "reflex"})
        self.assertEqual(self.ex.submitted, [])
        reasons = [m[1]["reason"] for m in self.sent if m[0] == "event/rejected"]
        self.assertEqual(reasons, ["battery critical, charge first"])
        self.body.on_message("cmd/stop", {})                    # stop still works
        self.assertEqual(len(self.ex.stops), 2)


class ExecutorIoLockTest(unittest.TestCase):

    def test_frames_hold_the_io_lock(self):
        from unittest import mock
        from tests import fake_board
        fake_board.install()
        from picrawler import Picrawler
        from picrawler.executor import Command, MotionExecutor
        with mock.patch("time.sleep"):
            crawler = Picrawler()
        lock = threading.Lock()
        held = []
        original = crawler.do_step

        def do_step(frame, speed=50):
            held.append(lock.locked())
            return original(frame, speed)

        crawler.do_step = do_step
        ex = MotionExecutor(crawler, io_lock=lock)
        ex.start()
        ex.submit(Command("frame", frame=[[50, 50, -50]] * 4))
        self.assertTrue(ex.wait_idle(2))
        ex.shutdown(sit=False)
        self.assertEqual(held, [True])


if __name__ == "__main__":
    unittest.main()


class ChargerTest(unittest.TestCase):

    def test_forgets_the_charger_when_resting(self):
        monitor = BatteryMonitor()
        for i in range(12):
            monitor.feed(7.83, i * 5, resting=True)
        for i in range(3):
            monitor.feed(7.35, 60 + i * 5, resting=True)
        self.assertAlmostEqual(monitor.voltage, 7.35)

    def test_a_sag_while_walking_is_still_smoothed(self):
        monitor = BatteryMonitor()
        for i in range(12):
            monitor.feed(7.83, i * 5, resting=True)
        for i in range(3):
            monitor.feed(7.0, 60 + i * 5)
        self.assertAlmostEqual(monitor.voltage, 7.83)


class SagGuardTest(unittest.TestCase):

    def feed(self, guard, readings, moving=True, start=0):
        return [guard.feed(v, moving, start + i) for i, v in enumerate(readings)]

    def test_eases_once_and_recovers_slowly(self):
        guard = SagGuard()
        self.assertEqual(self.feed(guard, [7.5, 6.9, 7.4, 6.9, 6.8, 6.9]), [None, None, None, None, "eased", None])
        self.assertEqual(guard.ease, guard.EASED)
        self.feed(guard, [7.5] * 10, start=10)
        self.assertEqual(guard.ease, guard.EASED)
        self.feed(guard, [7.5] * 10, start=20)
        self.assertEqual(guard.ease, 1.0)

    def test_the_morning_it_went_off(self):
        """2027-01-02, readings of the last seconds before the cut."""
        guard = SagGuard()
        found = self.feed(guard, [6.789, 7.047, 6.576, 6.819, 6.792, 6.84])
        self.assertIn("eased", found)
        self.assertNotIn("stop", found)

    def test_sits_down_when_the_pack_collapses_but_not_for_one_reading(self):
        self.assertNotIn("stop", self.feed(SagGuard(), [7.2, 6.3, 7.2, 7.2]))
        self.assertIn("stop", self.feed(SagGuard(), [6.5, 6.5, 6.4]))

    def test_only_while_moving_and_only_with_a_battery(self):
        guard = SagGuard()
        self.assertEqual(self.feed(guard, [6.5] * 5, moving=False) + self.feed(guard, [0.0] * 5) + self.feed(guard, [None] * 5), [None] * 15)
        self.assertEqual(guard.ease, 1.0)


class LowBatteryLimitsTest(unittest.TestCase):

    def setUp(self):
        from tests.test_body_adapter import Clock, FakeExecutor
        from services.body.adapter import BodyAdapter
        self.ex = FakeExecutor()
        self.sent = []
        self.mono = Clock(0.0)
        self.body = BodyAdapter(self.ex, lambda *m: self.sent.append(m), {"battery": {"hold_s": 10}},
                                wall=Clock(1_762_900_000.0), mono=self.mono)
        for name in ("_readings", "_rested"):
            setattr(self.body.battery, name, __import__("collections").deque(maxlen=1))

    def action(self, name, speed):
        self.n = getattr(self, "n", 0) + 1
        self.body.on_message("cmd/action", {"id": "c%d" % self.n, "name": name, "speed": speed,
                                            "ts": 1_762_900_000.0, "priority": "reflex"})

    def test_defaults_raised(self):
        self.assertEqual((self.body.battery.low_v, self.body.battery.critical_v), (7.3, 7.0))

    def test_low_battery_caps_speed_and_refuses_heavy_actions(self):
        self.action("forward", 90)
        self.assertEqual(self.ex.submitted[-1].speed, 90)       # level ok: untouched
        self.body.on_battery(7.2)
        self.mono.t = 11
        self.body.on_battery(7.2)
        self.assertEqual(self.body.battery.level, "low")
        self.action("forward", 90)
        self.assertEqual(self.ex.submitted[-1].speed, 60)
        self.action("dance", 50)
        self.assertEqual(self.ex.submitted[-1].name, "forward")
        reasons = [m[1]["reason"] for m in self.sent if m[0] == "event/rejected"]
        self.assertEqual(reasons, ["battery low, dance needs too much current"])

    def walk(self, *volts):
        from types import SimpleNamespace
        self.body.walker = SimpleNamespace(ease=1.0)
        self.ex.state = SimpleNamespace(status="running", name="forward", priority=0, queue_len=0, command_id=None)
        for v in volts:
            self.mono.t += 1
            self.body.on_sag(v)

    def test_a_sagging_pack_slows_the_walk(self):
        self.walk(6.9, 6.9)
        self.assertEqual(self.body.walker.ease, 0.5)
        self.assertIn("walking slower", self.sent[-1][1]["message"])

    def test_a_collapsing_pack_sits_the_robot_down(self):
        self.walk(6.5, 6.5, 6.4)
        self.assertEqual(self.ex.stops[-1], (2, True))

    def test_a_short_dip_of_the_5_v_slows_the_walk(self):
        self.walk(7.6)
        self.body.on_power(parse_throttled("throttled=0x0"))
        self.assertEqual(self.body.walker.ease, 1.0)
        self.body.on_power(parse_throttled("throttled=0x50000"))      # over again, only its trace is left
        self.assertEqual(self.body.walker.ease, 0.5)

    def test_power_flags_become_state_and_events(self):
        self.body.on_power(parse_throttled("throttled=0x0"))
        self.body.on_power(parse_throttled("throttled=0x10001"))
        topics = [m[0] for m in self.sent]
        self.assertEqual(topics, ["state/power", "state/power", "event/power"])
        self.assertTrue(self.sent[1][3])                        # retained
        self.assertEqual(self.sent[1][1]["events"], 1)


class PowerWatchTest(unittest.TestCase):

    def flags(self, now=False, boot=False, throttled=False):
        return {"under_voltage": now, "throttled": throttled,
                "under_voltage_since_boot": boot or now, "throttled_since_boot": throttled}

    def test_first_reading_reports_state_and_earlier_dips(self):
        w = PowerWatch()
        state, messages = w.feed(self.flags(boot=True), 0)
        self.assertEqual(state["under_voltage_since_boot"], True)
        self.assertEqual(len(messages), 1)
        self.assertIn("since boot", messages[0])
        self.assertEqual(w.feed(self.flags(boot=True), 2), (None, []))

    def test_edges_counted_and_rate_limited(self):
        w = PowerWatch(repeat_s=60)
        w.feed(self.flags(), 0)
        state, messages = w.feed(self.flags(now=True), 2)
        self.assertEqual((state["events"], len(messages)), (1, 1))
        _, messages = w.feed(self.flags(boot=True), 4)          # recovered, but too soon to say so
        self.assertEqual(messages, [])
        state, messages = w.feed(self.flags(now=True), 6)       # second dip: counted, not repeated
        self.assertEqual((state["events"], messages), (2, []))
        w.feed(self.flags(boot=True), 8)
        _, messages = w.feed(self.flags(now=True), 70)
        self.assertEqual(messages, ["under-voltage: supply below 4.63 V (3 times so far)"])

    def test_unreadable_is_ignored(self):
        self.assertEqual(PowerWatch().feed(None, 0), (None, []))

    def test_parse(self):
        flags = parse_throttled("throttled=0x50005")
        self.assertTrue(flags["under_voltage"] and flags["throttled"] and flags["under_voltage_since_boot"])
        self.assertIsNone(parse_throttled("vcgencmd: not found"))
