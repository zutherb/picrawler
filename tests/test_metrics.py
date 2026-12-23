"""System metrics history for the System page (services/web/metrics.py)."""
import asyncio
import os
import tempfile
import unittest

from services.web.metrics import MetricsHistory, Sampler, fan_speed, nvme_temp, parse_net_dev, parse_swap, throttled_flags

NET_DEV = """Inter-|   Receive                                                |  Transmit
 face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed
    lo: 373935502  533830    0    0    0     0          0         0 373935502  533830    0    0    0     0       0          0
  eth0: 9440184   76155    0 3529    0     0          0     19468 330963717   85186    0    0    0     0       0          0
 wlan0: 5308206   23776    0 3312    0     0          0     18212   177430    1036    0    2    0     0       0          0
"""


class ParseTest(unittest.TestCase):

    def test_net_dev_without_loopback(self):
        self.assertEqual(parse_net_dev(NET_DEV), {"eth0": (9440184, 330963717), "wlan0": (5308206, 177430)})

    def test_swap_and_throttled(self):
        self.assertEqual(parse_swap("SwapTotal:  1024 kB\nSwapFree:  256 kB\n"), 768 * 1024)
        self.assertIsNone(parse_swap("SwapTotal:  0 kB\nSwapFree:  0 kB\n"))
        self.assertEqual(throttled_flags("throttled=0x50005"), (True, True))
        self.assertEqual(throttled_flags("throttled=0x50000"), (False, False))
        self.assertEqual(throttled_flags(""), (None, None))

    def test_nvme_temp_from_the_hwmon_named_nvme(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        for name, sensor, milli in (("hwmon0", "cpu_thermal", "80950"), ("hwmon1", "nvme", "32850")):
            os.makedirs(os.path.join(root.name, name))
            for file, text in (("name", sensor + "\n"), ("temp1_input", milli + "\n")):
                with open(os.path.join(root.name, name, file), "w") as f:
                    f.write(text)
        self.assertEqual(nvme_temp(root.name), 32.9)
        self.assertIsNone(nvme_temp(os.path.join(root.name, "hwmon0")))   # no nvme among the entries
        self.assertIsNone(nvme_temp(os.path.join(root.name, "missing")))

    def test_fan_from_the_first_hwmon_with_a_fan(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        for name, files in (("hwmon0", {"name": "cpu_thermal\n", "temp1_input": "50000\n"}),
                            ("hwmon3", {"name": "pwmfan\n", "fan1_input": "3127\n", "pwm1": "175\n"})):
            os.makedirs(os.path.join(root.name, name))
            for file, text in files.items():
                with open(os.path.join(root.name, name, file), "w") as f:
                    f.write(text)
        self.assertEqual(fan_speed(root.name), {"rpm": 3127, "percent": 69})
        os.remove(os.path.join(root.name, "hwmon3", "fan1_input"))           # no tachometer
        self.assertEqual(fan_speed(root.name), {"rpm": None, "percent": 69})
        self.assertIsNone(fan_speed(os.path.join(root.name, "hwmon0")))     # no fan
        self.assertIsNone(fan_speed(os.path.join(root.name, "missing")))


class FakeRun:
    def __init__(self, journal="", code=0):
        self.calls = []
        self.journal = journal
        self.code = code

    async def __call__(self, *args, timeout=10):
        self.calls.append(args)
        if args[0] == "vcgencmd":
            return 0, "throttled=0x50005\n"
        return self.code, self.journal


class SamplerTest(unittest.IsolatedAsyncioTestCase):

    async def test_sample_takes_facts_and_power_flags(self):
        facts = {"battery": {"present": True, "voltage": 6.04}, "vision": {"status": "online", "fps": 15.0,
                                                                           "inference_ms": 22.2, "tpu_busy": 61.5, "inferences_hz": 29.0}}
        s = await Sampler(FakeRun(), lambda: facts).sample()
        self.assertEqual((s["under_voltage"], s["throttled"]), (True, True))
        self.assertEqual((s["battery_v"], s["vision_fps"], s["inference_ms"]), (6.04, 15.0, 22.2))
        self.assertEqual((s["tpu_busy"], s["inferences_hz"]), (61.5, 29.0))
        for key in ("cpu", "mem", "cpu_temp", "nvme_temp", "fan_pct", "fan_rpm", "net_rx", "wifi_dbm", "disk_sd"):
            self.assertIn(key, s)        # None off the Pi, but always present

    async def test_hailo_numbers_come_from_the_vision_service(self):
        vision = {"status": "online", "accelerator": "Hailo-10H", "tpu_temp": 63.6, "tpu_mem_used": 5, "tpu_mem_total": 7,
                  "tpu_models": [{"name": "yolov8s.hef", "bytes": 3}]}
        s = await Sampler(FakeRun(), lambda: {"vision": vision}).sample()
        self.assertEqual((s["accelerator"], s["tpu_temp"], s["tpu_mem_used"], s["tpu_mem_total"]), ("Hailo-10H", 63.6, 5, 7))
        self.assertEqual(s["tpu_models"], [{"name": "yolov8s.hef", "bytes": 3}])
        s = await Sampler(FakeRun(), lambda: {"vision": dict(vision, status="offline")}).sample()
        self.assertEqual((s["accelerator"], s["tpu_temp"], s["tpu_mem_total"]), (None, None, None))

    async def test_disks_in_percent_and_bytes(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(os.rmdir, tmp)
        s = await Sampler(FakeRun(), nvme=tmp).sample()     # not a mount point: no NVMe
        self.assertGreater(s["disk_sd_total"], s["disk_sd_used"])
        self.assertGreater(s["disk_sd_free"], 0)
        self.assertTrue(0 < s["disk_sd"] < 100)
        for key in ("disk_nvme", "disk_nvme_used", "disk_nvme_total", "disk_nvme_free"):
            self.assertIsNone(s[key])

    async def test_offline_vision_and_missing_battery_are_none(self):
        s = await Sampler(FakeRun(), lambda: {"vision": {"status": "offline", "fps": 15.0}}).sample()
        self.assertIsNone(s["vision_fps"])
        self.assertIsNone(s["battery_v"])

    async def test_microphone_level_and_stall(self):
        levels = [{"rms_db": -60.0, "peak_db": -50.0, "noise_db": -62.0, "threshold_db": -52.5},
                  {"rms_db": -40.0, "peak_db": -20.0, "noise_db": -61.0, "threshold_db": -51.5}]
        asked = []
        facts = {"sensors": {"speech": {"status": "online"}}}
        s = await Sampler(FakeRun(), lambda: facts, mic=lambda sec: asked.append(sec) or levels,
                          mic_window_s=5.0).sample()
        self.assertEqual(asked, [5.0])
        self.assertEqual(s["mic_db"], -43.0)          # energy average, dominated by the loud second
        self.assertEqual((s["mic_peak_db"], s["mic_noise_db"], s["mic_threshold_db"]), (-20.0, -61.0, -51.5))
        self.assertFalse(s["mic_stalled"])
        s = await Sampler(FakeRun(), lambda: facts, mic=lambda sec: []).sample()
        self.assertTrue(s["mic_stalled"])             # online, but no level: microphone hangs
        self.assertIsNone(s["mic_db"])
        s = await Sampler(FakeRun(), lambda: {}, mic=lambda sec: []).sample()
        self.assertFalse(s["mic_stalled"])            # speech sensor not running

    async def test_i2c_errors_from_the_kernel_log(self):
        line = "Dec 04 17:15:31 picrawler kernel: i2c_designware 1f00074000.i2c: controller timed out\n"
        run = FakeRun(journal=line * 3)
        self.assertEqual(await Sampler(run).i2c_errors(30), 3)
        self.assertEqual(run.calls[-1][:4], ("journalctl", "-k", "--since", "-30s"))
        self.assertEqual(await Sampler(FakeRun(code=1)).i2c_errors(30), 0)       # no match
        self.assertIsNone(await Sampler(FakeRun(code=2)).i2c_errors(30))


class StubSampler:
    def __init__(self):
        self.n = 0
        self.i2c_calls = 0

    async def sample(self):
        self.n += 1
        return {"ts": float(self.n), "cpu": 10.0}

    async def i2c_errors(self, since_s):
        self.i2c_calls += 1
        return 7


class HistoryTest(unittest.IsolatedAsyncioTestCase):

    async def test_ring_buffer_since_and_i2c_interval(self):
        pushed = []
        sampler = StubSampler()
        history = MetricsHistory(sampler, period_s=5, keep_s=20, i2c_every_s=30, on_sample=pushed.append)
        for step in range(6):
            await history.step(now=step * 5.0)
        self.assertEqual([s["ts"] for s in history.history()], [3.0, 4.0, 5.0, 6.0])     # 20 s / 5 s = 4
        self.assertEqual([s["ts"] for s in history.history(since=4.0)], [5.0, 6.0])
        self.assertEqual(sampler.i2c_calls, 1)            # at 0 s, next at 30 s
        self.assertEqual(history.history()[-1]["i2c_errors"], 7)
        await history.step(now=30.0)
        self.assertEqual(sampler.i2c_calls, 2)
        self.assertEqual(len(pushed), 7)

    async def test_a_failing_sample_does_not_end_the_loop(self):
        class Broken(StubSampler):
            async def sample(self):
                raise OSError("boom")
        history = MetricsHistory(Broken(), period_s=0.01)
        task = asyncio.ensure_future(history.run())
        await asyncio.sleep(0.05)
        self.assertFalse(task.done())
        task.cancel()


if __name__ == "__main__":
    unittest.main()
