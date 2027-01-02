"""System metrics over time for the System page.

A sample every `period_s` from /proc, /sys, vcgencmd and the robot's own
MQTT facts (battery, vision), kept in memory for `keep_s`. Nothing is
written to disk: after a restart the history starts empty. Pushed to the
browser as SSE event "metrics".

The microphone level comes from sensor/speech/level (1 Hz): the energy
average and the loudest frame of the last period. When the speech sensor
is online but no level arrived, mic_stalled is true (the USB microphone
stopped delivering audio).

Kernel I2C timeouts (Robot HAT not answering, usually low battery) are
counted from the journal every `i2c_every_s`, which is cheaper than
running journalctl on every sample.
"""
import asyncio
import collections
import math
import os
import re
import shutil
import time

from services.common.metrics import (HWMON, TPU_TEMP, CpuSampler, fan_speed, nvme_temp, parse_meminfo,  # noqa: F401
                                     read_number, read_text)
from services.display.sysinfo import parse_wireless

THERMAL = "/sys/class/thermal/thermal_zone0/temp"
CPUFREQ = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"
NVME = "/mnt/picrawler-data"
I2C_TIMEOUT = "controller timed out"


def parse_net_dev(text):
    """/proc/net/dev -> {interface: (rx_bytes, tx_bytes)}, without lo."""
    result = {}
    for line in text.splitlines()[2:]:
        name, sep, rest = line.partition(":")
        fields = rest.split()
        if not sep or len(fields) < 9 or name.strip() == "lo":
            continue
        result[name.strip()] = (int(fields[0]), int(fields[8]))
    return result


def parse_swap(text):
    values = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            values[key] = int(parts[0]) * 1024
    total, free = values.get("SwapTotal"), values.get("SwapFree")
    return None if not total else total - free


def throttled_flags(text):
    m = re.search(r"throttled=(0x[0-9a-fA-F]+)", text or "")
    if not m:
        return None, None
    value = int(m.group(1), 16)
    return bool(value & 0x1), bool(value & 0x4)


def disk(path):
    """{percent, used, total, free} in bytes like df (used/total without the
    root-reserved blocks in free), or None."""
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return None
    if not usage.total:
        return None
    return {"percent": round(100 * usage.used / (usage.used + usage.free), 1), "used": usage.used,
            "total": usage.total, "free": usage.free}


def number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def mic_summary(levels):
    """sensor/speech/level payloads -> {mic_db, mic_peak_db, mic_noise_db, mic_threshold_db}.

    mic_db averages the energy (not the dB values), mic_peak_db is the
    loudest frame; noise and threshold are the latest. All None without levels.
    """
    rms = [v for v in (number(p.get("rms_db")) for p in levels) if v is not None]
    peaks = [v for v in (number(p.get("peak_db")) for p in levels) if v is not None]
    last = levels[-1] if levels else {}
    return {"mic_db": round(10 * math.log10(sum(10 ** (v / 10) for v in rms) / len(rms)), 1) if rms else None,
            "mic_peak_db": max(peaks) if peaks else None,
            "mic_noise_db": number(last.get("noise_db")), "mic_threshold_db": number(last.get("threshold_db"))}


def current_summary(readings):
    """sensor/current/reading payloads -> what the battery delivered: mean, peak, watts, charge counted so far.
    All None without the sensor; below 0 A the battery is being charged."""
    def mean(key):
        values = [v for v in (number(p.get(key)) for p in readings) if v is not None]
        return sum(values) / len(values) if values else None

    amps, watts = mean("a"), mean("w")
    peaks = [v for v in (number(p.get("a_max")) for p in readings) if v is not None]
    return {"battery_a": None if amps is None else round(amps, 2), "battery_a_max": round(max(peaks), 2) if peaks else None,
            "battery_w": None if watts is None else round(watts, 1),
            "battery_out_mah": number(readings[-1].get("out_mah")) if readings else None}


class Sampler:
    """One sample of everything; `run` is an injected async subprocess call."""

    def __init__(self, run, facts=lambda: {}, nvme=NVME, clock=time.monotonic, mic=lambda seconds: [],
                 mic_window_s=5.0, current=lambda seconds: []):
        self.run = run
        self.facts = facts
        self.mic = mic                   # seconds -> recent sensor/speech/level payloads
        self.mic_window_s = mic_window_s
        self.current = current           # seconds -> recent sensor/current/reading payloads
        self.nvme = nvme
        self.clock = clock
        self.cpu = CpuSampler()
        self.cpu.sample()
        self._net = None             # (mono, {iface: (rx, tx)})

    def network(self):
        text = read_text("/proc/net/dev")
        if text is None:
            return None, None
        now, counters = self.clock(), parse_net_dev(text)
        last, self._net = self._net, (now, counters)
        if last is None or now <= last[0]:
            return None, None
        dt = now - last[0]
        rx = sum(max(0, c[0] - last[1].get(i, c)[0]) for i, c in counters.items())
        tx = sum(max(0, c[1] - last[1].get(i, c)[1]) for i, c in counters.items())
        return round(rx / dt), round(tx / dt)

    async def sample(self):
        s = {"ts": time.time(), "cpu": self.cpu.sample()}
        for n, percent in self.cpu.cores.items():         # cpu_core0 .. cpu_core3 on a Pi
            s["cpu_core%d" % n] = percent
        text = read_text("/proc/loadavg")
        try:
            s["load"] = float(text.split()[0])
        except (AttributeError, ValueError, IndexError):
            s["load"] = None
        meminfo = read_text("/proc/meminfo") or ""
        mem = parse_meminfo(meminfo)
        s["mem"] = mem["percent"] if mem else None
        s["mem_used"] = mem["used"] if mem else None
        s["mem_total"] = mem["total"] if mem else None
        s["swap_used"] = parse_swap(meminfo)
        s["cpu_temp"] = read_number(THERMAL, 0.001)
        s["cpu_mhz"] = read_number(CPUFREQ, 0.001, 0)
        s["tpu_temp"] = read_number(TPU_TEMP, 0.001)
        s["nvme_temp"] = nvme_temp()
        fan = fan_speed() or {}
        s["fan_rpm"], s["fan_pct"] = fan.get("rpm"), fan.get("percent")
        for name, path in (("sd", "/"), ("nvme", self.nvme if self.nvme and os.path.ismount(self.nvme) else None)):
            d = disk(path) if path else None
            s["disk_" + name] = d["percent"] if d else None
            for key in ("used", "total", "free"):
                s["disk_%s_%s" % (name, key)] = d[key] if d else None
        s["net_rx"], s["net_tx"] = self.network()
        wifi = parse_wireless(read_text("/proc/net/wireless") or "")
        s["wifi_dbm"] = wifi[2] if wifi else None
        try:
            _, out = await self.run("vcgencmd", "get_throttled", timeout=3)
        except Exception:        # noqa: BLE001 - no vcgencmd (not a Pi) or it hung
            out = ""
        s["under_voltage"], s["throttled"] = throttled_flags(out)
        facts = self.facts() or {}
        battery = facts.get("battery") or {}
        vision = facts.get("vision") or {}
        s["battery_v"] = number(battery.get("voltage")) if battery.get("present") else None
        s.update(current_summary(self.current(self.mic_window_s) or []))
        s["vision_fps"] = number(vision.get("fps")) if vision.get("status") == "online" else None
        online = vision.get("status") == "online"
        s["inference_ms"] = number(vision.get("inference_ms")) if online else None
        s["tpu_busy"] = number(vision.get("tpu_busy")) if online else None
        # a Hailo has no sysfs temperature like the Coral: the vision service asks the card
        s["accelerator"] = vision.get("accelerator") if online else None
        if s["tpu_temp"] is None and online:
            s["tpu_temp"] = number(vision.get("tpu_temp"))
        for key in ("tpu_mem_used", "tpu_mem_total"):
            s[key] = number(vision.get(key)) if online else None
        s["tpu_models"] = vision.get("tpu_models") if online else None
        s["inferences_hz"] = number(vision.get("inferences_hz")) if online else None
        levels = self.mic(self.mic_window_s) or []
        s.update(mic_summary(levels))
        speech = (facts.get("sensors") or {}).get("speech") or {}
        s["mic_stalled"] = speech.get("status") == "online" and not levels
        return s

    async def i2c_errors(self, since_s):
        """The microphone level comes from sensor/speech/level (1 Hz): the energy
average and the loudest frame of the last period. When the speech sensor
is online but no level arrived, mic_stalled is true (the USB microphone
stopped delivering audio).

Kernel I2C timeouts in the last `since_s` seconds, None if unknown."""
        try:
            code, out = await self.run("journalctl", "-k", "--since", "-%ds" % int(since_s), "-q", "--no-pager",
                                       "-g", I2C_TIMEOUT, timeout=10)
        except Exception:        # noqa: BLE001
            return None
        if code not in (0, 1):   # 1: no match
            return None
        return sum(1 for line in out.splitlines() if I2C_TIMEOUT in line)


class MetricsHistory:

    def __init__(self, sampler, period_s=5.0, keep_s=3600.0, i2c_every_s=30.0, on_sample=None):
        self.sampler = sampler
        self.period_s = period_s
        self.i2c_every_s = i2c_every_s
        self.on_sample = on_sample
        self.samples = collections.deque(maxlen=max(2, int(keep_s / period_s)))
        self._i2c = (None, None)     # (mono of last check, count)

    def history(self, since=None):
        return [s for s in self.samples if since is None or s["ts"] > since]

    async def step(self, now=None):
        now = time.monotonic() if now is None else now
        s = await self.sampler.sample()
        last_check, count = self._i2c
        if last_check is None or now - last_check >= self.i2c_every_s:
            count = await self.sampler.i2c_errors(self.i2c_every_s)
            self._i2c = (now, count)
        s["i2c_errors"] = count
        self.samples.append(s)
        if self.on_sample:
            self.on_sample(s)
        return s

    async def run(self):
        while True:
            try:
                await self.step()
            except Exception as e:     # noqa: BLE001 - one bad sample must not end the history
                print("metrics: sample failed: %s" % e, flush=True)
            await asyncio.sleep(self.period_s)


class FakeSampler:
    """Plausible numbers for --fake (no /proc on the development machine)."""

    def __init__(self, facts=lambda: {}):
        import random
        self.random = random.Random(7)
        self.facts = facts
        self.t = 0

    async def sample(self):
        import math
        r, self.t = self.random, self.t + 1
        wave = math.sin(self.t / 12)
        cores = {"cpu_core%d" % n: round(min(100, max(0, 25 + 15 * wave + (30 if n == self.t // 20 % 4 else 0)
                                                     + r.random() * 10 - 5)), 1) for n in range(4)}
        return {**cores, "ts": time.time(), "cpu": round(25 + 15 * wave + r.random() * 10, 1), "load": round(1.2 + wave, 2),
                "mem": round(41 + r.random(), 1), "mem_used": int(3.3 * 2 ** 30), "mem_total": 8 * 2 ** 30, "swap_used": 0,
                "cpu_temp": round(55 + 6 * wave, 1), "cpu_mhz": 2400 if wave > -0.5 else 1500,
                "tpu_temp": round(58 + 3 * wave, 1),
                "nvme_temp": round(38 + 2 * wave, 1), "fan_pct": round(40 + 25 * wave), "fan_rpm": int(2600 + 1600 * wave),
                "disk_sd": 11.0, "disk_sd_used": int(6.2 * 2 ** 30), "disk_sd_total": 58 * 2 ** 30,
                "disk_sd_free": 50 * 2 ** 30, "disk_nvme": 1.7, "disk_nvme_used": int(3.8 * 2 ** 30),
                "disk_nvme_total": 234 * 2 ** 30, "disk_nvme_free": 218 * 2 ** 30,
                "net_rx": int(40000 + 30000 * r.random()), "net_tx": int(900000 + 400000 * r.random()),
                "wifi_dbm": -52 - int(4 * r.random()), "under_voltage": self.t % 60 > 55, "throttled": False,
                "battery_v": round(7.9 - self.t * 0.0005, 2),
                **current_summary([{"a": 0.7 + (1.8 if self.t % 20 > 12 else 0) + 0.2 * r.random(), "a_max": 1.0 + (2.9 if self.t % 20 > 12 else 0),
                                    "w": 5.2 + (13.5 if self.t % 20 > 12 else 0), "out_mah": round(self.t * 2.1, 1)}]), "vision_fps": 15.0,
                "inference_ms": round(22 + r.random(), 1), "tpu_busy": round(48 + 8 * wave + r.random() * 4, 1),
                "accelerator": "Hailo-10H", "tpu_mem_used": int(0.5 * 2 ** 30), "tpu_mem_total": 7 * 2 ** 30,
                "tpu_models": [{"name": "yolov8s.hef", "bytes": 60 * 2 ** 20}, {"name": "scrfd_2.5g.hef", "bytes": 25 * 2 ** 20}],
                "inferences_hz": round(30 + r.random() * 2, 1),
                "mic_db": round(-58 + 4 * r.random() + (14 if self.t % 9 == 0 else 0), 1),
                "mic_peak_db": round(-50 + 6 * r.random() + (30 if self.t % 9 == 0 else 0), 1),
                "mic_noise_db": round(-60 + r.random(), 1), "mic_threshold_db": round(-50.5 + r.random(), 1),
                "mic_stalled": False}

    async def i2c_errors(self, since_s):
        return 0
