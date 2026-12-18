"""Service and system information/actions for the admin page.

Only units from the configured allow-list can be touched. Restart and power
actions go through systemctl, which asks polkit; Ansible installs a rule that
allows exactly these for the web service user. No sudo, no shell.
"""
import asyncio
import random
import re
import time

from services.common.metrics import CpuSampler, fan_speed, parse_throttled, read_metrics  # noqa: F401 (tests use system.parse_throttled)
from services.display.sysinfo import network_status

from .hardware import probe_local

HARDWARE_CACHE_S = 15             # the camera list takes a second or two

UNIT = re.compile(r"^picrawler-[a-z0-9_-]+(@[a-z0-9_-]+)?\.service$")
ACTIONS = ("restart", "start", "stop")      # what the polkit rule allows the web user
SELF_UNIT = "picrawler-web.service"         # stopping it would lock the admin out


def check_action(unit, action, units):
    if unit not in units:
        raise SystemActionError("unit not allowed")
    if action not in ACTIONS:
        raise SystemActionError("action must be one of %s" % ", ".join(ACTIONS))
    if action == "stop" and unit == SELF_UNIT:
        raise SystemActionError("the web UI cannot stop itself")
    return unit


class SystemActionError(Exception):
    pass


async def _run(*args, timeout=10):
    proc = await asyncio.create_subprocess_exec(
        *args, stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise SystemActionError("%s timed out" % args[0])
    return proc.returncode, out.decode("utf-8", "replace")


def parse_show(text):
    values = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep:
            values[key] = value
    return values


class System:

    def __init__(self, units, thermal_path="/sys/class/thermal/thermal_zone0/temp"):
        bad = [u for u in units if not UNIT.match(u)]
        if bad:
            raise ValueError("not a picrawler unit: %s" % ", ".join(bad))
        self.units = list(units)
        self.thermal_path = thermal_path
        self.cpu = CpuSampler()
        self._hardware = (0.0, None)

    def _check(self, unit):
        if unit not in self.units:
            raise SystemActionError("unit not allowed")
        return unit

    async def services(self):
        result = []
        for unit in self.units:
            _, out = await _run("systemctl", "show", unit,
                                "--property=ActiveState,SubState,ActiveEnterTimestamp,MemoryCurrent")
            values = parse_show(out)
            memory = values.get("MemoryCurrent", "")
            result.append({"unit": unit, "active": values.get("ActiveState", "unknown"),
                           "sub": values.get("SubState", ""), "since": values.get("ActiveEnterTimestamp", ""),
                           "memory": int(memory) if memory.isdigit() else None})
        return result

    async def unit_action(self, unit, action):
        """systemctl restart/start/stop of an allowed unit (polkit rule, no sudo)."""
        code, out = await _run("systemctl", action, check_action(unit, action, self.units), timeout=30)
        if code != 0:
            raise SystemActionError(out.strip() or "%s failed" % action)
        return {"ok": True}

    async def restart(self, unit):
        return await self.unit_action(unit, "restart")

    async def journal(self, unit, lines=100):
        lines = max(10, min(int(lines), 500))
        _, out = await _run("journalctl", "-u", self._check(unit), "-n", str(lines), "--no-pager", "-o", "short-iso")
        return out

    async def follow(self, unit, lines=50):
        """Lines of `journalctl -f` for an allowed unit, until the caller stops iterating."""
        proc = await asyncio.create_subprocess_exec(
            "journalctl", "-u", self._check(unit), "-n", str(lines), "-f", "--no-pager", "-o", "short-iso",
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
        try:
            while True:
                line = await proc.stdout.readline()
                if not line:
                    return
                yield line.decode("utf-8", "replace").rstrip("\n")
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    async def info(self):
        info = {"time": time.time(), **read_metrics(self.cpu), "network": network_status()}
        try:
            with open(self.thermal_path) as f:
                info["cpu_temp_c"] = round(int(f.read().strip()) / 1000, 1)
        except (OSError, ValueError):
            info["cpu_temp_c"] = None
        info["fan"] = fan_speed()
        try:
            _, out = await _run("vcgencmd", "get_throttled", timeout=3)
            info["throttled"] = parse_throttled(out)
        except (OSError, SystemActionError):
            info["throttled"] = None
        try:
            with open("/proc/uptime") as f:
                info["uptime_s"] = int(float(f.read().split()[0]))
        except (OSError, ValueError):
            info["uptime_s"] = None
        return info

    async def hardware(self, fresh=False):
        """Local probes (services/web/hardware.py), cached for HARDWARE_CACHE_S."""
        at, local = self._hardware
        if fresh or local is None or time.monotonic() - at > HARDWARE_CACHE_S:
            local = await probe_local(_run)
            self._hardware = (time.monotonic(), local)
        return local

    async def power(self, action):
        if action not in ("poweroff", "reboot"):
            raise SystemActionError("unknown power action")
        code, out = await _run("systemctl", action, timeout=15)
        if code != 0:
            raise SystemActionError(out.strip() or "%s failed" % action)
        return {"ok": True}


class FakeSystem:
    def __init__(self, units):
        self.units = list(units)
        self.restarted = []
        self.actions = []
        self.stopped = set()
        self.power_actions = []

    async def services(self):
        return [{"unit": u, "active": "inactive", "sub": "dead", "since": "", "memory": None}
                if u in self.stopped else
                {"unit": u, "active": "active", "sub": "running", "since": "fake",
                 "memory": random.randint(20, 90) * 2 ** 20} for u in self.units]

    async def unit_action(self, unit, action):
        check_action(unit, action, self.units)
        self.actions.append((action, unit))
        if action == "restart":
            self.restarted.append(unit)
        if action == "stop":
            self.stopped.add(unit)
        else:
            self.stopped.discard(unit)
        return {"ok": True}

    async def restart(self, unit):
        return await self.unit_action(unit, "restart")

    async def journal(self, unit, lines=100):
        if unit not in self.units:
            raise SystemActionError("unit not allowed")
        return "2026-11-12T08:00:00 fake %s: running\n" % unit

    async def follow(self, unit, lines=50, period_s=1.0):
        if unit not in self.units:
            raise SystemActionError("unit not allowed")
        n = 0
        while True:
            yield "%s fake %s: line %d" % (time.strftime("%Y-%m-%dT%H:%M:%S"), unit, n)
            n += 1
            await asyncio.sleep(period_s)

    async def info(self):
        gib = 2 ** 30
        return {"time": time.time(), "cpu_temp_c": round(45 + random.random() * 8, 1), "uptime_s": 1234,
                "fan": {"rpm": 3100, "percent": 49},
                "cpu_percent": round(15 + random.random() * 30, 1), "load": [0.8, 0.6, 0.5],
                "memory": {"total": 8 * gib, "used": int(1.9 * gib), "percent": 23.8},
                "disk": {"total": 32 * gib, "used": 9 * gib, "percent": 28.1},
                "network": {"mode": "client", "connection": "Home", "clients": 0, "ip": None},
                "throttled": {"raw": "0x0", "under_voltage": False, "throttled": False,
                              "under_voltage_since_boot": False, "throttled_since_boot": False}}

    async def hardware(self, fresh=False):
        # one TPU on PCIe, as with the HatDrive's single lane
        return {"i2c_bus": True, "tpu_pci": 1, "tpu_devices": ["apex_0"], "cameras": ["ov5647"],
                "bluetooth": ["hci0"], "audio": {"playback": ["bcm2835 Headphones"], "capture": ["USB PnP Sound Device"]}}

    async def power(self, action):
        if action not in ("poweroff", "reboot"):
            raise SystemActionError("unknown power action")
        self.power_actions.append(action)
        return {"ok": True}
