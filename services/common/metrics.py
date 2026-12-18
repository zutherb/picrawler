"""Light system metrics straight from /proc, for the admin page and the OLED.

No Prometheus on the Pi: it would cost RAM and SD card writes for one robot.
For history, run node_exporter here and Prometheus/Grafana elsewhere.
"""
import os
import re
import shutil


def parse_throttled(text):
    """vcgencmd get_throttled -> flags (bits per Raspberry Pi docs), None if unreadable.

    under_voltage: the supply is below about 4.63 V right now (bit 0);
    throttled: the CPU is throttled now (bit 2); *_since_boot: it happened
    at least once since the Pi started (bits 16 and 18).
    """
    m = re.search(r"throttled=(0x[0-9a-fA-F]+)", text or "")
    if not m:
        return None
    value = int(m.group(1), 16)
    return {
        "raw": m.group(1),
        "under_voltage": bool(value & 0x1),
        "throttled": bool(value & 0x4),
        "under_voltage_since_boot": bool(value & 0x10000),
        "throttled_since_boot": bool(value & 0x40000),
    }


def parse_meminfo(text):
    values = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            values[key] = int(parts[0]) * 1024       # kB -> bytes
    total = values.get("MemTotal")
    available = values.get("MemAvailable")
    if not total or available is None:
        return None
    return {"total": total, "used": total - available, "percent": round(100 * (total - available) / total, 1)}


def _idle_total(fields):
    values = [int(v) for v in fields[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)   # idle + iowait
    return idle, sum(values[:8])                                # without guest time (already in user)


def parse_cpu_times(text):
    """First line of /proc/stat -> (idle, total) jiffies."""
    fields = text.splitlines()[0].split()
    if fields[0] != "cpu":
        raise ValueError("unexpected /proc/stat format")
    return _idle_total(fields)


def parse_core_times(text):
    """The cpuN lines of /proc/stat -> {N: (idle, total)} jiffies."""
    cores = {}
    for line in text.splitlines()[1:]:
        fields = line.split()
        if fields and fields[0].startswith("cpu") and fields[0][3:].isdigit() and len(fields) > 4:
            cores[int(fields[0][3:])] = _idle_total(fields)
    return cores


def _percent(now, last):
    if last is None or now[1] == last[1]:
        return None
    return round(100 * (1 - (now[0] - last[0]) / (now[1] - last[1])), 1)


class CpuSampler:
    """CPU usage in percent since the previous call; per core in `cores`
    ({N: percent or None}, from the same read)."""

    def __init__(self, stat_path="/proc/stat"):
        self.stat_path = stat_path
        self._last = None
        self._last_cores = {}
        self.cores = {}

    def sample(self):
        try:
            with open(self.stat_path) as f:
                text = f.read()
            now = parse_cpu_times(text)
            cores = parse_core_times(text)
        except (OSError, ValueError, IndexError):
            self.cores = {}
            return None
        last, self._last = self._last, now
        self.cores = {n: _percent(t, self._last_cores.get(n)) for n, t in sorted(cores.items())}
        self._last_cores = cores
        return _percent(now, last)


def read_metrics(cpu, root="/"):
    metrics = {"cpu_percent": cpu.sample()}
    try:
        with open("/proc/meminfo") as f:
            metrics["memory"] = parse_meminfo(f.read())
    except OSError:
        metrics["memory"] = None
    try:
        with open("/proc/loadavg") as f:
            metrics["load"] = [float(v) for v in f.read().split()[:3]]
    except (OSError, ValueError):
        metrics["load"] = None
    try:
        usage = shutil.disk_usage(root)
        metrics["disk"] = {"total": usage.total, "used": usage.used,
                           "percent": round(100 * usage.used / usage.total, 1)}
    except OSError:
        metrics["disk"] = None
    return metrics


# --- temperatures (display and web) ---

HWMON = "/sys/class/hwmon"
TPU_TEMP = "/sys/class/apex/apex_0/temp"     # Coral PCIe driver, millidegrees


def read_text(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def read_number(path, scale=1.0, digits=1):
    text = read_text(path)
    try:
        return round(int(text.strip()) * scale, digits)
    except (AttributeError, ValueError):
        return None


def nvme_temp(root=HWMON):
    """The NVMe's composite temperature in C (temp1 of the hwmon named "nvme"), None without one."""
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return None
    for name in names:
        if (read_text(os.path.join(root, name, "name")) or "").strip() == "nvme":
            return read_number(os.path.join(root, name, "temp1_input"), 0.001)
    return None


def fan_speed(root=HWMON):
    """The case fan from the first hwmon with a fan1_input or pwm1 (pwmfan on a
    Pi 5, Active Cooler): {"rpm": tachometer or None, "percent": PWM duty 0-100
    or None}. None without a fan."""
    try:
        names = sorted(os.listdir(root))
    except OSError:
        return None
    for name in names:
        folder = os.path.join(root, name)
        rpm = read_number(os.path.join(folder, "fan1_input"), 1, 0)
        pwm = read_number(os.path.join(folder, "pwm1"), 1, 0)
        if rpm is None and pwm is None:
            continue
        return {"rpm": int(rpm) if rpm is not None else None,
                "percent": round(100 * pwm / 255) if pwm is not None else None}
    return None
