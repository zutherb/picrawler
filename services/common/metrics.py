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


def parse_cpu_times(text):
    """First line of /proc/stat -> (idle, total) jiffies."""
    fields = text.splitlines()[0].split()
    if fields[0] != "cpu":
        raise ValueError("unexpected /proc/stat format")
    values = [int(v) for v in fields[1:]]
    idle = values[3] + (values[4] if len(values) > 4 else 0)   # idle + iowait
    return idle, sum(values[:8])                                # without guest time (already in user)


class CpuSampler:
    """CPU usage in percent since the previous call."""

    def __init__(self, stat_path="/proc/stat"):
        self.stat_path = stat_path
        self._last = None

    def sample(self):
        try:
            with open(self.stat_path) as f:
                idle, total = parse_cpu_times(f.read())
        except (OSError, ValueError, IndexError):
            return None
        last, self._last = self._last, (idle, total)
        if last is None or total == last[1]:
            return None
        return round(100 * (1 - (idle - last[0]) / (total - last[1])), 1)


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
