"""picrawler memory: RAM per service from systemd's cgroups (real values, no estimates).

For every service unit under /sys/fs/cgroup/system.slice (ours: picrawler-*,
plus mosquitto; --all for every unit):
  current  memory.current, what the unit's processes use right now
  peak     memory.peak, the most since the unit started (kernel >= 5.19)
  anon     memory.stat anon: the process's own memory (heap, Python objects, model
           weights copied into RAM)
  file     memory.stat file: page cache charged to the unit, e.g. a model file
           that is mmap'ed (LiteRT-LM, whisper.cpp) or files it read; the kernel can
           drop it under pressure, so anon is the hard part
  swap     memory.swap.current
plus the system line from /proc/meminfo (used = MemTotal - MemAvailable).
Memory on the Hailo (its own 8 GB LPDDR4) is not host RAM and does not show here.

The parsing is pure so tests need no cgroups.
"""
import os

CGROUP_ROOT = "/sys/fs/cgroup/system.slice"
OURS = ("picrawler", "mosquitto")
MB = 1024 * 1024


def parse_stat(text):
    """memory.stat -> {key: bytes}."""
    out = {}
    for line in (text or "").splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            out[parts[0]] = int(parts[1])
    return out


def parse_meminfo(text):
    """/proc/meminfo -> {key: bytes}."""
    out = {}
    for line in (text or "").splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts and parts[0].isdigit():
            out[key] = int(parts[0]) * (1024 if len(parts) > 1 and parts[1] == "kB" else 1)
    return out


def _int(text):
    text = (text or "").strip()
    return int(text) if text.isdigit() else None


def unit_row(name, files):
    """name, {file: text} of one unit's cgroup dir -> row dict in bytes (None = not available)."""
    stat = parse_stat(files.get("memory.stat"))
    return {"unit": name, "current": _int(files.get("memory.current")), "peak": _int(files.get("memory.peak")),
            "anon": stat.get("anon"), "file": stat.get("file"), "swap": _int(files.get("memory.swap.current"))}


def system_row(meminfo):
    total, avail = meminfo.get("MemTotal"), meminfo.get("MemAvailable")
    used = total - avail if total is not None and avail is not None else None
    swap = (meminfo.get("SwapTotal", 0) - meminfo.get("SwapFree", 0)) if "SwapTotal" in meminfo else None
    return {"total": total, "used": used, "available": avail, "cached": meminfo.get("Cached"), "swap": swap}


def short(unit):
    return unit.replace("picrawler-", "").replace("sensor@", "").replace(".service", "")


def mb(value):
    return "-" if value is None else "%.0f" % (value / MB)


def render(rows, system, csv=False):
    keys = ("current", "peak", "anon", "file", "swap")
    rows = sorted(rows, key=lambda r: -(r["current"] or 0))
    if csv:
        lines = ["unit," + ",".join(k + "_mb" for k in keys)]
        lines += ["%s,%s" % (r["unit"], ",".join("" if r[k] is None else "%.1f" % (r[k] / MB) for k in keys))
                  for r in rows]
        lines.append("system_used,%s" % ("" if system["used"] is None else "%.1f" % (system["used"] / MB)))
        return "\n".join(lines)
    lines = ["%-22s %8s %8s %8s %8s %6s" % ("unit (MB)", "current", "peak", "anon", "file", "swap")]
    for r in rows:
        lines.append("%-22s %8s %8s %8s %8s %6s" % (short(r["unit"])[:22], *(mb(r[k]) for k in keys)))
    total = {k: sum(r[k] or 0 for r in rows) for k in ("current", "anon", "file")}
    lines.append("%-22s %8s %8s %8s %8s" % ("sum of these", mb(total["current"]), "", mb(total["anon"]),
                                            mb(total["file"])))
    lines.append("system: %s MB used of %s MB (%s MB available, %s MB page cache, swap %s MB)" % (
        mb(system["used"]), mb(system["total"]), mb(system["available"]), mb(system["cached"]), mb(system["swap"])))
    return "\n".join(lines)


# --- reading the Pi -----------------------------------------------------------------------------

def _read(path):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def collect(root=CGROUP_ROOT, everything=False):
    rows = []
    for dirpath, dirnames, _ in os.walk(root):
        name = os.path.basename(dirpath)
        if not name.endswith(".service"):
            continue
        dirnames[:] = []
        if not everything and not name.startswith(OURS):
            continue
        files = {f: _read(os.path.join(dirpath, f))
                 for f in ("memory.current", "memory.peak", "memory.stat", "memory.swap.current")}
        if files["memory.current"] is not None:
            rows.append(unit_row(name, files))
    return rows


def run(args):
    rows = collect(everything=args.all)
    if not rows:
        raise SystemExit("picrawler memory: no service cgroups under %s (not on the Pi?)" % CGROUP_ROOT)
    print(render(rows, system_row(parse_meminfo(_read("/proc/meminfo"))), csv=args.csv))
