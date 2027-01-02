"""picrawler battery-log: record what the battery and the Pi do, for a later analysis.

One CSV row per interval with
  - the raw pack voltage (Fusion HAT+ sysfs, unsmoothed, so the sag while
    walking shows) and every other numeric attribute of its power_supply
    device (whatever the driver offers: current, capacity, charge state);
  - the body's smoothed voltage, percent and level (state/battery);
  - what the pack delivers (sensor/current/reading, INA226): mean and peak
    current, watts, and the charge counted since that service started;
  - what the legs do (state/motion status + action) and the gait (state/gait);
  - the Pi 5's own draw from its PMIC (vcgencmd pmic_read_adc: sum of the
    rails it measures, so the SoC, RAM, USB/PCIe parts on the board, not the
    servos or the HAT), its 5 V input, throttling flags, CPU temperature, load.

--poweroff-below V shuts the Pi down when the resting pack voltage (legs idle
for rest_s) stayed below V for hold_s: an idle discharge test cannot run the
cells flat while nobody watches. It needs passwordless sudo (picrawler user).

With --dir it runs for good (picrawler-battery-log.service): one file per
day, battery-YYYYMMDD.csv, continued after a restart, the oldest deleted
after --keep-days. Rows reach the disk every SYNC_S, so a flat battery costs
at most the last seconds.

The parsing and the guard are pure so tests need neither a Pi nor a broker.
"""
import contextlib
import csv
import os
import re
import subprocess
import threading
import time

POWER_SUPPLY = "/sys/class/power_supply/fusion-hat"
FIXED = ("t", "time", "v_raw", "v_body", "percent", "level", "motion", "action", "gait",
         "pi_w", "ext5v_v", "throttled", "cpu_c", "load1", "pack_a", "pack_a_max", "pack_w", "pack_v", "out_mah", "in_mah")
CURRENT_TOPIC, CURRENT_FRESH_S = "sensor/current/reading", 3.0
SYNC_S = 10.0
DAY_FILE = re.compile(r"battery-(\d{8})\.csv")
PMIC = re.compile(r"(\S+)_([AV]) (?:current|volt)\(\d+\)=([-\d.]+)[AV]")


def parse_pmic(text):
    """vcgencmd pmic_read_adc -> (watts of the rails with both current and voltage, EXT5V volts)."""
    amps, volts = {}, {}
    for name, kind, value in PMIC.findall(text or ""):
        (amps if kind == "A" else volts)[name] = float(value)
    rails = sorted(set(amps) & set(volts))
    watts = round(sum(amps[r] * volts[r] for r in rails), 3) if rails else None
    return watts, volts.get("EXT5V")


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def supply_values(attrs):
    """Raw power_supply attributes {name: text} -> {ps_name: number}, voltages/currents in V/A."""
    out = {}
    for name, text in sorted(attrs.items()):
        value = number(text)
        if value is None:
            continue
        if name.endswith(("_now", "_avg", "_min", "_max", "_design")) and name.startswith(("voltage", "current")):
            # microvolts/-amps by the power_supply convention; millivolts in early Fusion drivers
            value = value / 1e6 if abs(value) > 100000 else value / 1000
        out["ps_" + name] = round(value, 4)
    return out


class Table:
    """The CSV file being written: `path`, or one per day in `folder`."""

    def __init__(self, columns, path=None, folder=None, keep_days=14):
        self.columns, self.path, self.folder, self.keep_days = columns, path, folder, keep_days
        self._file = self._writer = self._synced = None

    def write(self, r, now, mono):
        path = os.path.join(self.folder, time.strftime("battery-%Y%m%d.csv", time.localtime(now))) if self.folder \
            else self.path
        if self._file is None or path != self.path:
            self.close()
            self._open(path)
            if self.folder:
                self._drop_old(now)
        self._writer.writerow(r)
        self._file.flush()
        if self._synced is None or mono - self._synced >= SYNC_S:
            os.fsync(self._file.fileno())
            self._synced = mono

    def _open(self, path):
        columns = None
        if self.folder and os.path.exists(path):        # after a restart: go on with the columns it has
            with open(path, newline="") as f:
                columns = next(csv.reader(f), None)
        if columns and set(self.columns) - set(columns):      # an update brought new ones
            columns = self._widen(path, columns)
        self.path, self._file = path, open(path, "a" if columns else "w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=columns or self.columns, extrasaction="ignore")
        if not columns:
            self._writer.writeheader()

    def _widen(self, path, columns):
        """Rewrite the day's file with the new columns behind the old ones, empty in the rows it has."""
        columns = columns + [c for c in self.columns if c not in columns]
        with open(path, newline="") as old, open(path + ".new", "w", newline="") as new:
            rows = csv.reader(old)
            next(rows)
            out = csv.writer(new)
            out.writerow(columns)
            for r in rows:
                out.writerow(r + [""] * (len(columns) - len(r)))
            new.flush()
            os.fsync(new.fileno())
        os.replace(path + ".new", path)
        return columns

    def _drop_old(self, now):
        oldest = time.strftime("%Y%m%d", time.localtime(now - self.keep_days * 86400))
        for name in os.listdir(self.folder):
            m = DAY_FILE.fullmatch(name)
            if m and m.group(1) < oldest:
                os.remove(os.path.join(self.folder, name))

    def close(self):
        if self._file is not None:
            self._file.flush()
            os.fsync(self._file.fileno())
            self._file.close()
            self._file = None


class LowGuard:
    """True once the resting voltage stayed below `below_v` for `hold_s`.

    Resting: the legs were idle for `rest_s`, so a sag while walking never
    counts. Anything else (moving, a reading above, no reading) starts over."""

    def __init__(self, below_v, hold_s=60.0, rest_s=10.0):
        self.below_v, self.hold_s, self.rest_s = below_v, hold_s, rest_s
        self._idle_since = None
        self._low_since = None

    def feed(self, volts, idle, now):
        if not idle:
            self._idle_since = self._low_since = None
            return False
        if self._idle_since is None:
            self._idle_since = now
        if volts is None or volts >= self.below_v or now - self._idle_since < self.rest_s:
            self._low_since = None
            return False
        if self._low_since is None:
            self._low_since = now
        return now - self._low_since >= self.hold_s


def row(now, raw_v, battery, motion, gait, pmic, throttled, cpu_c, load1, supply, current=None):
    battery, motion = battery or {}, motion or {}
    pi_w, ext5v = pmic
    out = {"t": round(now, 2), "time": time.strftime("%H:%M:%S", time.localtime(now)), "v_raw": raw_v,
           "v_body": battery.get("voltage") if battery.get("present", True) else None,
           "percent": battery.get("percent"), "level": battery.get("level"),
           "motion": motion.get("status"), "action": motion.get("name") if motion.get("status") == "running" else "",
           "gait": gait, "pi_w": pi_w, "ext5v_v": ext5v, "throttled": throttled, "cpu_c": cpu_c, "load1": load1}
    if current and now - current.get("ts", 0) <= CURRENT_FRESH_S:
        out.update(pack_a=current.get("a"), pack_a_max=current.get("a_max"), pack_w=current.get("w"),
                   pack_v=current.get("v"), out_mah=current.get("out_mah"), in_mah=current.get("in_mah"))
    out.update(supply)
    return out


def summary(r):
    def fmt(key, pattern):
        return pattern % r[key] if r.get(key) is not None else "-"
    state = r.get("action") or r.get("motion") or "-"
    return "%s  pack %s (body %s, %s %%)%s  pi %s  %s  gait %s  cpu %s" % (
        r["time"], fmt("v_raw", "%.2f V"), fmt("v_body", "%.2f V"), r.get("percent", "-"),
        "" if r.get("pack_a") is None else "  %.2f A" % r["pack_a"],
        fmt("pi_w", "%.1f W"), state, r.get("gait") or "-", fmt("cpu_c", "%.0f C"))


# --- the Pi side -------------------------------------------------------------------------------

def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def read_supply(path=POWER_SUPPLY):
    if not os.path.isdir(path):
        return {}
    attrs = {}
    for name in os.listdir(path):
        full = os.path.join(path, name)
        if os.path.isfile(full) and name != "uevent":
            text = _read(full)
            if text is not None:
                attrs[name] = text
    return supply_values(attrs)


def _vcgencmd(*args):
    try:
        return subprocess.run(("vcgencmd",) + args, capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def read_pmic():
    return parse_pmic(_vcgencmd("pmic_read_adc"))


def read_throttled():
    m = re.search(r"0x[0-9a-fA-F]+", _vcgencmd("get_throttled"))
    return m.group(0) if m else None


def read_cpu_c():
    value = number(_read("/sys/class/thermal/thermal_zone0/temp"))
    return round(value / 1000, 1) if value is not None else None


def read_load1():
    text = _read("/proc/loadavg")
    return number(text.split()[0]) if text else None


def run(session, args):
    """Log until Ctrl-C (or the guard shuts the Pi down)."""
    lock = threading.Lock()
    latest, peaks = {}, []

    def on_message(suffix, payload, retain):
        if suffix == CURRENT_TOPIC:
            with lock:                        # several a row: none of their peaks gets lost
                peaks.append(payload.get("a_max") or 0.0)
                latest[suffix] = payload
        elif suffix in ("state/battery", "state/motion", "state/gait"):
            with lock:
                latest[suffix] = payload

    session.handlers.append(on_message)
    session.start(subscribe=("state/battery", "state/motion", "state/gait", CURRENT_TOPIC))
    guard = LowGuard(args.poweroff_below, args.hold) if args.poweroff_below else None
    path = args.out or time.strftime(os.path.expanduser("~/battery-%Y%m%d-%H%M%S.csv"))
    first = read_supply()
    columns = list(FIXED) + sorted(first)
    print("battery-log: writing %s every %.1f s (Ctrl-C to stop)%s" % (
        args.dir or path, args.interval,
        ", power off below %.2f V at rest" % args.poweroff_below if guard else ""), flush=True)
    if not first:
        print("battery-log: no %s, pack voltage only from the body (smoothed)" % POWER_SUPPLY, flush=True)
    every_print = max(1, round(args.print_every / args.interval))
    n = 0
    table = Table(columns, path, args.dir, args.keep_days)
    with contextlib.closing(table):
        try:
            next_t = time.monotonic()
            while True:
                supply = read_supply()
                with lock:
                    battery = latest.get("state/battery")
                    motion = latest.get("state/motion")
                    gait = (latest.get("state/gait") or {}).get("gait")
                    current = latest.get(CURRENT_TOPIC)
                    if current and peaks:
                        current = dict(current, a_max=max(peaks))
                    del peaks[:]
                raw_v = supply.get("ps_voltage_now")
                r = row(time.time(), raw_v, battery, motion, gait, read_pmic(),
                        read_throttled(), read_cpu_c(), read_load1(), supply, current)
                table.write(r, r["t"], time.monotonic())
                if n % every_print == 0:
                    print(summary(r), flush=True)
                n += 1
                if guard is not None:
                    idle = (motion or {}).get("status") in ("idle", "offline", "error", None)
                    volts = raw_v if raw_v is not None else r["v_body"]
                    if guard.feed(volts, idle, time.monotonic()):
                        print("battery-log: %.2f V at rest for %.0f s, powering off" % (volts, args.hold),
                              flush=True)
                        table.close()
                        subprocess.run(["sudo", "-n", "systemctl", "poweroff"])
                        return
                next_t += args.interval
                time.sleep(max(0.0, next_t - time.monotonic()))
        except KeyboardInterrupt:
            pass
    print("battery-log: %d rows in %s" % (n, table.path))
