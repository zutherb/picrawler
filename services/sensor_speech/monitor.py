"""Microphone health: level meter, stall watchdog, utterance archive.

No hardware or MQTT here, so the tests need neither.

LevelMeter sums up the per-frame RMS over a window (default 1 s) for
sensor/speech/level, in dBFS (0 = full scale, silence about -90).

StallWatchdog: a cheap USB microphone can stop delivering samples while the
ALSA stream still reads RUNNING; PyAudio's blocking read then waits forever
and the service looks healthy. The watchdog only counts time spent waiting
in read(), not in speech recognition.

UtteranceArchive keeps the WAV that the recognizer got plus a JSON sidecar
(text, levels), for tuning the VAD and training recognizers. Off unless
record_dir is set: it records everyone in the room, not only commands.
The web UI's Speech page adds a <name>.label.json per utterance
(services/web/utterances.py); pruning removes it with the recording.
"""
import json
import math
import os
import shutil
import threading
import time

FULL_SCALE = 32768.0
# The web UI (its user is in the service user's group) lists, labels and
# deletes utterances: group read/write, setgid so new files keep the group.
DIR_MODE = 0o2770
FILE_MODE = 0o660
FLOOR_DB = -96.0


def dbfs(level):
    """RMS of 16-bit samples -> dBFS, rounded to 0.1, never below FLOOR_DB."""
    if level <= 0:
        return FLOOR_DB
    return round(max(FLOOR_DB, 20 * math.log10(level / FULL_SCALE)), 1)


class LevelMeter:
    """feed(level) per frame; returns a summary every period_s, else None."""

    def __init__(self, period_s=1.0, clock=time.monotonic):
        self.period_s = period_s
        self.clock = clock
        self._start = None
        self._power = 0.0
        self._peak = 0.0
        self._frames = 0

    def feed(self, level, noise=None, threshold=None, speaking=False, muted=False):
        now = self.clock()
        if self._start is None:
            self._start = now
        self._power += level * level
        self._peak = max(self._peak, level)
        self._frames += 1
        if now - self._start < self.period_s:
            return None
        summary = {"rms_db": dbfs(math.sqrt(self._power / self._frames)), "peak_db": dbfs(self._peak),
                   "noise_db": None if noise is None else dbfs(noise),
                   "threshold_db": None if threshold is None else dbfs(threshold),
                   "speaking": bool(speaking), "muted": bool(muted), "frames": self._frames}
        self._start, self._power, self._peak, self._frames = now, 0.0, 0.0, 0
        return summary


class StallWatchdog:
    """Calls on_stall() once a single read() has been waiting stall_s seconds.

    Wrap each microphone read in `with watchdog.reading():`.
    """

    def __init__(self, stall_s, on_stall, clock=time.monotonic):
        self.stall_s = stall_s
        self.on_stall = on_stall
        self.clock = clock
        self._since = None
        self._fired = False
        self._lock = threading.Lock()

    def reading(self):
        return _Reading(self)

    def check(self):
        """True (and on_stall called once) if the current read is stuck."""
        with self._lock:
            since = self._since
            if since is None or self._fired or self.clock() - since < self.stall_s:
                return False
            self._fired = True
        self.on_stall(self.clock() - since)
        return True

    def run(self, stopping, interval_s=1.0):
        while not stopping.wait(interval_s):
            self.check()


class _Reading:

    def __init__(self, watchdog):
        self.watchdog = watchdog

    def __enter__(self):
        with self.watchdog._lock:
            self.watchdog._since = self.watchdog.clock()

    def __exit__(self, *exc):
        with self.watchdog._lock:
            self.watchdog._since = None


class UtteranceArchive:
    """<root>/<YYYY-MM-DD>/<HHMMSS-mmm>.wav + .json, pruned by age and size.

    Write errors are reported and swallowed: a full disk must not stop the
    robot from hearing.
    """

    def __init__(self, root, keep_days=30, max_mb=2048, prune_every_s=3600.0, wall=time.time,
                 clock=time.monotonic):
        self.root = root
        self.keep_days = keep_days
        self.max_bytes = int(max_mb * 1024 * 1024)
        self.prune_every_s = prune_every_s
        self.wall = wall
        self.clock = clock
        self._last_prune = None

    def save(self, wav, meta, extra=None):
        """Write one utterance; returns the WAV path or None on error.
        extra: {microphone: wav} of every microphone, kept as
        <base>.<microphone>.wav next to the chosen one (<base>.wav)."""
        ts = meta.get("ts") or self.wall()
        local = time.localtime(ts)
        day = os.path.join(self.root, time.strftime("%Y-%m-%d", local))
        base = os.path.join(day, "%s-%03d" % (time.strftime("%H%M%S", local), int(ts * 1000) % 1000))
        try:
            for folder in (self.root, day):
                if not os.path.isdir(folder):
                    os.makedirs(folder, exist_ok=True)
                    os.chmod(folder, DIR_MODE)     # explicit: the umask would drop the group bits
            # JSON first, WAV last, each via a temporary name: a crash or
            # power loss mid-write leaves no empty .wav in the Speech page
            files = [(base + ".json", json.dumps(meta, ensure_ascii=False, sort_keys=True).encode("utf-8"))]
            files += [("%s.%s.wav" % (base, name), data) for name, data in sorted((extra or {}).items())]
            for path, data in files + [(base + ".wav", wav)]:
                tmp = path + ".part"
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE_MODE)
                with os.fdopen(fd, "wb") as fh:
                    os.fchmod(fh.fileno(), FILE_MODE)
                    fh.write(data)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, path)
        except OSError as e:
            print("sensor-speech: cannot archive utterance: %s" % e)
            return None
        self.maybe_prune()
        return base + ".wav"

    def maybe_prune(self):
        now = self.clock()
        if self._last_prune is not None and now - self._last_prune < self.prune_every_s:
            return
        self._last_prune = now
        try:
            self.prune()
        except OSError as e:
            print("sensor-speech: cannot prune %s: %s" % (self.root, e))

    def prune(self):
        """Drop day folders older than keep_days, then the oldest files over max_bytes."""
        if not os.path.isdir(self.root):
            return
        cutoff = time.strftime("%Y-%m-%d", time.localtime(self.wall() - self.keep_days * 86400))
        days = sorted(d for d in os.listdir(self.root) if os.path.isdir(os.path.join(self.root, d)))
        for d in days:
            if d < cutoff:
                shutil.rmtree(os.path.join(self.root, d), ignore_errors=True)
        files = []
        for d in sorted(os.listdir(self.root)):
            folder = os.path.join(self.root, d)
            if os.path.isdir(folder):
                files += [os.path.join(folder, f) for f in sorted(os.listdir(folder))]
        total = sum(os.path.getsize(f) for f in files)
        for f in files:                  # names sort by time: oldest first
            if total <= self.max_bytes:
                break
            total -= os.path.getsize(f)
            os.remove(f)
        for d in os.listdir(self.root):
            folder = os.path.join(self.root, d)
            if os.path.isdir(folder) and not os.listdir(folder):
                os.rmdir(folder)
