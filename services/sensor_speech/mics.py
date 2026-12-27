"""Several microphones for one speech sensor: record all, keep the best.

The microphones (e.g. the USB microphone and the Fusion HAT+'s MEMS
microphone) have their own clocks, so they are not combined sample by
sample. Instead:

- MicSet reads each of them in a thread of its own, also the first one,
  which paces the loop: the sound card's buffer holds a quarter of a second,
  and the loop stands still for longer while an utterance is recognized. The
  others' frames are taken one per paced frame (a backlog from clock drift
  is dropped, a gap is filled with silence).
- MultiDetector cuts one utterance for all of them at once: speech starts
  and ends by the loudest microphone relative to its own noise floor, so
  the same time window is transcribed from every microphone.
- pick() chooses the transcript: the recognizer's word confidence first,
  the signal-to-noise ratio second; a forced microphone ("mode") wins.

MultiDetector and pick() are pure; tests feed them frames and candidates.
"""
import collections
import math
import re
import threading

from .audio import FRAME_BYTES, FRAME_MS, rms
from .monitor import dbfs

NAME = re.compile(r"^[a-z0-9_-]{1,16}$")
QUEUE_FRAMES = 300         # 9 s of audio kept while the loop is busy
CONF_TIE = 0.05            # confidences closer than this count as equal: SNR decides


class _Floor:
    """Noise floor of one microphone, learned like UtteranceDetector's."""

    def __init__(self):
        self.noise = None
        self.level = 0.0

    def follow(self, level):
        alpha = 0.05 if self.noise is None or level < self.noise else 0.002
        self.noise = level if self.noise is None else (1 - alpha) * self.noise + alpha * level


class MultiDetector:
    """feed({mic: frame}) per 30 ms; returns {mic: pcm} for a finished
    utterance, else None. With one microphone it cuts exactly like
    audio.UtteranceDetector (same parameters, same rules)."""

    def __init__(self, names, ratio=2.0, min_level=300.0, start_ms=150, end_ms=700, min_ms=400, max_ms=10000,
                 pre_roll_ms=300):
        self.names = list(names)
        self.ratio = ratio
        self.min_level = min_level
        self.start_frames = max(1, start_ms // FRAME_MS)
        self.end_frames = max(1, end_ms // FRAME_MS)
        self.min_frames = max(1, min_ms // FRAME_MS)
        self.max_frames = max(1, max_ms // FRAME_MS)
        self.pre_roll = max(0, pre_roll_ms // FRAME_MS)
        self.floors = {n: _Floor() for n in self.names}
        self._history = []
        self._voiced_run = 0
        self._silent_run = 0
        self._voiced = 0
        self._speech = None
        self._power = {}          # mic -> (sum of squares, frames) of the voiced frames
        self.last_snr = {}        # mic -> SNR in dB of the last utterance

    @property
    def speaking(self):
        return self._speech is not None

    def threshold(self, name):
        floor = self.floors[name]
        return max(self.min_level, (floor.noise or self.min_level) * self.ratio)

    def feed(self, frames):
        voiced_by = []
        for name in self.names:
            level = self.floors[name].level = rms(frames[name])
            if level > self.threshold(name):
                voiced_by.append(name)
        voiced = bool(voiced_by)
        if self._speech is None:
            for name in self.names:
                self.floors[name].follow(self.floors[name].level)
            self._history.append(frames)
            del self._history[:-max(self.pre_roll, self.start_frames)]
            self._voiced_run = self._voiced_run + 1 if voiced else 0
            if self._voiced_run >= self.start_frames:
                self._speech = list(self._history)
                self._silent_run = 0
                self._voiced = self._voiced_run
                self._power = {n: (0.0, 0) for n in self.names}
            return None
        self._speech.append(frames)
        self._silent_run = 0 if voiced else self._silent_run + 1
        self._voiced += 1 if voiced else 0
        if voiced:
            for name in self.names:
                power, count = self._power[name]
                self._power[name] = (power + self.floors[name].level ** 2, count + 1)
        if self._silent_run >= self.end_frames or len(self._speech) >= self.max_frames:
            speech, self._speech = self._speech, None
            self._history, self._voiced_run = [], 0
            if self._silent_run >= self.end_frames:
                speech = speech[:len(speech) - self._silent_run + 2]
            if self._voiced < self.min_frames:
                return None
            self.last_snr = {}
            for name in self.names:
                power, count = self._power[name]
                speech_level = math.sqrt(power / count) if count else 0.0
                self.last_snr[name] = round(dbfs(speech_level) - dbfs(self.floors[name].noise or 1.0), 1)
            return {name: b"".join(f[name] for f in speech) for name in self.names}
        return None


Candidate = collections.namedtuple("Candidate", "mic text conf snr_db")


def norm(text):
    return " ".join(re.findall(r"[\w']+", (text or "").lower()))


def pick(candidates, mode="auto"):
    """(chosen Candidate, agree) from one Candidate per microphone.

    mode "auto": a transcript beats silence; then the higher word confidence
    (Vosk), within CONF_TIE the higher SNR; without confidences (whisper)
    the SNR alone. mode = a microphone's name: that one, whatever it heard.
    agree: every microphone that heard something heard the same words."""
    if not candidates:
        return None, False
    heard = [c for c in candidates if norm(c.text)]
    agree = len(heard) >= 2 and len({norm(c.text) for c in heard}) == 1
    forced = [c for c in candidates if c.mic == mode]
    if forced:
        return forced[0], agree
    pool = heard or list(candidates)

    def snr(c):
        return c.snr_db if c.snr_db is not None else -1e9

    best = pool[0]
    for c in pool[1:]:
        if c.conf is not None and best.conf is not None and abs(c.conf - best.conf) > CONF_TIE:
            if c.conf > best.conf:
                best = c
        elif snr(c) > snr(best):
            best = c
    return best, agree


def choose_input(inputs, wanted, taken=(), usb=()):
    """(index, name) of the input device to open, (None, None) without one.

    inputs: [(index, name)] as PortAudio lists them. Without a wanted name a
    USB microphone (its ALSA card in `usb`) goes before the others: the sound
    card of a HAT is listed first and stays there when the HAT is not plugged
    in (its overlay loads anyway), and then it records nothing but silence.
    """
    free = [(i, name) for i, name in inputs if i not in taken and wanted.lower() in name.lower()]
    if not wanted:
        for i, name in free:
            card = re.search(r"\(hw:(\d+),", name)
            if card and int(card.group(1)) in usb:
                return i, name
    return free[0] if free else (None, None)


class MicSet:
    """Opens the configured microphones: [{name, device}] (device: substring
    of the input device's name, empty = the first input device not taken).
    Specific names are matched first. The first microphone that opens paces
    read(); one that fails to open is left out (reported in `missing`)."""

    def __init__(self, configured, opener, backlog=10):     # two blocks of 4 frames and some drift
        self.mics = {}            # name -> microphone object (read(), close(), name)
        self.missing = {}         # name -> reason
        self.order = []
        taken = set()
        specific = [m for m in configured if m.get("device")]
        generic = [m for m in configured if not m.get("device")]
        opened = {}
        for m in specific + generic:
            try:
                mic = opener(m.get("device", ""), taken)
            except Exception as e:  # a missing second microphone must not stop the first
                self.missing[m["name"]] = str(e)
                continue
            taken.add(getattr(mic, "index", None))
            opened[m["name"]] = mic
        for m in configured:            # keep the configured order: the first one paces
            if m["name"] in opened:
                self.order.append(m["name"])
                self.mics[m["name"]] = opened[m["name"]]
        if not self.order:
            raise RuntimeError("no microphone could be opened: %s" % "; ".join(
                "%s: %s" % kv for kv in self.missing.items()))
        self.backlog = backlog
        self._queues = {n: collections.deque(maxlen=QUEUE_FRAMES) for n in self.order}
        self._stalled = {n: False for n in self.order}
        self._stop = threading.Event()
        self._arrived = threading.Semaphore(0)      # frames of the pacing microphone
        for name in self.order:
            threading.Thread(target=self._pump, args=(name,), name="mic-%s" % name, daemon=True).start()

    @property
    def name(self):
        return ", ".join("%s (%s)" % (n, getattr(self.mics[n], "name", n)) for n in self.order)

    def _pump(self, name):
        mic = self.mics[name]
        while not self._stop.is_set():
            try:
                self._queues[name].append(mic.read())
                self._stalled[name] = False
                if name == self.order[0]:
                    self._arrived.release()
            except Exception as e:
                if not self._stalled[name]:
                    print("sensor-speech: microphone %s stopped: %s" % (name, e), flush=True)
                self._stalled[name] = True
                self._stop.wait(1.0)

    def read(self, stopping=None):
        """{name: frame}; blocks on the first microphone only. None once `stopping` is set and
        nothing comes: systemd ends arecord together with the service."""
        pace = self._queues[self.order[0]]
        while True:
            while not self._arrived.acquire(timeout=0.5):
                if stopping is not None and stopping.is_set():
                    return None
            try:
                frames = {self.order[0]: pace.popleft()}
                break
            except IndexError:            # the queue was full and dropped it
                continue
        waiting = len(pace)               # still to come after a pause: the others wait as well
        for name in self.order[1:]:
            q = self._queues[name]
            while len(q) > waiting + self.backlog:          # the other clock ran ahead
                q.popleft()
            frames[name] = q.popleft() if q else bytes(FRAME_BYTES)
        return frames

    def status(self):
        out = {n: {"device": getattr(self.mics[n], "name", n), "ok": not self._stalled.get(n, False)}
               for n in self.order}
        out.update({n: {"device": None, "ok": False, "error": reason} for n, reason in self.missing.items()})
        return out

    def close(self):
        self._stop.set()
        for mic in self.mics.values():
            try:
                mic.close()
            except Exception:
                pass


def configured_microphones(s):
    """[sensor] microphones = [{name, device}], or the one device_name."""
    mics = s.get("microphones")
    if not mics:
        return [{"name": "mic", "device": s.get("device_name", "")}]
    out = []
    for m in mics:
        name = str(m.get("name", "")).lower()
        if not NAME.match(name) or any(o["name"] == name for o in out):
            raise ValueError("microphone names must be unique, a-z 0-9 _ - (got %r)" % m.get("name"))
        out.append({"name": name, "device": str(m.get("device", ""))})
    return out
