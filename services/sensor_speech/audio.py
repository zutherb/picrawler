"""Utterance detection on 16 kHz mono 16-bit audio, without extra libraries.

An energy-based voice activity detector with an adaptive noise floor: good
enough to cut utterances out of a USB microphone stream so that whisper only
runs when someone actually speaks.
"""
import array
import io
import math
import wave

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2


def rms(frame):
    samples = array.array("h")
    samples.frombytes(frame)
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def downsample(pcm, factor):
    """Reduce 16-bit mono PCM by an integer factor, averaging each group.

    The average doubles as a simple low-pass filter, enough for speech that
    whisper transcribes. For microphones without 16 kHz (e.g. 48 kHz only).
    """
    if factor == 1:
        return pcm
    samples = array.array("h")
    samples.frombytes(pcm[:len(pcm) - len(pcm) % (2 * factor)])
    out = array.array("h", (sum(samples[i:i + factor]) // factor
                            for i in range(0, len(samples), factor)))
    return out.tobytes()


class HighPass:
    """One-pole high-pass over a stream of 16-bit mono frames (state kept
    between frames). Cheap USB microphones hum below 100 Hz; that hum is
    no speech but raises the noise floor the detector compares against.
    On the robot's mic a 100 Hz cut widened the gap between noise and
    speech from 14 to 17 dB (2026-12-11)."""

    def __init__(self, cutoff_hz=100.0, rate=SAMPLE_RATE):
        self.a = 1.0 / (1.0 + 2 * math.pi * cutoff_hz / rate)
        self._x = 0.0
        self._y = 0.0

    def filter(self, frame):
        samples = array.array("h")
        samples.frombytes(frame)
        a, x_prev, y = self.a, self._x, self._y
        for i, x in enumerate(samples):
            y = a * (y + x - x_prev)
            x_prev = x
            samples[i] = max(-32768, min(32767, int(round(y))))
        self._x, self._y = x_prev, y
        return samples.tobytes()


def fade_edges(pcm, fade_s=0.01, rate=SAMPLE_RATE):
    """Ramp the first and last fade_s of 16-bit mono PCM from and to zero.

    An utterance is cut out of a running stream, so it starts and ends
    mid-wave (a jump from silence to e.g. 2500): played back, that is a
    click at both ends. 10 ms is far shorter than any speech sound.
    """
    samples = array.array("h")
    samples.frombytes(pcm[:len(pcm) - len(pcm) % 2])
    n = min(int(fade_s * rate), len(samples) // 2)
    for i in range(n):
        gain = i / n
        samples[i] = int(samples[i] * gain)
        samples[-1 - i] = int(samples[-1 - i] * gain)
    return samples.tobytes()


def normalize(pcm, peak=0.5, max_gain=32.0):
    """Scale 16-bit mono PCM so its loudest sample is `peak` of full scale,
    amplifying at most `max_gain` times and never attenuating.

    Vosk hears little in quiet input: a USB microphone left at 0 dB capture
    gain gave speech peaks of ~80 RMS; Vosk found the wake word in 0 of 100
    such utterances, 65 at a fixed x15.5 and 88 normalized (2026-12-12).
    """
    samples = array.array("h")
    samples.frombytes(pcm[:len(pcm) - len(pcm) % 2])
    top = max((abs(v) for v in samples), default=0)
    if not top:
        return pcm
    gain = min(max_gain, peak * 32767 / top)
    if gain <= 1.0:
        return pcm
    for i, v in enumerate(samples):
        samples[i] = max(-32768, min(32767, int(v * gain)))
    return samples.tobytes()


def to_wav(pcm, rate=SAMPLE_RATE):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return out.getvalue()


class UtteranceDetector:
    """Feed 30 ms frames; returns the PCM of a finished utterance or None.

    Speech starts when the level stays `ratio` times above the noise floor
    for `start_ms`; it ends after `end_ms` of silence. Utterances with less
    than `min_ms` of voiced audio are dropped, longer than `max_ms` are cut.
    """

    def __init__(self, ratio=2.0, min_level=300.0, start_ms=150, end_ms=700, min_ms=400, max_ms=10000,
                 pre_roll_ms=300):
        self.ratio = ratio
        self.min_level = min_level
        self.start_frames = max(1, start_ms // FRAME_MS)
        self.end_frames = max(1, end_ms // FRAME_MS)
        self.min_frames = max(1, min_ms // FRAME_MS)
        self.max_frames = max(1, max_ms // FRAME_MS)
        self.pre_roll = max(0, pre_roll_ms // FRAME_MS)
        self.noise = None
        self.level = 0.0          # RMS of the last frame
        self._history = []        # recent frames before speech (pre-roll)
        self._voiced_run = 0
        self._silent_run = 0
        self._voiced = 0          # voiced frames in the current utterance
        self._speech = None       # frames of the current utterance

    @property
    def speaking(self):
        return self._speech is not None

    def threshold(self):
        return max(self.min_level, (self.noise or self.min_level) * self.ratio)

    def feed(self, frame):
        level = self.level = rms(frame)
        voiced = level > self.threshold()
        if self._speech is None:
            # learn the noise floor while nobody speaks: follow quiet frames
            # fast, louder ones only slowly (~15 s), so a loud room still
            # adapts but soft speech below the threshold does not lift the
            # floor until no speech is detected at all (a quiet USB mic with
            # ratio 3 found none of 8 "Roboter, steh auf", 2026-12-11)
            alpha = 0.05 if self.noise is None or level < self.noise else 0.002
            self.noise = level if self.noise is None else (1 - alpha) * self.noise + alpha * level
            self._history.append(frame)
            del self._history[:-max(self.pre_roll, self.start_frames)]
            self._voiced_run = self._voiced_run + 1 if voiced else 0
            if self._voiced_run >= self.start_frames:
                self._speech = list(self._history)
                self._silent_run = 0
                self._voiced = self._voiced_run
            return None
        self._speech.append(frame)
        self._silent_run = 0 if voiced else self._silent_run + 1
        self._voiced += 1 if voiced else 0
        if self._silent_run >= self.end_frames or len(self._speech) >= self.max_frames:
            speech, self._speech = self._speech, None
            self._history, self._voiced_run = [], 0
            if self._silent_run >= self.end_frames:
                speech = speech[:len(speech) - self._silent_run + 2]   # keep a little tail
            if self._voiced < self.min_frames:
                return None
            return b"".join(speech)
        return None
