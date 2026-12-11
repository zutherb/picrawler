"""Speech sensor: USB microphone -> utterances -> text.

    python -m services.sensor_speech --config /etc/picrawler/sensor-speech.toml [--fake]

Publishes sensor/speech/text {"text", "language", "duration_s", "asr_s", "ts"},
sensor/speech/level once a second {"rms_db", "peak_db", "noise_db",
"threshold_db", "speaking", "muted", "frames", "ts"} and a retained
sensor/speech/status. Every utterance is transcribed; the agent decides
whether it was meant for the robot (wake word). While the robot's own voice
is playing (voice/speaking), the microphone is ignored.

If the microphone delivers nothing for stall_s seconds the service exits
with code 3 and systemd restarts it, which reopens the USB device.
With record_dir set, every transcribed utterance is kept as WAV + JSON
(monitor.UtteranceArchive).
"""
import os
import signal
import threading
import time

from services.common import config
from services.common.mqtt import make_bus

from .asr import AsrError, FakeAsr, VoskAsr, WhisperServer, load_words
from .audio import (FRAME_BYTES, FRAME_SAMPLES, SAMPLE_RATE, HighPass, UtteranceDetector, downsample, fade_edges, rms,
                    to_wav)
from .monitor import LevelMeter, StallWatchdog, UtteranceArchive, dbfs

TEXT_TOPIC = "sensor/speech/text"
LEVEL_TOPIC = "sensor/speech/level"
STATUS_TOPIC = "sensor/speech/status"
STALL_EXIT_CODE = 3


class Microphone:
    """16 kHz mono capture via PyAudio (python3-pyaudio from apt).

    Opens the device at 16 kHz, or at a multiple of it (48/32 kHz) and
    downsamples: raw ALSA hw devices of cheap USB microphones often offer
    only 44.1/48 kHz, and no resampling plug device may be listed.
    """

    def __init__(self, device_name=""):
        import pyaudio
        self._pa = pyaudio.PyAudio()
        index = None
        for i in range(self._pa.get_device_count()):
            info = self._pa.get_device_info_by_index(i)
            if info.get("maxInputChannels", 0) > 0 and (not device_name or device_name.lower() in info["name"].lower()):
                index = i
                self.name = info["name"]
                break
        if index is None:
            raise RuntimeError("no input device%s" % (" matching %r" % device_name if device_name else ""))
        self._factor = None
        for factor in (1, 3, 2):
            try:
                if self._pa.is_format_supported(SAMPLE_RATE * factor, input_device=index, input_channels=1,
                                                input_format=pyaudio.paInt16):
                    self._factor = factor
                    break
            except ValueError:
                continue
        if self._factor is None:
            raise RuntimeError("%s supports neither 16, 32 nor 48 kHz" % self.name)
        self._stream = self._pa.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE * self._factor,
                                     input=True, input_device_index=index,
                                     frames_per_buffer=FRAME_SAMPLES * self._factor)

    def read(self):
        pcm = self._stream.read(FRAME_SAMPLES * self._factor, exception_on_overflow=False)
        return downsample(pcm, self._factor)

    def close(self):
        self._stream.stop_stream()
        self._stream.close()
        self._pa.terminate()


class FakeMicrophone:
    """Silence with a burst of 'speech' every 12 s (for --fake)."""

    name = "fake microphone"

    def __init__(self):
        import array
        import math
        self._t0 = time.monotonic()
        self._silence = bytes(FRAME_BYTES)
        tone = array.array("h", (int(4000 * math.sin(2 * math.pi * 220 * i / SAMPLE_RATE))
                                 for i in range(FRAME_SAMPLES)))
        self._voice = tone.tobytes()

    def read(self):
        time.sleep(FRAME_SAMPLES / SAMPLE_RATE)
        t = (time.monotonic() - self._t0) % 12
        return self._voice if 3 < t < 4.5 else self._silence

    def close(self):
        pass


def make_asr(s):
    """[sensor] asr = "whisper" (default) or "vosk" with vosk_model and an optional vosk_words
    file (JSON array of words or whole sentences, see VoskAsr)."""
    if s.get("asr", "whisper") == "vosk":
        words = load_words(s["vosk_words"]) if s.get("vosk_words") else None
        return VoskAsr(s["vosk_model"], words)
    return WhisperServer(s.get("whisper_url", "http://127.0.0.1:8082/inference"), s.get("language", "de"),
                         prompt=s.get("whisper_prompt", ""))


def main():
    args = config.arg_parser("PiCrawler speech sensor").parse_args()
    cfg = config.load(args.config)
    s = cfg.get("sensor", {})

    bus = make_bus(cfg, "picrawler-sensor-speech", STATUS_TOPIC, fake=args.fake)
    mic = FakeMicrophone() if args.fake else Microphone(s.get("device_name", ""))
    asr = FakeAsr() if args.fake else make_asr(s)
    detector = UtteranceDetector(ratio=s.get("vad_ratio", 2.0), min_level=s.get("vad_min_level", 300.0),
                                 end_ms=s.get("end_ms", 700))
    # hum below the cutoff is no speech; 0 turns the filter off
    highpass_hz = s.get("highpass_hz", 100.0)
    highpass = HighPass(highpass_hz) if highpass_hz else None
    meter = LevelMeter(s.get("level_period_s", 1.0))
    archive = UtteranceArchive(s["record_dir"], s.get("record_keep_days", 30), s.get("record_max_mb", 2048)) \
        if s.get("record_dir") else None
    record_empty = bool(s.get("record_empty", False))
    muted_until = [0.0]
    state = {"error": None}

    def status():
        bus.publish_status("online", microphone=mic.name, asr=asr.name, error=state["error"],
                           recording=archive is not None)

    def on_message(suffix, payload, retain):
        # Ignore our own voice while the speaker talks (plus a short echo tail).
        if suffix == "voice/speaking" and isinstance(payload, dict):
            if payload.get("speaking"):
                muted_until[0] = float("inf")
            else:
                muted_until[0] = time.monotonic() + 0.5

    def on_stall(waited_s):
        # A blocked PyAudio read cannot be interrupted and closing a stuck
        # ALSA stream may hang too: report, then leave it to systemd.
        state["error"] = "microphone delivered no audio for %.0f s, restarting" % waited_s
        print("sensor-speech: %s" % state["error"], flush=True)
        try:
            status()
            bus.stop()
        finally:
            os._exit(STALL_EXIT_CODE)

    bus.subscribe("voice/speaking", qos=0)
    bus.on_message = on_message
    bus.on_connect = status

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    watchdog = StallWatchdog(s.get("stall_s", 5.0), on_stall)
    threading.Thread(target=watchdog.run, args=(stopping,), name="mic-watchdog", daemon=True).start()

    bus.start()
    print("sensor-speech: listening on %s, asr %s%s" % (mic.name, asr.name,
                                                         ", archive %s" % archive.root if archive else ""))
    while not stopping.is_set():
        with watchdog.reading():
            frame = mic.read()
        if highpass:
            frame = highpass.filter(frame)
        muted = time.monotonic() < muted_until[0]
        if muted:
            # keep the meter going so the level shows the microphone is alive
            level = meter.feed(rms(frame), detector.noise, detector.threshold(), False, True)
            if level:
                bus.publish(LEVEL_TOPIC, dict(level, ts=time.time()), 0)
            continue
        pcm = detector.feed(frame)
        level = meter.feed(detector.level, detector.noise, detector.threshold(), detector.speaking)
        if level:
            bus.publish(LEVEL_TOPIC, dict(level, ts=time.time()), 0)
        if pcm is None:
            continue
        started = time.monotonic()
        wav = to_wav(fade_edges(pcm))     # no click at either end when played back
        try:
            text = asr.transcribe(wav)
            state["error"] = None
        except AsrError as e:
            state["error"] = str(e)
            print("sensor-speech: %s" % e)
            status()
            continue
        meta = {"text": text, "language": s.get("language", "de"),
                "duration_s": round(len(pcm) / 2 / SAMPLE_RATE, 2),
                "asr_s": round(time.monotonic() - started, 2), "ts": time.time()}
        print("sensor-speech: heard %r (%.1f s of audio, %s took %.2f s)" % (text, meta["duration_s"], asr.name,
                                                                         meta["asr_s"]), flush=True)
        if text:
            bus.publish(TEXT_TOPIC, meta, 1)
        if archive and (text or record_empty):
            archive.save(wav, dict(meta, asr=asr.name, noise_db=dbfs(detector.noise or 0),
                                   peak_db=dbfs(max(rms(pcm[i:i + FRAME_BYTES])
                                                    for i in range(0, len(pcm), FRAME_BYTES)))))
    mic.close()
    bus.stop()

if __name__ == "__main__":
    main()
