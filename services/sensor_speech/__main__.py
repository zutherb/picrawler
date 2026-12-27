"""Speech sensor: USB microphone -> utterances -> text.

    python -m services.sensor_speech --config /etc/picrawler/sensor-speech.toml [--fake]

Publishes sensor/speech/text {"text", "language", "duration_s", "asr_s", "ts"},
sensor/speech/level once a second {"rms_db", "peak_db", "noise_db",
"threshold_db", "speaking", "muted", "frames", "ts"} and a retained
sensor/speech/status. Every utterance is transcribed; the agent decides
whether it was meant for the robot (wake word). While the robot's own voice
is playing (voice/speaking), the microphone is ignored.

With wake_model set, the wake word "Roboter" is also listened for on its
own (wake.py: an openWakeWord model, confirmed by Vosk): a wake publishes
sensor/speech/wake {"score", "mic", "ts"} at once, and the utterance it
was said in carries "wake": true, so the agent takes it even when the
recognizer misspelt the word.

If the microphone delivers nothing for stall_s seconds the service exits
with code 3 and systemd restarts it, which reopens the USB device.

The retained config/microphone {"mode": "off"} (web UI, Speech page)
releases the microphone, e.g. for record_wakeword.py: the service exits
with code 4 (closing a PyAudio stream another thread reads from can hang),
systemd restarts it, and it waits without opening any device until the
mode is something else.
With record_dir set, every transcribed utterance is kept as WAV + JSON
(monitor.UtteranceArchive).
"""
import os
import re
import signal
import subprocess
import threading
import time

from services.common import config
from services.common.mqtt import make_bus

from .asr import AsrError, FakeAsr, LanguageAsr, VoskAsr, WhisperServer, load_words
from .audio import FRAME_BYTES, FRAME_SAMPLES, SAMPLE_RATE, HighPass, downsample, fade_edges, normalize, rms, to_wav
from .mics import Candidate, MicSet, MultiDetector, choose_input, configured_microphones, pick
from .monitor import LevelMeter, StallWatchdog, UtteranceArchive, dbfs
from .volume import capture_volume, sound_cards

TEXT_TOPIC = "sensor/speech/text"
WAKE_TOPIC = "sensor/speech/wake"
LEVEL_TOPIC = "sensor/speech/level"
STATUS_TOPIC = "sensor/speech/status"
STALL_EXIT_CODE = 3
RELEASE_EXIT_CODE = 4
MIC_OFF = "off"
ALSA_PREFIX = "alsa:"
# PortAudio makes the ALSA buffer two of these blocks long; one frame (60 ms
# in all) is too short for a busy Pi.
BLOCK_FRAMES = 4


class Arecord:
    """Raw S16 mono from an ALSA hw device through arecord.

    PortAudio reads such devices by mmap, and the USB microphone overran with
    it about once a second, lost audio each time and sometimes never came back
    (2026-12-19: 9 overruns in 8 s with arecord -M and the same 60 ms buffer,
    none without -M).
    """

    def __init__(self, device, rate, command="arecord"):
        self._proc = subprocess.Popen(
            [command, "-q", "-D", device, "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(rate),
             "--period-time=30000", "--buffer-time=500000"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def read(self, samples):
        pcm = self._proc.stdout.read(2 * samples)
        if len(pcm) < 2 * samples:
            raise OSError("arecord ended (exit code %s)" % self._proc.wait())
        return pcm

    def close(self):
        self._proc.kill()
        self._proc.wait()
        self._proc.stdout.close()


def open_arecord(name, rate, samples, command="arecord"):
    """Arecord for a PortAudio device name like "USB Audio (hw:3,0)", or None when
    the device does not record mono S16 at this rate by itself (the HAT: 32 bit stereo)."""
    hw = re.search(r"\((hw:\d+,\d+)\)", name)
    if not hw:
        return None
    try:
        stream = Arecord(hw.group(1), rate, command)
    except OSError:                       # alsa-utils not installed
        return None
    try:
        stream.read(samples)
        return stream
    except OSError:
        stream.close()
        return None


class Microphone:
    """16 kHz mono capture via arecord or PyAudio (python3-pyaudio from apt).

    Opens the device at 16 kHz, or at a multiple of it (48/32 kHz) and
    downsamples: raw ALSA hw devices of cheap USB microphones often offer
    only 44.1/48 kHz, and no resampling plug device may be listed.
    """

    def __init__(self, device_name="", pa=None, taken=()):
        import pyaudio
        self._own_pa = pa is None
        self._pa = pa or pyaudio.PyAudio()
        inputs = [(i, info["name"]) for i, info in ((i, self._pa.get_device_info_by_index(i))
                                                    for i in range(self._pa.get_device_count()))
                  if info.get("maxInputChannels", 0) > 0]
        index, self.name = choose_input(inputs, device_name, taken, sound_cards())
        self.index = index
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
        self._arecord = open_arecord(self.name, SAMPLE_RATE * self._factor, FRAME_SAMPLES * self._factor)
        if self._arecord:
            return
        self._stream = self._pa.open(format=pyaudio.paInt16, channels=1, rate=SAMPLE_RATE * self._factor,
                                     input=True, input_device_index=index,
                                     frames_per_buffer=FRAME_SAMPLES * self._factor * BLOCK_FRAMES)

    def read(self):
        samples = FRAME_SAMPLES * self._factor
        if self._arecord:
            return downsample(self._arecord.read(samples), self._factor)
        pcm = self._stream.read(samples, exception_on_overflow=False)
        return downsample(pcm, self._factor)

    def close(self):
        if self._arecord:
            self._arecord.close()
        else:
            self._stream.stop_stream()
            self._stream.close()
        if self._own_pa:
            self._pa.terminate()


class AlsaMicrophone:
    """16 kHz mono from an ALSA device by its name ("default", "plughw:facemic"), only with
    arecord: a Microduck has alsa-utils but no PortAudio."""

    def __init__(self, device, command="arecord"):
        self.name = ALSA_PREFIX + device
        self._arecord = Arecord(device, SAMPLE_RATE, command)
        try:
            self._arecord.read(FRAME_SAMPLES)          # no such device, or another program has it
        except OSError:
            self._arecord.close()
            raise

    def read(self):
        return self._arecord.read(FRAME_SAMPLES)

    def close(self):
        self._arecord.close()


class FakeMicrophone:
    """Silence with a burst of 'speech' every 12 s (for --fake)."""

    name = "fake microphone"

    def __init__(self, gain=1.0):
        import array
        import math
        self._t0 = time.monotonic()
        self._silence = bytes(FRAME_BYTES)
        tone = array.array("h", (int(4000 * gain * math.sin(2 * math.pi * 220 * i / SAMPLE_RATE))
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


def open_microphone(pa_holder):
    """opener for MicSet: Microphone(device, skipping indices already taken), one PyAudio;
    "alsa:NAME" is read with arecord and needs none."""
    def opener(device, taken):
        if device.startswith(ALSA_PREFIX):
            return AlsaMicrophone(device[len(ALSA_PREFIX):])
        if "pa" not in pa_holder:
            import pyaudio
            pa_holder["pa"] = pyaudio.PyAudio()
        return Microphone(device, pa=pa_holder["pa"], taken=taken)
    return opener


def main():
    args = config.arg_parser("PiCrawler speech sensor").parse_args()
    cfg = config.load(args.config)
    s = cfg.get("sensor", {})

    bus = make_bus(cfg, "picrawler-sensor-speech", STATUS_TOPIC, fake=args.fake)
    configured = configured_microphones(s)
    # [sensor] holds the preset language; [languages.<code>] what differs per language
    asr = LanguageAsr(s, cfg.get("languages", {}), (lambda _: FakeAsr()) if args.fake else make_asr)
    archive = UtteranceArchive(s["record_dir"], s.get("record_keep_days", 30), s.get("record_max_mb", 2048)) \
        if s.get("record_dir") else None
    muted_until = [0.0]
    # mode: "auto" picks per utterance, a microphone's name forces it, "off"
    # releases the microphone (retained config/microphone from the web UI)
    state = {"error": None, "mode": "auto", "volume": None if args.fake else capture_volume()}
    mode_known = threading.Event()        # the retained config/microphone arrived (or there is none)
    mics = None
    wake_state = {"status": "off"}

    def status():
        bus.publish_status("online", microphone=mics.name if mics else None, asr=asr.name, error=state["error"],
                           recording=archive is not None, language=asr.language,
                           microphones=mics.status() if mics else {}, mode=state["mode"], volume=state["volume"],
                           listening=mics is not None, wake=wake_state["status"])

    def on_message(suffix, payload, retain):
        # Ignore our own voice while the speaker talks (plus a short echo tail).
        if suffix == "voice/speaking" and isinstance(payload, dict):
            if payload.get("speaking"):
                muted_until[0] = float("inf")
            else:
                muted_until[0] = time.monotonic() + 0.5
        elif suffix == "config/language" and isinstance(payload, dict):
            asr.request(payload.get("language"))
        elif suffix == "config/microphone" and isinstance(payload, dict):
            mode, volume = payload.get("mode"), payload.get("volume")
            if isinstance(volume, int) and not isinstance(volume, bool) and 0 < volume <= 100 and not args.fake:
                state["volume"] = capture_volume(volume)
            if mode in ("auto", MIC_OFF) or (mode in mics.order if mics else isinstance(mode, str)):
                state["mode"] = mode
                status()
            mode_known.set()

    bus.subscribe("voice/speaking", qos=0)
    bus.subscribe("config/language", qos=1)
    bus.subscribe("config/microphone", qos=1)
    bus.on_message = on_message
    bus.on_connect = status

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    bus.start()
    mode_known.wait(s.get("config_wait_s", 3.0))
    if state["mode"] == MIC_OFF:
        print("sensor-speech: microphone released (config/microphone off), waiting", flush=True)
        status()
        while state["mode"] == MIC_OFF and not stopping.wait(0.5):
            pass
        if stopping.is_set():
            bus.stop()
            return
    if args.fake:
        fakes = iter(range(len(configured)))
        mics = MicSet(configured, lambda device, taken: FakeMicrophone(gain=1.0 / (1 + next(fakes))))
    else:
        mics = MicSet(configured, open_microphone({}))
    for name, reason in mics.missing.items():
        print("sensor-speech: microphone %s left out: %s" % (name, reason), flush=True)
    if state["mode"] not in ("auto", MIC_OFF) and state["mode"] not in mics.order:
        state["mode"] = "auto"
    # speech starts after vad_start_ms above the threshold: 150 ms lost a quick
    # "Roboter" from a distant USB microphone (61 of 100 found, 90 ms: 80, with
    # no more false starts; 2026-12-12)
    detector = MultiDetector(mics.order, ratio=s.get("vad_ratio", 2.0), min_level=s.get("vad_min_level", 300.0),
                             start_ms=s.get("vad_start_ms", 90), end_ms=s.get("end_ms", 700))
    # hum below the cutoff is no speech; 0 turns the filter off
    highpass_hz = s.get("highpass_hz", 100.0)
    # loudest sample of an utterance before the recognizer, share of full scale; 0: as recorded
    normalize_peak = s.get("normalize_peak", 0.5)
    highpass = {n: HighPass(highpass_hz) for n in mics.order} if highpass_hz else None
    meters = {n: LevelMeter(s.get("level_period_s", 1.0)) for n in mics.order}
    record_empty = bool(s.get("record_empty", False))
    end_s = s.get("end_ms", 700) / 1000.0
    wake, wake_mic, last_wake = None, None, None
    if s.get("wake_model") and not args.fake:
        # the speech sensor works on without it: a missing model or
        # onnxruntime only turns the wake word off
        try:
            from . import wake as wake_word
            wake = wake_word.load(s)
            wake_mic = s.get("wake_mic") if s.get("wake_mic") in mics.order else mics.order[0]
            wake_state["status"] = "%s on %s, threshold %g%s" % (
                os.path.basename(s["wake_model"]), wake_mic, wake.threshold, ", Vosk confirms" if wake.confirm else "")
        except Exception as e:      # noqa: BLE001 - any load error
            wake_state["status"] = "off: %s" % e
        print("sensor-speech: wake word %s" % wake_state["status"], flush=True)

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

    watchdog = StallWatchdog(s.get("stall_s", 5.0), on_stall)
    threading.Thread(target=watchdog.run, args=(stopping,), name="mic-watchdog", daemon=True).start()

    def publish_levels(levels):
        """sensor/speech/level: the first microphone's fields at the top (as
        before, the System tab graphs them), every microphone under "mics"."""
        if levels.get(mics.order[0]) is None:
            return
        payload = dict(levels[mics.order[0]], ts=time.time())
        if len(mics.order) > 1:
            payload["mics"] = {n: v for n, v in levels.items() if v is not None}
        bus.publish(LEVEL_TOPIC, payload, 0)

    status()
    print("sensor-speech: listening on %s, asr %s%s" % (mics.name, asr.name,
                                                         ", archive %s" % archive.root if archive else ""))
    while not stopping.is_set():
        if state["mode"] == MIC_OFF:
            # let systemd restart us: the new process waits without a device
            print("sensor-speech: releasing the microphone (config/microphone off)", flush=True)
            bus.stop()
            os._exit(RELEASE_EXIT_CODE)
        if asr.apply():
            print("sensor-speech: language %s, asr %s" % (asr.language, asr.name), flush=True)
            status()
        with watchdog.reading():
            frames = mics.read(stopping)
        if frames is None:
            break
        muted = time.monotonic() < muted_until[0]
        if wake is not None:
            # the model was trained and measured on unfiltered audio
            for w in wake.feed(frames[wake_mic]):
                print("sensor-speech: wake word %s (score %.2f)%s" % (
                    "heard" if w.confirmed else "candidate, Vosk said no", w.score,
                    ", ignored: own voice" if muted and w.confirmed else ""), flush=True)
                if w.confirmed and not muted:
                    last_wake = time.monotonic()
                    bus.publish(WAKE_TOPIC, {"score": w.score, "mic": wake_mic, "ts": time.time()}, 1)
        if highpass:
            frames = {n: highpass[n].filter(f) for n, f in frames.items()}
        if muted:
            # keep the meters going so the levels show the microphones are alive
            publish_levels({n: meters[n].feed(rms(frames[n]), detector.floors[n].noise, detector.threshold(n),
                                              False, True) for n in mics.order})
            continue
        pcms = detector.feed(frames)
        publish_levels({n: meters[n].feed(detector.floors[n].level, detector.floors[n].noise, detector.threshold(n),
                                          detector.speaking) for n in mics.order})
        if pcms is None:
            continue
        started = time.monotonic()
        # no click at either end; the recognizer gets every utterance at the
        # same level (quiet microphones), the archive keeps what was recorded
        wavs = {n: to_wav(normalize(fade_edges(pcm), normalize_peak) if normalize_peak else fade_edges(pcm))
                for n, pcm in pcms.items()}
        candidates = []
        try:
            for name in mics.order:
                text, conf = asr.transcribe_scored(wavs[name])
                candidates.append(Candidate(name, text, conf, detector.last_snr.get(name)))
            state["error"] = None
        except AsrError as e:
            state["error"] = str(e)
            print("sensor-speech: %s" % e)
            status()
            continue
        chosen, agree = pick(candidates, state["mode"])
        pcm = pcms[chosen.mic]
        meta = {"text": chosen.text, "language": asr.language, "mic": chosen.mic, "mode": state["mode"],
                "duration_s": round(len(pcm) / 2 / SAMPLE_RATE, 2),
                "asr_s": round(time.monotonic() - started, 2), "ts": time.time()}
        if len(candidates) > 1:
            meta["agree"] = agree
            meta["mics"] = [c._asdict() for c in candidates]
        # the wake fires while the word is said, before the utterance ends
        if last_wake is not None and last_wake >= started - meta["duration_s"] - end_s - 1.0:
            meta["wake"] = True
            last_wake = None
        print("sensor-speech: heard %r from %s (%.1f s of audio, %s took %.2f s%s)" % (
            chosen.text, chosen.mic, meta["duration_s"], asr.name, meta["asr_s"],
            "".join(", %s: %r conf %s snr %s" % c for c in candidates) if len(candidates) > 1 else ""), flush=True)
        if chosen.text:
            bus.publish(TEXT_TOPIC, meta, 1)
        if archive and (any(c.text for c in candidates) or record_empty):
            floor = detector.floors[chosen.mic].noise
            archive.save(wavs[chosen.mic], dict(meta, asr=asr.name, noise_db=dbfs(floor or 0),
                                                peak_db=dbfs(max(rms(pcm[i:i + FRAME_BYTES])
                                                                 for i in range(0, len(pcm), FRAME_BYTES)))),
                         extra=wavs if len(wavs) > 1 else None)
    mics.close()
    bus.stop()

if __name__ == "__main__":
    main()
