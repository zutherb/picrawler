"""Voice service: speaks the agent's replies with Piper (offline TTS).

    python -m services.voice --config /etc/picrawler/voice.toml [--fake]

Subscribes agent/reply and voice/say (an MCP client's say tool), synthesizes
with the `piper` binary and plays the WAV with `aplay`: on the Bluetooth speaker ([voice] bluetooth_speaker, via
BlueALSA) while it is connected, else on `device` (the board's speaker); with
[voice] all_outputs = true on both at once (the Bluetooth one lags by its
A2DP buffer, roughly 0.1-0.3 s). Publishes voice/speaking {"speaking": bool} so the speech
sensor ignores the robot's own voice. A chat model's reply comes sentence by
sentence ("partial": true), the final one naming what was said ("spoken"):
only the rest is spoken then. Replies are spoken one after another;
when several queue up, older ones are dropped. A voice/say never pushes out a
waiting reply: it is dropped itself when the queue is full.
"""
import math
import os
import queue
import re
import signal
import subprocess
import tempfile
import threading
import time
import wave
from array import array

from services.common import config
from services.common.mqtt import make_bus

MAX_CHARS = 300
MAC_RE = re.compile(r"^[0-9A-Fa-f]{2}(:[0-9A-Fa-f]{2}){5}$")


def playback_devices(device="", bluetooth_speaker=""):
    """ALSA devices to try in order; None = the default device."""
    devices = []
    if bluetooth_speaker:
        if not MAC_RE.match(bluetooth_speaker):
            raise ValueError("voice: bluetooth_speaker %r is not a MAC address" % bluetooth_speaker)
        devices.append("bluealsa:DEV=%s,PROFILE=a2dp" % bluetooth_speaker.upper())
    devices.append(device or None)
    return devices


def enable_board_speaker(board_setting="auto", fusion_root=None):
    """Switch on the board's amplifier.

    Robot HAT: a GPIO that robot_hat knows. Fusion HAT+: its driver's
    `speaker` file; robot_hat's GPIO 20 must not be touched there (I2S).
    """
    try:
        from picrawler.board import FUSION_HAT, FUSION_SYSFS, resolve
        board = resolve(board_setting).board
        if board == FUSION_HAT:
            import os
            with open(os.path.join(fusion_root or FUSION_SYSFS, "speaker"), "w") as f:
                f.write("1")
        else:
            from robot_hat.utils import enable_speaker
            enable_speaker()
        return True
    except Exception as e:   # not on the robot, no board, or robot_hat without this helper
        print("voice: could not enable the board speaker: %s" % e)
        return False


BT_RATE = 44100


def to_stereo(src, dst, rate=BT_RATE):
    """16-bit WAV -> 16-bit stereo WAV at `rate` (linear interpolation).

    Piper writes mono at 22.05 kHz. BlueALSA would switch the Bluetooth link
    to mono for that, and the Soundcore Mini plays a mono stream as noise.
    """
    with wave.open(src, "rb") as w:
        channels, width, src_rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError("only 16-bit WAV is supported, got %d bytes per sample" % width)
    samples = array("h", frames)
    if channels == 2:                         # mix down, resample, spread again
        samples = array("h", ((samples[i] + samples[i + 1]) // 2 for i in range(0, len(samples) - 1, 2)))
    elif channels != 1:
        raise ValueError("only mono or stereo WAV is supported, got %d channels" % channels)
    n = len(samples)
    count = n * rate // src_rate if n else 0
    out = array("h", bytes(4 * count))
    step = src_rate / rate
    for j in range(count):
        pos = j * step
        i = int(pos)
        a = samples[i]
        b = samples[i + 1] if i + 1 < n else a
        v = int(a + (b - a) * (pos - i))
        out[2 * j] = out[2 * j + 1] = v
    with wave.open(dst, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(out.tobytes())


def louder(src, dst, gain_db):
    """16-bit WAV -> the same, gain_db louder, peaks rounded off (tanh).

    Piper's peaks already reach full scale, its average is some 17 dB lower:
    quiet parts get the whole gain, loud ones bend instead of clipping.
    """
    with wave.open(src, "rb") as w:
        params = w.getparams()
        frames = w.readframes(w.getnframes())
    if params.sampwidth != 2:
        raise ValueError("only 16-bit WAV is supported, got %d bytes per sample" % params.sampwidth)
    gain = 10 ** (gain_db / 20) / 32768
    out = array("h", (round(32767 * math.tanh(gain * s)) for s in array("h", frames)))
    with wave.open(dst, "wb") as w:
        w.setparams(params)
        w.writeframes(out.tobytes())


class Piper:
    def __init__(self, binary, model, device="", bluetooth_speaker="", run=subprocess.run, all_outputs=False,
                 gain_db=0.0):
        self.binary = binary
        self.model = model
        self.devices = playback_devices(device, bluetooth_speaker)
        self.run = run
        self.all_outputs = all_outputs
        self.gain_db = gain_db       # for `device`; a Bluetooth speaker has its own volume
        self.playing_on = None       # device(s) of the last successful playback

    def say(self, text):
        with tempfile.TemporaryDirectory() as tmp:
            wav = os.path.join(tmp, "say.wav")
            self.run([self.binary, "--model", self.model, "--output_file", wav],
                     input=text.encode("utf-8"), check=True, capture_output=True, timeout=60)
            self.play(wav)

    def _path(self, wav, device):
        """The file for `device`: a stereo 44.1 kHz copy for the Bluetooth
        speaker, a louder one for the board's speaker (gain_db)."""
        if not (device and device.startswith("bluealsa:")):
            if self.gain_db <= 0:
                return wav
            loud = os.path.splitext(wav)[0] + "-loud.wav"
            if not os.path.exists(loud):
                louder(wav, loud, self.gain_db)
            return loud
        stereo = os.path.splitext(wav)[0] + "-bt.wav"
        if not os.path.exists(stereo):
            to_stereo(wav, stereo)
        return stereo

    def _aplay(self, device, path):
        self.run(["aplay", "-q"] + (["-D", device] if device else []) + [path],
                 check=True, capture_output=True, timeout=60)

    def _report(self, played):
        if played != self.playing_on:
            names = played if isinstance(played, list) else [played]
            print("voice: playing on %s" % ", ".join(d or "the default device" for d in names), flush=True)
            self.playing_on = played

    def play(self, wav):
        """First device that works: the Bluetooth speaker fails at once when it
        is not connected, then the next one plays. With all_outputs, every
        device at the same time; returns the list of those that played."""
        if self.all_outputs:
            return self._play_all(wav)
        error = None
        for device in self.devices:
            try:
                self._aplay(device, self._path(wav, device))
            except subprocess.CalledProcessError as e:
                error = e
                continue
            self._report(device)
            return device
        raise error

    def _play_all(self, wav):
        paths = [self._path(wav, d) for d in self.devices]     # converted before any starts
        results = [None] * len(self.devices)

        def one(i):
            try:
                self._aplay(self.devices[i], paths[i])
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as e:
                results[i] = e

        threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(len(self.devices))]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        played = [d for d, r in zip(self.devices, results) if r is None]
        if not played:
            raise next(r for r in results if r is not None)
        self._report(played)
        return played


def voice_model(models, language, current):
    """Piper model of `language` from [voice.models], else the current one."""
    model = models.get(language) if isinstance(models, dict) else None
    return model if isinstance(model, str) and model else current


class Speeches:
    """Texts waiting to be spoken, from agent/reply and voice/say."""

    def __init__(self, maxsize=2):
        self._queue = queue.Queue(maxsize=maxsize)

    def on_message(self, suffix, payload, retain):
        if suffix not in ("agent/reply", "voice/say") or retain or not isinstance(payload, dict):
            return
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return
        spoken = payload.get("spoken")
        if suffix == "agent/reply" and isinstance(spoken, str) and spoken.strip():
            # the first sentences came as partial replies and are said already
            text = text.strip()
            if text.startswith(spoken.strip()):
                text = text[len(spoken.strip()):]
            if not text.strip():
                return
        while True:
            try:
                self._queue.put_nowait(text.strip()[:MAX_CHARS])
                return
            except queue.Full:
                if suffix == "voice/say":
                    print("voice: busy, dropped a voice/say", flush=True)
                    return
                try:
                    self._queue.get_nowait()      # drop the oldest
                except queue.Empty:
                    pass

    def get(self, timeout):
        """The next text; raises queue.Empty."""
        return self._queue.get(timeout=timeout)


class FakeVoice:
    model = "fake"

    def say(self, text):
        print("voice: (would say) %s" % text)
        time.sleep(min(3.0, 0.06 * len(text)))


def main():
    args = config.arg_parser("PiCrawler voice").parse_args()
    cfg = config.load(args.config)
    v = cfg.get("voice", {})

    bus = make_bus(cfg, "picrawler-voice", "voice/status", fake=args.fake)
    if args.fake:
        voice = FakeVoice()
    else:
        if v.get("robot_hat_speaker", True):     # name kept: also the Fusion HAT+ speaker
            enable_board_speaker(cfg.get("board", "auto"))
        voice = Piper(v.get("piper", "piper"), v["model"], v.get("device", ""), v.get("bluetooth_speaker", ""),
                      all_outputs=bool(v.get("all_outputs", False)), gain_db=float(v.get("gain_db", 0)))
    speeches = Speeches()
    # [voice] model is the preset language's voice; [voice.models] one per
    # language, picked by the retained config/language (web UI)
    models = v.get("models", {})
    state = {"language": v.get("language", "de")}

    def status():
        bus.publish_status("online", language=state["language"])

    def on_message(suffix, payload, retain):
        if suffix == "config/language" and isinstance(payload, dict):
            language = payload.get("language")
            model = voice_model(models, language, None)
            if model and model != voice.model:
                voice.model = model
                state["language"] = language
                print("voice: language %s, %s" % (language, os.path.basename(model)), flush=True)
                status()
            return
        speeches.on_message(suffix, payload, retain)

    bus.subscribe("agent/reply")
    bus.subscribe("voice/say")
    bus.subscribe("config/language")
    bus.on_message = on_message
    bus.on_connect = status

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    bus.start()
    print("voice: ready%s" % (" (fake)" if args.fake else ""))
    while not stopping.is_set():
        try:
            text = speeches.get(timeout=0.5)
        except queue.Empty:
            continue
        bus.publish("voice/speaking", {"speaking": True, "ts": time.time()})
        try:
            voice.say(text)
        except (OSError, subprocess.SubprocessError) as e:
            print("voice: %s" % e)
        finally:
            bus.publish("voice/speaking", {"speaking": False, "ts": time.time()})
    bus.stop()


if __name__ == "__main__":
    main()
