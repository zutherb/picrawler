"""Voice control of the simulated Microduck: our real services, on this computer.

    spikes/microduck/sim.sh voice                        speak: "Roboter, geh drei Schritte vor"
    spikes/microduck/sim.sh voice --say "Roboter, sitz"  a macOS voice says it instead, no microphone

microphone -> services.sensor_speech (Vosk) -> agent (intent classifier) -> arbiter
-> body -> robotd of the simulator. The broker listens on 127.0.0.1 only
and nothing is recorded. On macOS `say` speaks the replies in place of Piper.
With the simulator on another computer (vm/away.sh) that one runs all but the speech sensor
(--speech-elsewhere), and the computer with microphone and loudspeaker only that (--ears).
With --on-duck the speech sensor runs in the VM as on a real duck, and this computer is only its
microphone (vm/vm.sh voice --on-duck).
"""
import argparse
import array
import asyncio
import json
import os
import pathlib
import queue
import random
import secrets
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import wave

from services.body.microduck.motion import ACTIONS
from services.common.mqtt import Bus

REPO = pathlib.Path(__file__).resolve().parents[2]
PORT = 18831
MIC_PORT = 7916              # --on-duck: raw 16 kHz mono for the VM's arecord (vm/vm.sh)
WEB_PORT = 8088
VIDEO = "http://127.0.0.1:8089/stream.mjpg"      # the vision service in the VM (vm/vm.sh)
START_S = 30.0
OTHER_HALF_S = 240.0         # --ears: the broker there starts after the vision service was copied into the VM
QUIET_S = 2.5                # this long without a motion or a reply: the next sentence
SENTENCE_S = 45.0
VOICE = "Anna"
FRAME = 480                  # samples, 30 ms
DUCK_SENTENCES = ("such die ente", "suche die ente", "suche eine ente", "folge der ente", "siehst du die ente")


def toml(tables):
    """Just enough TOML for our configs: JSON's strings, numbers, lists and booleans are TOML's."""
    lines = ["%s = %s" % (key, json.dumps(value)) for key, value in tables.items() if not isinstance(value, dict)]
    for name, values in tables.items():
        if not isinstance(values, dict):
            continue
        lines.append("[%s]" % name)
        lines += ["%s = %s" % (key, json.dumps(value, ensure_ascii=False)) for key, value in values.items()]
    return "\n".join(lines) + "\n"


def pretend_systemd(run):
    """Folder with the systemctl and journalctl the web UI calls (units.py)."""
    folder = run / "bin"
    folder.mkdir(exist_ok=True)
    for tool in ("systemctl", "journalctl"):
        path = folder / tool
        path.write_text("#!/bin/sh\nexec %s %s %s %s \"$@\"\n" % (
            shlex.quote(sys.executable), shlex.quote(str(REPO / "spikes/microduck/units.py")), shlex.quote(str(run)), tool))
        path.chmod(0o700)
    return folder


def web_config(run, mqtt, password, names=()):
    """The web UI on this computer only; user "admin"."""
    from services.web.auth import hash_password
    return {"mqtt": mqtt, "http": {"listen": "127.0.0.1:%d" % WEB_PORT, "vision_stream": VIDEO}, "log": {"path": str(run / "web.db")},
            "system": {"units": ["picrawler-%s.service" % name for name in names]},
            "users.admin": {"role": "admin", "password_hash": hash_password(password)}}


def words(run):
    """The speech sensor's sentences and those about ducks: "Ente" was heard as "Ende"."""
    path = run / "words.json"
    path.write_text(json.dumps(json.loads((REPO / "services/sensor_speech/vosk_grammar_de.json").read_text("utf-8")) + [
        start + sentence for start in ("", "roboter ") for sentence in DUCK_SENTENCES], ensure_ascii=False), "utf-8")
    return path


def configs(run, model, microphone):
    mqtt = {"host": "127.0.0.1", "port": PORT}
    duck = {"socket": str(run / "robotd.sock"), "tof_socket": str(run / "tof.sock")}
    return {
        "services.body": {"board": "microduck", "mqtt": mqtt, "duck": duck, "limits": {"actions": list(ACTIONS)}},
        "services.sensor_ultrasonic": {"board": "microduck", "mqtt": mqtt, "duck": duck},
        "services.sensor_imu": {"board": "microduck", "mqtt": mqtt, "duck": duck, "sensor": {"rate_hz": 10}},
        "services.arbiter": {"mqtt": mqtt},
        "services.agent": {"mqtt": mqtt, "missions": {"policies": False}, "agent": {
            "language": "de", "require_wake_word": True, "wake_words": ["crawler", "krabbler", "roboter", "robot"]}},
        "services.sensor_speech": {"mqtt": mqtt, "sensor": {
            "language": "de", "asr": "vosk", "vosk_model": str(model), "device_name": microphone,
            "vad_min_level": 30.0,        # -61 dB instead of -41: a laptop across the desk, its input turned down to 27 %, peaked at -47
            "vosk_words": str(run / "words.json")}},
    }


class Subscriptions(dict):
    """amqtt awaits while it loops over its subscriptions; one more client then breaks the connection."""

    def __iter__(self):
        return iter(list(self.keys()))

    def items(self):
        return list(super().items())


def start_broker():
    from amqtt.broker import Broker
    ready, failed = threading.Event(), []

    async def serve():
        try:
            broker = Broker({"listeners": {"default": {"type": "tcp", "bind": "127.0.0.1:%d" % PORT}},
                             "plugins": {"amqtt.plugins.authentication.AnonymousAuthPlugin": {"allow_anonymous": True}}})
            broker._subscriptions = Subscriptions()
            await broker.start()
        except Exception as e:      # noqa: BLE001 - reported by the main thread
            failed.append(e)
            return
        finally:
            ready.set()
        await asyncio.Event().wait()

    threading.Thread(target=lambda: asyncio.run(serve()), name="broker", daemon=True).start()
    ready.wait(START_S)
    if failed or not ready.is_set():
        raise SystemExit("voice: the broker did not start: %s" % (failed or "timeout"))


def end_like_ctrl_c(signum, frame):
    raise KeyboardInterrupt


def default_microphone():
    import pyaudio
    pa = pyaudio.PyAudio()
    try:
        return pa.get_default_input_device_info()["name"]
    except OSError:
        raise SystemExit("voice: no microphone") from None
    finally:
        pa.terminate()


class Dialogue:
    """Prints what is heard, answered and done, and speaks the replies."""

    def __init__(self, bus, aloud):
        self.bus = bus
        self.online = set()
        self.running = None
        self.seen = None
        self.last = time.monotonic()      # something happened
        self.replies = queue.Queue()
        self.aloud = aloud
        threading.Thread(target=self._speak, name="replies", daemon=True).start()

    def on_message(self, suffix, payload, retain):
        if not isinstance(payload, dict):
            return
        if suffix == "status" or suffix.endswith("/status"):
            (self.online.add if payload.get("status") == "online" else self.online.discard)(suffix)
        if retain:
            return
        text = None
        if suffix == "sensor/speech/text":
            text = "heard    %s" % payload.get("text")
        elif suffix == "agent/reply" and not payload.get("partial"):
            text = "agent    %s  (%s)" % (payload.get("text"), payload.get("brain"))
            self.replies.put(payload.get("text") or "")
        elif suffix in ("event/rejected", "arbiter/rejected", "event/stop"):
            text = "%-8s %s" % ("stop" if suffix == "event/stop" else "refused", payload.get("reason"))
        elif suffix == "sensor/vision/detections":
            self._sees(payload.get("objects") or [])
        elif suffix == "state/motion":
            name = payload.get("name") if payload.get("status") == "running" else None
            if name != self.running:
                text = "duck     %s" % (name or payload.get("error") or "done")
            self.running = name
        if text:
            self.last = time.monotonic()
            print(text, flush=True)

    def _sees(self, objects):
        """One line when something comes or goes, not one per frame."""
        labels = sorted(str(o.get("label")) for o in objects)
        if labels != self.seen:
            self.seen = labels
            print("sees     %s" % (", ".join("%s (%.0f%%, %+.0f degrees)" % (
                o.get("label"), 100 * o.get("score", 0), o.get("bearing_deg", 0)) for o in objects) or "nobody"), flush=True)

    def _speak(self):
        while True:
            text = self.replies.get()
            if not self.aloud or not text:
                continue
            self.bus.publish("voice/speaking", {"speaking": True, "ts": time.time()})     # not to hear itself
            try:
                subprocess.run(["say", "-v", VOICE, "--", text], check=False)
            finally:
                self.bus.publish("voice/speaking", {"speaking": False, "ts": time.time()})

    def settle(self):
        """Wait until nothing moves and nothing was said for a while."""
        until = time.monotonic() + SENTENCE_S
        while time.monotonic() < until:
            if self.running is None and time.monotonic() - self.last > QUIET_S:
                return
            time.sleep(0.1)


def synthesize(sentence, wav):
    subprocess.run(["say", "-v", VOICE, "-o", str(wav), "--data-format=LEI16@16000", "--", sentence], check=True)


class SpokenMicrophone:
    """The sentences of --say as a microphone hears them: in real time, faint noise in between."""

    def __init__(self):
        self.pcm = b""
        self.noise = array.array("h", (int(random.gauss(0, 25)) for _ in range(FRAME))).tobytes()
        self.next = time.monotonic()

    def say(self, sentence):
        with tempfile.TemporaryDirectory() as folder:
            path = pathlib.Path(folder) / "say.wav"
            synthesize(sentence, path)
            with wave.open(str(path)) as wav:
                pcm = wav.readframes(wav.getnframes())
        self.pcm = pcm + self.noise[:-len(pcm) % len(self.noise)]          # whole frames

    def read(self):
        self.next = max(self.next + FRAME / 16000, time.monotonic() - 0.5)
        time.sleep(max(0.0, self.next - time.monotonic()))
        frame, self.pcm = self.pcm[:len(self.noise)], self.pcm[len(self.noise):]
        return frame or self.noise


def serve_microphone(microphone):
    """Hands the microphone to whoever connects (one at a time): the arecord in the VM."""
    server = socket.create_server(("127.0.0.1", MIC_PORT))

    def serve():
        while True:
            client, _ = server.accept()
            with client:
                try:
                    while True:
                        client.sendall(microphone.read())
                except OSError:
                    pass                # the speech sensor ended; the next one connects again
    threading.Thread(target=serve, name="microphone", daemon=True).start()


def say_to_the_duck(sentences, microphone, dialogue):
    time.sleep(3.0)                 # the sensor learns the room's noise first, else the first word is cut
    for sentence in sentences:
        print("\nsaid     %s" % sentence, flush=True)
        microphone.say(sentence)
        while microphone.pcm:
            time.sleep(0.1)
        dialogue.last = time.monotonic() + 1.0          # until the end of the sentence is noticed
        dialogue.settle()


def say_all(sentences, model, run, bus, dialogue):
    """Each sentence as a WAV through the speech sensor's own recognizer: all but microphone and VAD."""
    from services.sensor_speech.asr import VoskAsr, load_words
    asr = VoskAsr(str(model), load_words(words(run)))
    with tempfile.TemporaryDirectory() as folder:
        for sentence in sentences:
            wav = pathlib.Path(folder) / "say.wav"
            synthesize(sentence, wav)
            print("\nsaid     %s" % sentence, flush=True)
            started = time.monotonic()
            text = asr.transcribe(wav.read_bytes())
            dialogue.last = time.monotonic()
            if text:
                bus.publish("sensor/speech/text", {"text": text, "language": "de", "mic": "say", "duration_s": 0.0,
                                                   "asr_s": round(time.monotonic() - started, 2), "ts": time.time()}, 1)
            else:
                print("heard    nothing", flush=True)
            dialogue.settle()


def add_web(args, modules):
    login = args.run / "web-login.txt"        # the folder is the user's own; the same password until the stack stops
    if not login.exists():
        login.write_text(secrets.token_urlsafe(9) + "\n")
    password = login.read_text().strip()
    names = [module.split(".")[1] for module in modules] + (["sensor_speech"] if args.speech_elsewhere else []) + ["web"]
    modules["services.web"] = web_config(args.run, modules["services.agent"]["mqtt"], password, names)
    return password


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=pathlib.Path, required=True, help="folder with the simulator's sockets")
    parser.add_argument("--model", type=pathlib.Path, required=True, help="Vosk model (German)")
    parser.add_argument("--say", nargs="+", metavar="SENTENCE", help="spoken by macOS instead of the microphone")
    parser.add_argument("--mic", help="part of the microphone's name (default: the system's input)")
    parser.add_argument("--quiet", action="store_true", help="only print the replies")
    parser.add_argument("--vision", action="store_true", help="a vision service joins from outside (vm/vm.sh)")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--ears", action="store_true", help="only microphone and spoken replies; the broker's port leads to the other half")
    where.add_argument("--speech-elsewhere", action="store_true", help="the other half: all but microphone and spoken replies")
    where.add_argument("--on-duck", action="store_true", help="the speech sensor runs in the VM, this computer is its microphone")
    args = parser.parse_args()
    if args.say and (args.ears or args.speech_elsewhere):
        parser.error("--say needs everything on one computer")
    signal.signal(signal.SIGTERM, end_like_ctrl_c)

    deaf = args.say or args.speech_elsewhere       # no microphone of this computer is open
    microphone = "" if deaf else args.mic or default_microphone()
    words(args.run)
    modules = configs(args.run, args.model, microphone)
    if args.ears:
        modules = {"services.sensor_speech": modules["services.sensor_speech"]}
    elif deaf or args.on_duck:
        del modules["services.sensor_speech"]
    if not args.ears:
        password = add_web(args, modules)
    env = dict(os.environ, PATH="%s:%s" % (pretend_systemd(args.run), os.environ["PATH"]))
    if not args.ears:
        start_broker()
    bus = Bus({"mqtt": {"host": "127.0.0.1", "port": PORT}}, "picrawler-sim-ears" if args.ears else "picrawler-sim-voice",
              "sim/ears/status" if args.ears else "sim/status")
    dialogue = Dialogue(bus, aloud=sys.platform == "darwin" and not args.quiet and not deaf)
    bus.on_message = dialogue.on_message
    bus.subscribe("#")
    bus.start()
    children = {}
    if args.on_duck:
        if args.say:
            source = SpokenMicrophone()
        else:
            from services.sensor_speech.__main__ import Microphone
            source = Microphone(microphone)
        serve_microphone(source)
    try:
        for module, tables in modules.items():
            name = module.split(".")[1]
            path = args.run / ("%s.toml" % name)
            path.write_text(toml(tables), encoding="utf-8")
            with open(args.run / ("%s.log" % name), "w") as log:
                children[name] = subprocess.Popen(
                    [sys.executable, "-u", "-m", module, "--config", str(path)], cwd=REPO, env=env,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)

        (args.run / ("ears.pid" if args.ears else "voice.pid")).write_text("%d\n" % os.getpid())
        (args.run / "pids.json").write_text(json.dumps({name: child.pid for name, child in children.items()}))

        def check():
            for name, child in children.items():
                if child.poll() is not None:
                    raise SystemExit("voice: %s ended, see %s" % (name, args.run / ("%s.log" % name)))

        if not args.speech_elsewhere:
            (args.run / "sensor_speech.pid").unlink(missing_ok=True)       # of an earlier run, see units.py
        wanted = {"status", "arbiter/status", "agent/status"} | (
            set() if deaf and not args.on_duck else {"sensor/speech/status"})
        if args.vision:
            wanted.add("sensor/vision/status")
        until = time.monotonic() + (OTHER_HALF_S if args.ears else START_S)
        while not wanted <= dialogue.online:
            check()
            if time.monotonic() > until:
                raise SystemExit("voice: not online: %s, see %s/*.log" % (
                    ", ".join(sorted(wanted - dialogue.online)), args.run))
            time.sleep(0.1)
        if not args.ears:
            print("web UI: http://127.0.0.1:%d  user admin, password %s" % (WEB_PORT, password), flush=True)
        if args.say and args.on_duck:
            say_to_the_duck(args.say, source, dialogue)
        elif args.say:
            say_all(args.say, args.model, args.run, bus, dialogue)
        else:
            if not deaf:
                print('listening on "%s", for example: "Roboter, geh drei Schritte vor". Ctrl-C ends it' % microphone,
                      flush=True)
            while True:
                check()
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)      # a second Ctrl-C must not leave services behind
        for child in children.values():
            child.terminate()
        for child in children.values():
            try:
                child.wait(5)
            except subprocess.TimeoutExpired:
                child.kill()
        bus.stop()


if __name__ == "__main__":
    main()
