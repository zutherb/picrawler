"""A duck beside the crawler: it hears, sees and is steered as the crawler is, but decides for itself.

    spikes/microduck/sim.sh shadow --web [user@host]

One window (vm/cockpit.py): the simulated duck, and its web UI, logged in. One ssh connection to the
crawler brings its messages and its camera stream. Nothing goes back.

Eyes: the crawler's stream, without anything the crawler recognized in it, becomes the picture of the duck's
sensor (vm/webcam.py: the upright middle, 360x640) and is served as mediad does. The duck's vision service
then runs as on a duck, with the duck's own networks (person, duck) on the simulated NPU (vm/npu.py). Cut to
the full height, the crawler's lens gives 43 x 67 degrees, the duck's has 45 x 73. Heads are blurred
on the crawler, before the picture leaves it, so the duck finds people a little worse than on a duck.

What people tell the crawler goes to the duck as well: sentences, typed requests, gamepad, the web UI's remote
control and stop button. Not what the crawler does about it (that is `sim.sh shadow` without --web): the duck
has its own agent, arbiter and body here. Asked for a bottle, the crawler searches, and the duck answers that
it cannot recognize one. The crawler's speech sensor keeps both microphones open, so not the sound comes
over but the recognized sentences. The duck's replies are printed and shown, not spoken.

The camera stays on the crawler's head: when the duck turns, its picture does not. So it searches in vain for
what is not in front of the crawler. Distance and attitude are the simulated duck's own.
The broker and the web UI listen on 127.0.0.1 only. Closing the window ends it all.
"""
import argparse
import json
import math
import os
import pathlib
import secrets
import signal
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse

from services.body.microduck.shadow import CONNECT_S, parse
from services.common.mqtt import Bus

from . import voice

STATES = ("config/language", "sensor/speech/status")            # retained ones too
ONCE = ("sensor/speech/text", "sensor/speech/wake", "agent/ask", "cmd/stop")
INPUTS = STATES + ONCE + ("sensor/speech/level", "sensor/gamepad/state", "remote/state")
EYES_PORT = 8090             # the crawler's stream, through ssh
NETWORKS = ("person_detect", "duck_detect")
LENS_DEG = (102.0, 67.0)     # the crawler's camera, 16:9 (picrawler role: vision.toml, [camera])
EYES_HEIGHT_CM, EYES_TILT_DEG = 9.0, -1.0      # where it really is, for the distances on the floor
OLD_S = 2.0                  # a picture older than this is none
WIDTH = 50000                # characters of a message, longer ones are cut off and dropped


def user_stop(payload):
    """The crawler's own stops (an obstacle in front of it, a cliff) are not the duck's."""
    return str(payload.get("reason") or "").startswith(("web:", "cli:", "gamepad", "speech"))


class Relay:
    """Hands what people tell the crawler to the duck's broker. Not what the crawler makes of it."""

    def __init__(self, publish, out=print, wall=time.time):
        self.publish, self.out, self._wall = publish, out, wall

    def on_message(self, topic, payload, retained=False):
        if topic not in INPUTS or not isinstance(payload, dict) or (retained and topic not in STATES):
            return
        if topic == "cmd/stop" and not user_stop(payload):
            return
        if "ts" in payload and not retained:
            payload = dict(payload, ts=self._wall())     # live, but by the crawler's clock
        self.publish(topic, payload, 1 if topic in ONCE else 0, retained)
        if topic in ("sensor/speech/text", "agent/ask"):
            self.out("heard    %s" % payload.get("text"))


class Eyes:
    """mediad of a duck whose sensor sees the crawler's stream: answers media.frame with the newest picture."""

    def __init__(self, path, source):
        self.source, self.newest, self.at, self.process = source, None, 0.0, None
        self.stopping = threading.Event()
        eyes = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                if self.rfile.readline(65536):
                    self.wfile.write(eyes.answer())

        class Server(socketserver.ThreadingUnixStreamServer):
            daemon_threads = True

        pathlib.Path(path).unlink(missing_ok=True)
        self.server = Server(str(path), Handler)
        for work in (self.server.serve_forever, self.watch):
            threading.Thread(target=work, name="eyes", daemon=True).start()

    def answer(self):
        from .vm import webcam
        frame = self.newest
        if frame is None or time.monotonic() - self.at > OLD_S:
            return b'{"jsonrpc":"2.0","id":1,"error":{"code":-1,"message":"no picture from the crawler"}}\n'
        return json.dumps({"jsonrpc": "2.0", "id": 1, "result": {
            "width": webcam.WIDTH, "height": webcam.HEIGHT, "bytes": webcam.BYTES, "format": "UYVY", "rotate": 90}}).encode() + b"\n" + frame

    def watch(self):
        from .vm import webcam
        while not self.stopping.is_set():
            self.process = subprocess.Popen(webcam.command(self.source), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                            stderr=subprocess.DEVNULL)
            for frame in iter(lambda: self.process.stdout.read(webcam.BYTES), b""):
                if len(frame) == webcam.BYTES:
                    self.newest, self.at = frame, time.monotonic()
            self.process.wait()
            self.stopping.wait(1.0)          # the stream is not there yet, or the crawler's vision service restarts

    def stop(self):
        self.stopping.set()
        if self.process is not None:
            self.process.kill()
        self.server.shutdown()
        self.server.server_close()


def vision_config(web, models, mqtt):
    """As in the VM (vm/vm.sh voice), with the crawler's lens."""
    from .vm import webcam
    upright = webcam.HEIGHT / webcam.WIDTH * 9 / 16             # share of the 16:9 picture's width
    hfov = 2 * math.degrees(math.atan(math.tan(math.radians(LENS_DEG[0] / 2)) * upright))
    return {"mqtt": mqtt, "vision": {"rest_rate_hz": 0},
            "camera": {"source": "mediad", "socket": str(web / "media.sock"), "fps": 5, "stream_fps": webcam.FPS,
                       "size": [webcam.HEIGHT, webcam.WIDTH]},
            "stream": {"host": "127.0.0.1", "port": urllib.parse.urlsplit(voice.VIDEO).port},
            "privacy": {"blur_faces": False},          # the crawler did it
            "detect": {"model": [str(models / (name + ".rknn")) for name in NETWORKS], "threshold": 0.4},
            "floor": {"enabled": False, "flow": False, "place": False},
            "geometry": {"hfov_deg": round(hfov, 1), "vfov_deg": LENS_DEG[1], "height_cm": EYES_HEIGHT_CM, "tilt_deg": EYES_TILT_DEG}}


def crawler_command(host):
    topics = " ".join("'%s'" % topic for topic in INPUTS)
    return ["ssh", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=2", "-o", "ServerAliveCountMax=2",
            "-L", "127.0.0.1:%d:127.0.0.1:8081" % EYES_PORT, host, "picrawler mqtt --width %d %s" % (WIDTH, topics)]


def configs(run, web, password, models):
    """The duck's services, as voice.py starts them, with eyes and the web UI."""
    every = voice.configs(run, "", "")
    modules = {name: every[name] for name in (
        "services.body", "services.sensor_ultrasonic", "services.sensor_imu", "services.arbiter", "services.agent")}
    modules["services.vision"] = vision_config(web, models, every["services.body"]["mqtt"])
    names = [name.split(".")[1] for name in modules] + ["web"]
    modules["services.web"] = voice.web_config(web, every["services.body"]["mqtt"], password, names)
    return modules


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=pathlib.Path, required=True, help="folder with the simulator's sockets")
    parser.add_argument("--cockpit", nargs="+", required=True, metavar="ARG", help="python, cockpit.py's state port and scene")
    parser.add_argument("--models", type=pathlib.Path, required=True, help="the duck's networks, .rknn and .onnx")
    parser.add_argument("--npu", type=pathlib.Path, required=True, help="folder with the simulated librknnrt.so")
    parser.add_argument("--crawler", default="picrawler@picrawler.local")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, voice.end_like_ctrl_c)

    web = args.run / "web"                   # the simulator has a body.log and a body.pid of its own
    web.mkdir(mode=0o700, exist_ok=True)
    password = secrets.token_urlsafe(9)
    login = web / "web-login.txt"
    login.unlink(missing_ok=True)
    for old in web.glob("web.db*"):          # the log of the last run
        old.unlink()
    env = dict(os.environ, PATH="%s:%s" % (voice.pretend_systemd(web), os.environ["PATH"]))
    env.update(DYLD_LIBRARY_PATH=str(args.npu), LD_LIBRARY_PATH=str(args.npu))

    def out(text):
        print(text, flush=True)

    voice.start_broker()
    bus = Bus({"mqtt": {"host": "127.0.0.1", "port": voice.PORT}}, "picrawler-mirror", "sim/status")
    relay = Relay(bus.publish, out)
    children, eyes, running = {}, None, [None]

    def child(name, command, **kw):
        with open(web / ("%s.log" % name), "w") as errors:
            children[name] = subprocess.Popen(command, cwd=voice.REPO, env=env, stdin=subprocess.DEVNULL,
                                              **dict({"stdout": errors, "stderr": errors}, **kw))
        return children[name]

    def copy(lines):
        for line in lines:
            message = parse(line)
            if message is not None:
                relay.on_message(*message)

    def duck(suffix, payload, retain):
        """What the duck makes of it, for the terminal."""
        if retain or not isinstance(payload, dict):
            return
        if suffix == "agent/reply" and not payload.get("partial"):
            out("duck     says: %s" % payload.get("text"))
        elif suffix in ("event/rejected", "arbiter/rejected", "event/stop"):
            out("duck     %s: %s" % ("stops" if suffix == "event/stop" else "refuses", payload.get("reason")))
        elif suffix == "state/motion":
            name = payload.get("name") if payload.get("status") == "running" else None
            if name != running[0] and name:
                out("duck     %s" % name)
            running[0] = name

    def simulator():
        try:
            os.kill(int((args.run / "robotd.pid").read_text()), 0)
            return True
        except (OSError, ValueError):
            return False

    try:
        bus.on_message = duck
        for topic in ("agent/reply", "event/#", "arbiter/rejected", "state/motion"):
            bus.subscribe(topic)
        bus.start()
        python, port, scene = args.cockpit
        npu = child("npu", [python, "-u", str(voice.REPO / "spikes/microduck/vm/npu.py"), str(args.models)])
        eyes = Eyes(web / "media.sock", "http://127.0.0.1:%d/stream.mjpg" % EYES_PORT)
        until = time.monotonic() + CONNECT_S
        while "networks" not in (web / "npu.log").read_text() and npu.poll() is None and time.monotonic() < until:
            time.sleep(0.1)
        for module, tables in configs(args.run, web, password, args.models).items():
            name = module.split(".")[1]
            path = web / ("%s.toml" % name)
            path.write_text(voice.toml(tables), encoding="utf-8")
            child(name, [sys.executable, "-u", "-m", module, "--config", str(path)])
        (web / "pids.json").write_text(json.dumps({name: c.pid for name, c in children.items()}))
        crawler = child("crawler", crawler_command(args.crawler), stdout=subprocess.PIPE, text=True)
        threading.Thread(target=copy, args=(crawler.stdout,), name="crawler", daemon=True).start()
        window = child("cockpit", [python, "-u", str(voice.REPO / "spikes/microduck/vm/cockpit.py"), "--state", port, "--scene", scene,
                                   "--broker", str(voice.PORT), "--web", "http://127.0.0.1:%d" % voice.WEB_PORT, "--login", str(login)])
        login.write_text(password + "\n")
        out("mirror: the duck hears and sees what the crawler does; web UI http://127.0.0.1:%d, user admin, password in %s" % (voice.WEB_PORT, login))
        while window.poll() is None:
            for name, process in children.items():
                if process.poll() is not None and process is not window:
                    raise SystemExit("mirror: %s ended, see %s" % (name, web / ("%s.log" % name)))
            if not simulator():          # sim.sh stop in another terminal
                raise SystemExit("mirror: the simulator ended")
            time.sleep(0.5)
        out("mirror: the window was closed")
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)      # a second Ctrl-C must not leave anything behind
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        for process in children.values():
            process.terminate()
        for process in children.values():
            try:
                process.wait(5)
            except subprocess.TimeoutExpired:
                process.kill()
        if eyes is not None:
            eyes.stop()
        bus.stop()
        login.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
