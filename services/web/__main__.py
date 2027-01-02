"""Web service: login, live video, object log, emergency stop, admin.

    python -m services.web --config /etc/picrawler/web.toml [--fake [--demo recording.zip]]

--fake without an [mqtt] section runs without broker, Bluetooth and
systemd: random detections, a fake gamepad and a test card stream, so the
UI can be developed on a laptop. --demo replays a recording from
learned_locomotion/demo_kitchen.py instead (camera, detections, rolling map).
"""
import asyncio
import ipaddress
import math
import random
import signal
import ssl
import time

from aiohttp import web

from services.arbiter.arbiter import GestureGoals
from services.arbiter.gestures import Gestures
from services.common import config
from services.common.mqtt import encode, make_bus
from services.vision.inference import FakeDetector

from .app import Hub, WebApp
from .auth import RateLimiter, Sessions, Users
from .bluetooth import Bluetoothctl, FakeBluetooth
from .metrics import FakeSampler, MetricsHistory, Sampler
from .monitor import MqttMonitor
from .redirect import redirect_app
from .sightings import SightingTracker
from .state import LiveState
from .store import LogStore
from .system import FakeSystem, System
from .system import _run as run_command

# Everything under the robot's prefix: the state needs a few topics, the
# MQTT debug page shows all of them (read-only).
SUBSCRIPTIONS = ("#",)
TICK_S = 0.2


def split_listen(listen):
    host, _, port = listen.rpartition(":")
    return host.strip("[]") or "0.0.0.0", int(port)


def check_listen(http_cfg):
    host, port = split_listen(http_cfg.get("listen", "127.0.0.1:8080"))
    local = host in ("localhost",) or (host != "0.0.0.0" and ipaddress.ip_address(host).is_loopback)
    if not local and not http_cfg.get("cert") and not http_cfg.get("allow_plaintext", False):
        raise SystemExit("web: refusing to serve passwords over plain HTTP on %s. "
                         "Set http.cert/http.key, or http.allow_plaintext = true to accept it." % host)
    return host, port


def check_redirect(http_cfg):
    """(host, port) of the plain-HTTP redirect listener, or None."""
    listen = http_cfg.get("redirect_listen")
    if not listen:
        return None
    if not http_cfg.get("cert"):
        raise SystemExit("web: http.redirect_listen needs HTTPS (http.cert and http.key)")
    return split_listen(listen)


class FakeFeed:
    """Plays the rest of the robot for --fake runs without a broker."""

    def __init__(self, bus, state, monitor):
        self.bus = bus
        self.state = state
        self.monitor = monitor
        self.detector = FakeDetector()
        self.mode = "detect"
        self.blur_faces = True
        self.agent_language = "de"
        self.agent_brain = "auto"
        self.learned = {"hammer": 10}
        bus.publish = self.publish

    def publish(self, suffix, payload, qos=0, retain=False):
        self.monitor.record(suffix, encode(payload).encode(), retain, qos, time.time())
        if suffix == "cmd/stop":
            self.inject("event/stop", {"reason": payload.get("reason"), "sit": payload.get("sit"), "ts": time.time()})
        elif suffix == "remote/state":
            self.remote_step(payload)
        elif suffix == "map/scan":
            asyncio.get_running_loop().create_task(self.fake_scan(payload.get("user")))
        elif suffix == "agent/ask":
            self.inject("agent/reply", {"text": "(fake) Okay: %s" % payload.get("text"), "request": payload.get("text"),
                                        "source": payload.get("user"), "brain": "fake", "seconds": 0.1,
                                        "ts": time.time()})
        elif suffix == "config/microphone":
            self.mic_mode = payload.get("mode", "auto")
            self.mic_volume = payload.get("volume", self.mic_volume)
            self.speech_status()
        elif suffix == "config/language":
            self.agent_language = payload.get("language", self.agent_language)
            self.agent_status()
        elif suffix == "config/brain":
            self.agent_brain = payload.get("brain", self.agent_brain)
            self.agent_status()
        elif suffix == "vision/privacy":
            self.blur_faces = payload.get("blur_faces") is True
            self.vision_status()
        elif suffix == "vision/imprint":
            if payload.get("action") == "learn":
                name = payload["name"].lower()
                self.learned[name] = self.learned.get(name, 0) + 10
            else:
                self.learned.pop(payload.get("name"), None)
            self.imprint_status()
        elif suffix == "vision/mode":
            if payload.get("mode") in ("detect", "pose", "off"):
                self.mode = payload["mode"]
            self.vision_status(error=None if payload.get("mode") in ("detect", "pose", "off")
                               else "mode %s is not implemented yet" % payload.get("mode"))

    def speech_status(self):
        self.inject("sensor/speech/status", {"status": "online", "recording": True, "mode": self.mic_mode,
                                             "volume": self.mic_volume,
                                             "listening": self.mic_mode != "off",
                                             "microphones": {"usb": {"device": "Fake USB microphone", "ok": True},
                                                             "hat": {"device": "Fake Fusion HAT+ microphone",
                                                                     "ok": True}}})
        level = {"usb": {"rms_db": -52.0, "peak_db": -40.0, "noise_db": -58.5, "threshold_db": -52.5},
                 "hat": {"rms_db": -47.0, "peak_db": -38.0, "noise_db": -49.0, "threshold_db": -43.0}}
        self.inject("sensor/speech/level", dict(level["usb"], mics=level, ts=time.time()))

    def imprint_status(self):
        self.inject("sensor/vision/imprint", {"objects": [{"name": n, "views": v} for n, v in sorted(self.learned.items())],
                                              "learning": None, "progress": None, "error": None, "available": True})

    def agent_status(self):
        self.inject("agent/status", {"status": "online", "busy": False, "brains": ["fake"],
                                     "brain_mode": self.agent_brain,
                                     "brain_choices": ["auto", "functiongemma", "chat", "litert-lm"],
                                     "language": self.agent_language, "languages": ["de", "en"], "preset": "de"})

    def remote_step(self, payload):
        """Pretend the arbiter and body ran one step for the remote (mock only)."""
        name = payload.get("action")
        x, y = payload.get("x", 0), payload.get("y", 0)
        if not name and max(abs(x), abs(y)) >= 0.5:
            name = ("forward" if y < 0 else "backward") if abs(y) >= abs(x) else ("turn right" if x > 0 else "turn left")
        if name:
            self.inject("state/motion", {"status": "running", "name": name, "priority": "goal", "queue_len": 0})
            asyncio.get_running_loop().call_later(
                0.6, self.inject, "state/motion", {"status": "idle", "name": name, "priority": "goal", "queue_len": 0})

    async def fake_scan(self, user, turns=16, turn_deg=22.5, hfov=53.5, bands=24):
        """Pretend the arbiter scanned a room (mock only): walls, a chair, a thin
        table leg the ultrasonic misses but the camera's floor edge finds."""
        from services.arbiter.scan import map_payload

        def square(x, y, half):
            return [((x - half, y - half), (x + half, y - half)), ((x + half, y - half), (x + half, y + half)),
                    ((x + half, y + half), (x - half, y + half)), ((x - half, y + half), (x - half, y - half))]

        walls = [((-90, -70), (-90, 140)), ((-90, 140), (120, 140)), ((120, 140), (120, -70)),
                 ((120, -70), (-90, -70))] + square(45, 65, 15)
        leg = square(-40, 60, 2.5)
        chair = (45, 65)

        def distance(heading, segments, limit):
            # ray from the robot; heading 0 = +y (ahead), positive = to the left (-x)
            dx, dy = -math.sin(math.radians(heading)), math.cos(math.radians(heading))
            best = None
            for (x1, y1), (x2, y2) in segments:
                ex, ey = x2 - x1, y2 - y1
                den = dx * ey - dy * ex
                if abs(den) < 1e-9:
                    continue
                t = (x1 * ey - y1 * ex) / den
                u = (x1 * dy - y1 * dx) / den
                if t > 0 and 0 <= u <= 1:
                    best = t if best is None else min(best, t)
            return None if best is None or best > limit else round(best + random.uniform(-2, 2), 1)

        chair_heading = math.degrees(math.atan2(-chair[0], chair[1])) % 360
        chair_cm = math.hypot(*chair) - 15
        samples, floor, objects = [], [], []

        def show(status):
            self.inject("map/local", map_payload(samples, status, turns, turn_deg, time.time(), user=user,
                                                 floor=floor, objects=objects), True)

        show("scanning")
        for i in range(turns):
            self.inject("state/motion", {"status": "running", "name": "turn left", "priority": "goal", "queue_len": 0})
            await asyncio.sleep(0.5)
            self.inject("state/motion", {"status": "idle", "name": "turn left", "priority": "goal", "queue_len": 0})
            heading = i * turn_deg
            samples.append((heading, distance(heading, walls, 200)))
            for b in range(bands):
                bearing = hfov / 2 - hfov * (b + 0.5) / bands
                floor.append((round((heading + bearing) % 360, 1), distance(heading + bearing, walls + leg, 150)))
            if abs((chair_heading - heading + 180) % 360 - 180) < hfov / 2:
                objects.append({"label": "chair", "heading_deg": round(chair_heading, 1),
                                "cm": round(chair_cm + random.uniform(-3, 3), 1), "score": round(random.uniform(0.6, 0.9), 2)})
            show("done" if i == turns - 1 else "scanning")

    def fake_room(self, cell=5, half=36):
        """An explored room of 3.4 x 2.6 m with a cupboard and a table (mock only)."""
        def cell_at(x, y):
            if not (-34 <= x < 34 and -26 <= y < 26):
                return "?"
            wall = x in (-34, 33) or y in (-26, 25)
            cupboard, table_leg = x < -24 and y > 12, x in (12, 24) and y in (2, 12)
            return "#" if wall or cupboard or table_leg else "."

        grid = ["".join(cell_at(c - half, half - 1 - r) for c in range(2 * half)) for r in range(2 * half)]
        voxels = [[c, r, level] for r, row in enumerate(grid) for c, ch in enumerate(row)
                  if ch == "#" and -34 < c - half < 33 and -26 < half - 1 - r < 25
                  for level in range(12 if c - half < 0 else 7)]
        self.inject("map/room", {"status": "room", "name": "home", "grid": grid, "cell_cm": cell, "radius_cm": half * cell,
                                 "heading_deg": 0.0, "free_m2": round(sum(r.count(".") for r in grid) * cell ** 2 / 1e4, 2),
                                 "objects": [{"label": "table", "heading_deg": 292.0, "cm": 97.0}],
                                 "voxels": voxels, "voxel_cm": 10, "ts": time.time()}, retain=True)
        self.inject("map/rooms", {"rooms": [{"name": "Küche", "x_cm": 0, "y_cm": 0, "radius_cm": 170, "free_m2": 8.0}],
                                  "current": "Küche"}, retain=True)

    def inject(self, suffix, payload, retain=False):
        self.monitor.record(suffix, encode(payload).encode(), retain, 0, time.time())
        self.state.on_message(suffix, payload, retain)

    def vision_status(self, error=None):
        self.inject("sensor/vision/status", {"status": "online", "mode": self.mode, "tpu": True, "fps": 10.0, "accelerator": "Hailo-10H",
                                             "inference_ms": 9.1, "error": error,
                                             "blur_faces": self.blur_faces, "faces": 1 if self.blur_faces else None,
                                             "camera": {"hfov_deg": 102.0, "vfov_deg": 67.0, "height_cm": 9.0, "tilt_deg": -1.0,
                                                        "body_width_cm": 25.0, "body_height_cm": 16.0}})

    def fake_depth(self):
        """The vision service's fake depth grid (needs numpy, skipped without)."""
        if getattr(self, "_depth", None) is None:
            try:
                from services.vision.depth import FakeDepth
            except ImportError:
                self._depth = False
                return
            self._depth = FakeDepth()
        if self._depth:
            self.inject("sensor/vision/depth", self._depth.estimate(None, None, time.monotonic()))

    def display_frame(self, t):
        try:
            from services.display.render import frame_payload, render
        except ImportError:
            return
        battery = self.state.snapshot.get("battery")
        # CPU sweeps up to 99 % so the warning/critical icons show up too
        info = {"cpu": 20 + (t // 10 * 9) % 80, "ram": 31.5, "sd": 42.0, "nvme": 9.0, "wifi": ("wlan0", 78, -55),
                "ip": "192.168.178.42", "temp": 52, "bluetooth": ("connected", 1), "battery": battery}
        try:
            image = render(info, page=t // 30, blink=(t // 10) % 2 == 1)
        except Exception:      # Pillow missing in this environment
            return
        self.inject("display/frame", dict(frame_payload(image), ts=time.time()), retain=True)

    async def run(self, demo=None):
        if demo is not None:
            asyncio.ensure_future(demo.run(self.inject))
        self.inject("status", {"status": "online"}, retain=True)
        self.inject("arbiter/status", {"status": "online"}, retain=True)
        self.inject("display/status", {"status": "online"}, retain=True)
        self.inject("state/motion", {"status": "idle", "queue_len": 0})
        self.inject("sensor/ultrasonic/status", {"status": "online"})
        self.mic_mode = "auto"
        self.mic_volume = 100
        self.speech_status()
        self.inject("sensor/gamepad/status", {"status": "online", "connected": True, "name": "Fake gamepad"})
        self.agent_status()
        self.imprint_status()
        self.inject("sensor/imu/status", {"status": "online"}, retain=True)
        self.vision_status()
        self.fake_room()
        try:
            from services.vision.pose import FakePose
            pose, gestures = FakePose(), GestureGoals.ACTIONS
        except ImportError:    # numpy missing in this environment
            pose = None
        tracker = Gestures()
        from services.sensor_imu.bno08x import FakeImu
        from services.sensor_imu.attitude import Attitude
        imu, attitude = FakeImu(), Attitude()
        t = 0
        while True:
            await asyncio.sleep(0.1)
            t += 1
            if self.mode == "detect" and demo is None:
                objects, _ = self.detector.detect(None)
                self.inject("sensor/vision/detections", {"frame_ts": time.time(), "objects": objects})
            if self.mode in ("detect", "pose") and demo is None and pose is not None:
                keypoints = pose.estimate(None)[0]
                self.inject("sensor/vision/pose", {"frame_ts": time.time(), "score": 0.8, "keypoints": keypoints})
                found = tracker.feed(keypoints, time.monotonic())
                if found:
                    self.inject("arbiter/gesture", {"gesture": found, "action": gestures[found], "ts": time.time()})
            if t % 50 == 0:
                volts = round(max(6.5, 8.1 - t / 3000), 2)
                self.inject("state/battery", {"present": True, "voltage": volts, "percent": round((volts - 6.4) / 2 * 100),
                                              "level": "ok" if volts >= 7.0 else "low"}, retain=True)
            if t % 10 == 0:
                self.display_frame(t)
            if t % 2 == 0:
                self.inject("sensor/imu/attitude", dict(attitude.message(*imu.read()), ts=time.time()))
            if t % 5 == 0:
                if demo is None:
                    self.inject("sensor/ultrasonic/distance", {"cm": round(40 + 25 * random.random(), 1)})
                    self.fake_depth()
                self.inject("sensor/gamepad/state", {"x": 0.0, "y": 0.0, "buttons": []})


async def serve(cfg, fake, demo_path=None):
    http_cfg = cfg.get("http", {})
    host, port = check_listen(http_cfg)
    redirect = check_redirect(http_cfg)
    users = Users(cfg.get("users", {}))
    if not len(users):
        raise SystemExit("web: no users configured ([users.<name>] with role and password_hash)")
    log_cfg = cfg.get("log", {})
    store = LogStore(log_cfg.get("path", "/var/lib/picrawler/web/log.db"),
                     retention_days=log_cfg.get("retention_days", 7), max_entries=log_cfg.get("max_entries", 10000))
    tracker = SightingTracker(min_score=log_cfg.get("min_score", 0.5), start_frames=log_cfg.get("start_frames", 3),
                              end_after_s=log_cfg.get("end_after_s", 2.0))
    hub = Hub()
    debug_hub = Hub()
    state = LiveState(store, tracker, hub.push)
    if fake and not cfg.get("speech", {}).get("archive_dir"):
        import tempfile
        from .utterances import make_demo
        demo_dir = tempfile.mkdtemp(prefix="picrawler-speech-")
        make_demo(demo_dir)
        cfg = dict(cfg, speech={"archive_dir": demo_dir})
        print("web: demo speech archive in %s" % demo_dir)
    monitor = MqttMonitor(lambda message: debug_hub.push("mqtt", message))
    units = cfg.get("system", {}).get("units", [])

    bus = make_bus(cfg, "picrawler-web", "web/status", fake=fake)
    feed = FakeFeed(bus, state, monitor) if fake and "mqtt" not in cfg else None
    demo = None
    if demo_path:
        if feed is None:
            raise SystemExit("web: --demo needs --fake and no [mqtt] section")
        from .demo import DemoPlayer
        demo = DemoPlayer(demo_path)
        print("web: replaying %s (%d frames)" % (demo_path, len(demo.events)))
    loop = asyncio.get_running_loop()
    for topic in SUBSCRIPTIONS:
        bus.subscribe(topic, qos=0)
    bus.on_message = lambda suffix, payload, retain: loop.call_soon_threadsafe(state.on_message, suffix, payload, retain)
    bus.on_raw = lambda suffix, raw, retain, qos: loop.call_soon_threadsafe(
        monitor.record, suffix, raw, retain, qos, time.time())
    bus.on_connect = lambda: bus.publish_status("online")

    webapp = WebApp(cfg, users, Sessions(), RateLimiter(), state, hub, bus,
                    FakeBluetooth() if fake else Bluetoothctl(),
                    FakeSystem(units) if fake else System(units), store, fake=fake,
                    monitor=monitor, debug_hub=debug_hub)
    if demo is not None:
        webapp.demo = demo
    metrics_cfg = cfg.get("metrics", {})
    facts = lambda: state.snapshot      # noqa: E731
    period_s = metrics_cfg.get("period_s", 5.0)
    sampler = FakeSampler(facts) if fake else Sampler(run_command, facts, mic=state.recent_mic,
                                                      mic_window_s=max(period_s, 2.5),
                                                      current=state.recent_current)
    webapp.metrics = MetricsHistory(sampler, period_s=period_s,
                                    keep_s=metrics_cfg.get("keep_minutes", 60) * 60,
                                    on_sample=lambda s: hub.push("metrics", s))
    for rec_id in webapp.recorder.recover():
        print("web: recovered recording %s after a crash" % rec_id)
    # live streams (MJPEG, SSE) never end by themselves: do not wait the
    # default 60 s for them on shutdown, systemd kills after stop_timeout
    runner = web.AppRunner(webapp.build(), access_log=None, shutdown_timeout=1.0)
    await runner.setup()
    ssl_ctx = None
    if http_cfg.get("cert"):
        ssl_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        ssl_ctx.load_cert_chain(http_cfg["cert"], http_cfg.get("key"))
    await web.TCPSite(runner, host, port, ssl_context=ssl_ctx).start()
    redirect_runner = None
    if redirect:
        redirect_runner = web.AppRunner(redirect_app(port), access_log=None, shutdown_timeout=1.0)
        await redirect_runner.setup()
        await web.TCPSite(redirect_runner, *redirect).start()
        print("web: redirecting http://%s:%d to https" % redirect)

    bus.start()
    tasks = [asyncio.ensure_future(feed.run(demo))] if feed else []
    tasks.append(asyncio.ensure_future(webapp.metrics.run()))
    stopping = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stopping.set)
    print("web: listening on %s://%s:%d%s" % ("https" if ssl_ctx else "http", host, port, " (fake)" if fake else ""))
    while not stopping.is_set():
        state.tick()
        try:
            await asyncio.wait_for(stopping.wait(), TICK_S)
        except asyncio.TimeoutError:
            pass
    if webapp.recorder.active:
        await webapp.recorder.stop("web service stopped")
    for task in tasks:
        task.cancel()
    # stop deliveries first, let already scheduled ones run, then close the store
    bus.on_message = None
    bus.on_raw = None
    bus.stop()
    await asyncio.sleep(0.1)
    await runner.cleanup()
    if redirect_runner:
        await redirect_runner.cleanup()
    store.close()


def main():
    parser = config.arg_parser("PiCrawler web service")
    parser.add_argument("--demo", help="with --fake: replay a recording from learned_locomotion/demo_kitchen.py")
    args = parser.parse_args()
    asyncio.run(serve(config.load(args.config), args.fake, args.demo))


if __name__ == "__main__":
    main()
