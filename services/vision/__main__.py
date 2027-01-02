"""Vision service: owns the camera and the Coral TPU.

    python -m services.vision --config /etc/picrawler/vision.toml [--fake]

Streams MJPEG on 127.0.0.1 (the web service proxies it with login) and
publishes facts under sensor/vision/*: detections (with bearing and floor
distance per object) and, independent of the mode, the free floor ahead
(sensor/vision/floor) and how far the floor moved between frames
(sensor/vision/flow, flow.py: odometry for the mapper). With [depth] on, a
depth network on the Edge TPU adds an 8 x 8 ToF-like grid
(sensor/vision/depth, depth.py) and, once a second ([depth]
points_rate_hz), a 32 x 32 point cloud from the same map for the mapper's
3D room (sensor/vision/points), and a coarse place descriptor lets the
mapper recognize where it is after a restart (sensor/vision/place,
place.py). Modes: detect (objects, and while a person is among them also
body keypoints on sensor/vision/pose, pose.py; gestures are the arbiter's
business); pose (keypoints only, no objects); off.
With [imprint] (Hailo only) it also learns objects shown to it (vision/imprint,
imprint.py) and reports them among the detections with "learned": true.

Faces are blurred in the stream before encoding, in every mode, while
[privacy] blur_faces is on (default); vision/privacy switches it at run
time. Without a working face detector the stream is blanked instead.

To save the battery the networks look only [vision] rest_rate_hz times a
second once the robot stood still for rest_after_s with nobody in view and
nobody watching the stream (Rest). In between the CPU checks watch_rate_hz
times a second whether anything moves in the picture (change.py) and wakes
them at once: it may be somebody whose pose is wanted.
"""
import os
import signal
import math
import threading
import time

from services.common import config
from services.common.mqtt import make_bus

from . import floor
from .camera import FakeCamera, FrameBuffer, PiCamera, pick_profile, sensor_names
from .geometry import CameraGeometry, locate
from .inference import DetectorUnavailable, FakeDetector, FakeFaceDetector, make_detector
from .privacy import FaceBlur, Letterbox
from .stream import StreamServer

MODES = ("detect", "pose", "off")
STATUS_TOPIC = "sensor/vision/status"
STATUS_EVERY_S = 2.0
CARD_STATS_EVERY_S = 10.0
POSE_TOPIC = "sensor/vision/pose"
DEPTH_TOPIC = "sensor/vision/depth"      # depth.TOPIC; depth.py needs numpy, imported on demand
POINTS_TOPIC = "sensor/vision/points"    # depth.POINTS_TOPIC: the denser cloud for the 3D room
IMPRINT_TOPIC = "sensor/vision/imprint"  # imprint.TOPIC; imprint.py needs numpy
IMU_TOPIC = "sensor/imu/attitude"
ATTITUDE_FRESH_S = 0.5
ECHO_TOPIC = "sensor/ultrasonic/distance"  # anchors the depth scale (depth.echo_anchor)
ECHO_FRESH_S = 0.4
MOTION_TOPIC = "state/motion"            # retained: is the robot standing still
WAKE_S = 1.0                             # a viewer waits at most this long for the first look
# While a pose is followed it gets every frame and the others take turns: the
# Edge TPU holds one network at a time, and each change costs about 15 ms.
FACES_EVERY_S = 0.15     # well below [privacy] hold_s
OBJECTS_EVERY_S = 0.25
# The detector failing this long does not recover by itself (the Hailo's
# connection is gone after another process of its group died): start over.
GIVE_UP_S = 10.0
FEW_LABELS = 10


def small_frame(rgb):
    """Half the size (2x2 means) of a frame made for a 640x640 detector; floor, flow and place need no more."""
    if rgb is None or min(rgb.shape[:2]) < 500:
        return rgb
    h, w = rgb.shape[0] // 2 * 2, rgb.shape[1] // 2 * 2
    a = rgb[:h, :w].astype("uint16")
    return ((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) // 4).astype("uint8")


class Rest:
    """When may the networks slow down? rate_hz 0: never. Every busy() starts the wait again.
    watch_rate_hz: how often pause() looks for movement meanwhile, 0 = not at all."""

    def __init__(self, rate_hz=0.0, after_s=30.0, clock=time.monotonic, watch_rate_hz=0.0):
        self.every_s = 1.0 / rate_hz if rate_hz > 0 else None
        self.watch_s = 1.0 / watch_rate_hz if watch_rate_hz > 0 else None
        self.after_s = after_s
        self._clock = clock
        self._still = False               # until the body says so
        self._busy_at = clock()
        self._wake = threading.Event()
        self.resting = False

    def motion(self, payload):
        self._still = payload.get("status") in ("idle", "error") and not payload.get("queue_len")
        self.busy()

    def busy(self):
        self._busy_at = self._clock()
        self.resting = False
        self._wake.set()

    def pause(self, moved=None):
        """Inference thread, before a frame: wait if resting; busy() ends the wait at once,
        and so does moved() returning True. Returns True in that case."""
        self._wake.clear()
        self.resting = (self.every_s is not None and self._still
                        and self._clock() - self._busy_at >= self.after_s)
        if not self.resting:
            return False
        if moved is None or self.watch_s is None:
            self._wake.wait(self.every_s)
            return False
        until = time.monotonic() + self.every_s
        while not self._wake.wait(max(0.0, min(self.watch_s, until - time.monotonic()))):
            if moved():
                self.busy()
                return True
            if time.monotonic() >= until:
                break
        return False


class Vision:
    def __init__(self, bus, camera, buffer, detector_factory, cfg, floor_cfg=None, geometry_cfg=None,
                 face_factory=None, privacy_cfg=None, aspect=16 / 9, depth_factory=None, depth_cfg=None,
                 pose_factory=None, pose_cfg=None, imprint_factory=None):
        self.bus = bus
        self.camera = camera
        self.buffer = buffer
        self.detector_factory = detector_factory
        self.max_rate_hz = cfg.get("max_rate_hz", 10)
        self.mode = cfg.get("mode", "detect")
        self.rest = Rest(cfg.get("rest_rate_hz", 0.0), cfg.get("rest_after_s", 30.0),
                         watch_rate_hz=cfg.get("watch_rate_hz", 0.0))
        self._change = None               # change.py, made at the first rest; needs numpy
        self._awake = True                # since the last look for movement
        self._woken_at = None             # by movement
        self._people_at = None
        self.viewers = lambda: 0          # function: open streams (StreamServer.viewers)
        self._looked = threading.Event()  # the face detection ran since the last viewer came
        self.detector = None
        self.pose_factory = pose_factory
        self.pose = None
        pose_cfg = pose_cfg or {}
        self.pose_auto = pose_cfg.get("auto", True) and pose_factory is not None    # mode detect: look for poses too
        self.pose_hold_s = pose_cfg.get("hold_s", 3.0)     # the detector loses people for single frames
        self.pose_ms = None
        self.pose_every_s = 1.0 / pose_cfg.get("rate_hz", 20.0)     # more than the camera's 15 fps: every frame
        self._person = None               # box of the person whose pose is followed
        self._person_at = None            # when the detector last saw somebody
        self._pose_at = 0.0
        self._faces_at = self._objects_at = float("-inf")    # last runs
        self.errors = {}                  # step -> message, until that step works again
        self._failing_since = None        # the object detector raises since then
        self.inference_ms = None
        self._lock = threading.Lock()
        self._last_published = 0.0
        self._fps_frames = 0
        self._fps_t = time.monotonic()
        self.fps = 0.0
        # TPU load: the Edge TPU has no utilization counter, so the time spent
        # in inference (objects + faces) per wall-clock second stands in for it
        self._tpu_busy_s = 0.0
        self._tpu_runs = 0
        self._tpu_t = time.monotonic()
        self.tpu_busy = None              # percent over the last status period
        self.inferences_hz = None
        self.card_stats = None            # function: temperature and memory of a Hailo (hailo.card_stats)
        self._card = {}
        self._card_at = float("-inf")
        self.face_ms = None
        floor_cfg = floor_cfg or {}
        self.floor_enabled = floor_cfg.get("enabled", True)
        self.floor_every_s = 1.0 / floor_cfg.get("rate_hz", 2.0)
        self.floor_bins = floor_cfg.get("bins", 24)
        self.floor_max_cm = floor_cfg.get("max_cm", 150.0)
        self._floor_at = 0.0
        # floor motion between frames (flow.py), the mapper's odometry; needs numpy only
        self.flow_enabled = floor_cfg.get("flow", True)
        self.flow_every_s = 1.0 / floor_cfg.get("flow_rate_hz", 5.0)
        self._flow = None
        self._flow_at = 0.0
        # place descriptor for the mapper's recognition (place.py), needs numpy only
        self.place_enabled = floor_cfg.get("place", True)
        self.place_every_s = 1.0 / floor_cfg.get("place_rate_hz", 1.0)
        self._place_at = 0.0
        self._geometry_cfg = geometry_cfg or {}
        self._geometry = None             # built for the first frame's size
        # depth grid (depth.py): shares the TPU with the detectors, so at a low rate
        depth_cfg = depth_cfg or {}
        self.depth_factory = depth_factory
        self.depth = None
        self.depth_error = None
        self.depth_ms = None
        self.depth_every_s = 1.0 / depth_cfg.get("rate_hz", 2.0)
        self._depth_at = 0.0
        # the denser point cloud for the mapper's 3D room (sensor/vision/points); 0 = off
        points_hz = float(depth_cfg.get("points_rate_hz", 1.0))
        self.points_every_s = 1.0 / points_hz if points_hz > 0 else None
        self._points_at = 0.0
        self._attitude = None             # (roll, pitch, monotonic time) of the body, from the IMU
        self._echo = None                 # (cm, monotonic time) of the last ultrasonic reading
        # learned objects (imprint.py): one cut-out per frame next to everything else
        self.imprint_factory = imprint_factory
        self.imprint = None
        self.imprint_error = None
        self._things = []                 # boxes the object detector found, without people
        self._imprint_turn = False
        privacy_cfg = privacy_cfg or {}
        self.face_factory = face_factory
        self.face_detector = None
        self.face_error = None
        self.aspect = aspect
        self._letterbox = None
        self._object_letterbox = None
        self.blur = FaceBlur(enabled=privacy_cfg.get("blur_faces", True),
                             margin=privacy_cfg.get("margin", 0.3), hold_s=privacy_cfg.get("hold_s", 0.5),
                             stale_s=privacy_cfg.get("stale_s", 1.0), block=privacy_cfg.get("block", 16),
                             people=privacy_cfg.get("blur_people", True), aspect=aspect)

    # --- errors ---

    @property
    def error(self):
        """What is wrong right now, or None."""
        return "; ".join(list(self.errors.values())) or None      # list(): other threads change the dict

    def attempt(self, step, what, run, *args):
        """run(*args); an exception becomes the error of this step instead of ending the loop.
        run returns True when it did its work: only then is an earlier error over, a step that
        was not due yet proves nothing. Returns False after an exception."""
        try:
            if run(*args):
                self.errors.pop(step, None)
            return True
        except Exception as e:      # a bad frame must not stop the other steps
            self.errors[step] = "%s failed: %s" % (what, e)
            return False

    # --- mode ---

    def set_mode(self, mode):
        with self._lock:
            if mode not in MODES:
                self.errors["mode"] = "unknown mode %r" % (mode,)
                return False
            if mode == "pose" and not self._load_pose():
                return False              # stays in the mode it was in
            self.mode = mode
            self.errors.clear()
            if mode == "detect" and self.detector is None:
                self._load_detector()
            if mode == "detect" and self.pose_auto and self.detector is not None:
                self.pose_auto = self._load_pose()     # now and not at the first person: loading takes a while
        self.publish_status()
        return True

    def _load_detector(self):
        try:
            self.detector = self.detector_factory()
            print("vision: detector ready (%s)" % self.detector.backend)
        except (DetectorUnavailable, OSError, ValueError) as e:
            self.detector = None
            self.errors["model"] = "no detector: %s" % e
            print("vision: %s" % self.errors["model"])

    def _load_pose(self):
        if self.pose is not None:
            return True
        if self.pose_factory is None:
            self.errors["model"] = "no pose model configured"
            return False
        try:
            self.pose = self.pose_factory()
            print("vision: pose ready (%s)" % self.pose.backend)
        except (DetectorUnavailable, OSError, ValueError) as e:
            self.errors["model"] = "no pose model: %s" % e
            print("vision: %s" % self.errors["model"])
        return self.pose is not None

    # --- face blurring ---

    def set_privacy(self, blur_faces):
        with self._lock:
            self.blur.set_enabled(blur_faces)
            if self.blur.enabled and self.face_detector is None:
                self._load_face_detector()
        print("vision: face blurring %s" % ("on" if self.blur.enabled else "off"))
        self.publish_status()

    def _load_face_detector(self):
        if self.face_factory is None:
            self.face_error = "no face model configured, stream blanked"
            print("vision: %s" % self.face_error)
            return
        try:
            self.face_detector = self.face_factory()
            self.face_error = None
            print("vision: face detector ready (%s)" % self.face_detector.backend)
        except (DetectorUnavailable, OSError, ValueError) as e:
            self.face_detector = None
            self.face_error = "no face detector, stream blanked: %s" % e
            print("vision: %s" % self.face_error)

    def load_depth(self):
        if self.depth_factory is None:
            return
        try:
            self.depth = self.depth_factory()
            self.depth_error = None
            print("vision: depth ready (%s)" % self.depth.backend)
        except (DetectorUnavailable, OSError, ValueError) as e:
            self.depth = None
            self.depth_error = "no depth model: %s" % e
            print("vision: %s" % self.depth_error)

    def load_imprint(self):
        if self.imprint_factory is None:
            return
        try:
            self.imprint = self.imprint_factory()
            print("vision: learned objects ready (%d)" % len(self.imprint.status()["objects"]))
        except (DetectorUnavailable, OSError, ValueError, ImportError) as e:
            self.imprint_error = "no model to learn objects: %s" % e
            print("vision: %s" % self.imprint_error)
        self.publish_imprint()

    def publish_imprint(self, error=None):
        """Retained: what is learned, and how far learning is. available: false without the model."""
        state = self.imprint.status() if self.imprint else {"objects": [], "learning": None, "progress": None}
        state["error"] = error or self.imprint_error or state.get("error")
        self.bus.publish(IMPRINT_TOPIC, dict(state, available=self.imprint is not None, ts=time.time()), 1, True)

    def on_imprint(self, payload):
        action, name = payload.get("action"), payload.get("name")
        if self.imprint is None or action not in ("learn", "forget"):
            self.publish_imprint()
            return
        error = None
        if action == "forget":
            self.imprint.forget(name)
        elif isinstance(name, str) and " ".join(name.lower().split()) in getattr(self.detector, "labels", ()):
            error = "%s is what the detector already calls something" % name.strip()
        elif self.mode != "detect":
            error = "switch the vision mode to objects first"
        else:
            error = self.imprint.learn(name)
        self.publish_imprint(error)

    def look_for_learned(self, rgb):
        """Mode detect: compare one cut-out with the learned objects, or take a view while learning."""
        if self.imprint is None or rgb is None or not self.imprint.active:
            return
        self._imprint_turn = not self._imprint_turn
        if self.person_near(time.monotonic()) and not self._imprint_turn:
            return                        # the pose needs the card too
        ms, changed = self.imprint.step(rgb, self._things, time.monotonic())
        self.imprint_error = None
        if ms is not None:
            self.count_inference(ms)
        if changed:
            self.publish_imprint()

    def publish_depth(self, rgb):
        now = time.monotonic()
        if self.depth is None or now - self._depth_at < self.depth_every_s:
            return
        if rgb is None and getattr(self.depth, "needs_frames", True):
            return
        self._depth_at = now
        echo = self._echo[0] if self._echo is not None and now - self._echo[1] <= ECHO_FRESH_S else None
        lean = self.leaning(now)
        with_points = self.points_every_s is not None and now - self._points_at >= self.points_every_s
        payload = self.depth.estimate(rgb, lambda w, h: CameraGeometry.from_config(self._geometry_cfg, w, h, *lean), now,
                                      echo_cm=echo, with_points=with_points)
        cloud = payload.pop("points", None)
        self.depth_ms = payload.get("ms")
        if self.depth_ms:
            self.count_inference(self.depth_ms)
        self.depth_error = None
        self.bus.publish(DEPTH_TOPIC, payload)
        if cloud is not None:
            self._points_at = now
            self.bus.publish(POINTS_TOPIC, {"frame_ts": payload.get("frame_ts"), "max_cm": payload.get("max_cm"),
                                            "points": cloud})

    def filter_frame(self, img):
        """Camera thread, every stream frame before encoding."""
        try:
            self.blur.apply(img, time.monotonic())
        except Exception as e:         # never let a bug stream faces
            img[...] = 0
            self.face_error = "face blurring failed, stream blanked: %s" % e

    def count_inference(self, ms):
        with self._lock:
            self._tpu_busy_s += ms / 1000.0
            self._tpu_runs += 1

    def tpu_load(self, now):
        """Update tpu_busy / inferences_hz from the time since the last call (at least 1 s)."""
        with self._lock:
            elapsed = now - self._tpu_t
            if elapsed < 1.0:
                return
            self.tpu_busy = round(min(100.0, 100.0 * self._tpu_busy_s / elapsed), 1)
            self.inferences_hz = round(self._tpu_runs / elapsed, 1)
            self._tpu_busy_s, self._tpu_runs, self._tpu_t = 0.0, 0, now

    def detect_faces(self, rgb):
        """Inference thread: find faces on the lores frame, hand them to the blur."""
        with self._lock:
            detector = self.face_detector if self.blur.enabled else None
        if detector is None:
            return
        try:
            if rgb is None:            # fake camera without frames
                boxes = [o["box"] for o in detector.detect(None)[0]]
            else:
                if self._letterbox is None or self._letterbox.size != tuple(detector.input_size):
                    self._letterbox = Letterbox(self.aspect, detector.input_size)
                faces, ms = detector.detect(self._letterbox(rgb))
                boxes = [self._letterbox.unmap(o["box"]) for o in faces]
                self.face_ms = round(ms, 1)
                self.count_inference(ms)
        except Exception as e:
            self.face_error = "face detection failed, stream blanked: %s" % e
            return
        self.face_error = None
        self.blur.update(boxes, time.monotonic())
        self._looked.set()

    def on_viewer(self):
        """Stream thread, before a client gets a picture. At the resting rate a new face may not be
        blurred yet: then blank the frames until the faces were looked for, and return True."""
        rested = self.rest.resting
        self.rest.busy()
        if not rested or not self.blur.enabled:
            return False
        self.blur.expire()
        self._looked.clear()
        self._looked.wait(WAKE_S)
        return True

    def pause(self):
        """Inference thread, before each frame: slow down while nothing happens."""
        learning = self.imprint is not None and self.imprint.status().get("learning")
        if self.mode == "pose" or self.viewers() or learning or self.person_near(time.monotonic()):
            self.rest.busy()
        if self.rest.pause(self.something_moved):
            self._woken_at = time.monotonic()
        self._awake = self._awake or not self.rest.resting

    def something_moved(self):
        """Inference thread, while resting: one look without a network."""
        try:
            rgb = self.camera.capture_lores()
        except OSError:
            return False                  # run_inference reports it
        if rgb is None:
            return False
        if self._change is None:
            from .change import SceneChange
            self._change = SceneChange()
        if self._awake:
            self._awake = False
            woken, self._woken_at = self._woken_at, None
            self._change.restart(for_nothing=woken is not None and (self._people_at or 0.0) < woken)
        return self._change.moved(rgb)

    def on_message(self, suffix, payload, retain=False):
        if not isinstance(payload, dict):
            return
        if suffix == MOTION_TOPIC:
            self.rest.motion(payload)
        if retain:
            return
        if suffix == "vision/mode":
            self.set_mode(payload.get("mode"))
        elif suffix == "vision/privacy" and isinstance(payload.get("blur_faces"), bool):
            self.set_privacy(payload["blur_faces"])
        elif suffix == "vision/imprint":
            self.on_imprint(payload)
        elif suffix == IMU_TOPIC:
            roll, pitch = payload.get("roll"), payload.get("pitch")
            if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (roll, pitch)):
                self._attitude = (roll, pitch, time.monotonic())
        elif suffix == ECHO_TOPIC:
            cm = payload.get("cm")
            if isinstance(cm, (int, float)) and not isinstance(cm, bool) and cm > 0:
                self._echo = (float(cm), time.monotonic())

    # --- status ---

    def accelerator(self):
        """{accelerator, tpu_temp, tpu_mem_used, tpu_mem_total}, as far as known."""
        network = self.detector or self.pose or self.face_detector
        name = {"hailo": "Hailo-10H", "rknn": "Rockchip NPU"}.get(getattr(network, "backend", None)) or (
            "Coral" if network and network.tpu else None)
        now = time.monotonic()
        if self.card_stats and now - self._card_at >= CARD_STATS_EVERY_S:
            self._card_at = now
            try:
                self._card = self.card_stats()
            except Exception:       # noqa: BLE001 - only numbers for a graph
                self._card = {}
        return dict(self._card, accelerator=name)

    def publish_status(self):
        now = time.monotonic()
        frames = self.buffer.frames
        if now - self._fps_t >= 1.0:
            self.fps = round((frames - self._fps_frames) / (now - self._fps_t), 1)
            self._fps_frames, self._fps_t = frames, now
        self.tpu_load(now)
        errors = [e for e in (self.error, self.face_error if self.blur.enabled else None, self.depth_error) if e]
        network = self.pose if self.mode == "pose" else self.detector
        self.bus.publish_status(
            "online", mode=self.mode, tpu=bool(network and network.tpu),
            fps=self.fps, inference_ms=self.inference_ms, face_ms=self.face_ms if self.blur.enabled else None,
            tpu_busy=self.tpu_busy, inferences_hz=self.inferences_hz, error="; ".join(errors) or None,
            resting=self.rest.resting, blur_faces=self.blur.enabled, faces=self.blur.faces if self.blur.enabled else None,
            pose=self.pose is not None or self.pose_factory is not None, face_network=self.face_factory is not None,
            depth=self.depth is not None, depth_ms=self.depth_ms,
            pose_ms=self.pose_ms if self.mode == "pose" or self.person_near(now) else None,
            labels=self.few_labels(), camera=self.camera_view(), **self.accelerator(),
        )

    def camera_view(self):
        """Where the camera looks and how much room the robot needs: the web UI draws the driving
        tunnel from it. None without body_width_cm in [geometry]."""
        c = self._geometry_cfg
        if not c.get("body_width_cm"):
            return None
        g = CameraGeometry.from_config(c, 1, 1)
        return {"hfov_deg": round(math.degrees(2 * math.atan(0.5 / g.fx)), 1), "vfov_deg": round(math.degrees(2 * math.atan(0.5 / g.fy)), 1),
                "height_cm": g.height_cm, "tilt_deg": round(math.degrees(g.tilt), 1),
                "body_width_cm": c["body_width_cm"], "body_height_cm": c.get("body_height_cm", 16.0)}

    def few_labels(self):
        """What a detector for a few things knows (a duck's: person, duck); None for COCO's long list."""
        labels = list(getattr(self.detector, "labels", None) or [])
        return labels if 0 < len(labels) <= FEW_LABELS else None

    # --- inference loop ---

    def geometry(self, rgb):
        h, w = rgb.shape[:2]
        if self._geometry is None or (self._geometry.width, self._geometry.height) != (w, h):
            self._geometry = CameraGeometry.from_config(self._geometry_cfg, w, h)
        return self._geometry

    def leaning(self, now):
        """(roll, pitch) in degrees against the stance the camera's tilt was measured in; (0, 0) without an IMU."""
        if self._attitude is None or now - self._attitude[2] > ATTITUDE_FRESH_S:
            return 0.0, 0.0
        return (self._attitude[0] - self._geometry_cfg.get("body_roll_deg", 0.0),
                self._attitude[1] - self._geometry_cfg.get("body_pitch_deg", 0.0))

    def publish_floor(self, rgb):
        """True if it ran, as publish_flow and publish_place (see attempt)."""
        now = time.monotonic()
        if not self.floor_enabled or rgb is None or now - self._floor_at < self.floor_every_s:
            return False
        self._floor_at = now
        geometry = self.geometry(rgb)
        bands = floor.boundaries(rgb, geometry, bins=self.floor_bins, max_cm=self.floor_max_cm)
        self.bus.publish("sensor/vision/floor", {
            "frame_ts": time.time(), "max_cm": self.floor_max_cm,
            "near_cm": round(geometry.nearest_floor_cm() or 0, 1),
            "bands": [{"bearing_deg": b, "cm": cm} for b, cm in bands]})
        return True

    def publish_flow(self, rgb):
        now = time.monotonic()
        if not self.flow_enabled or rgb is None or now - self._flow_at < self.flow_every_s:
            return False
        self._flow_at = now
        if self._flow is None:
            from .flow import FloorFlow
            self._flow = FloorFlow()
        moved = self._flow.feed(rgb, self.geometry(rgb), now)
        if moved is not None:
            self.bus.publish("sensor/vision/flow", dict(moved, frame_ts=time.time()))
        return True

    def publish_place(self, rgb):
        now = time.monotonic()
        if not self.place_enabled or rgb is None or now - self._place_at < self.place_every_s:
            return False
        self._place_at = now
        from .place import descriptor
        self.bus.publish("sensor/vision/place", {"frame_ts": time.time(), "desc": descriptor(rgb)})
        return True

    def person_near(self, now):
        """Mode detect: is somebody there whose pose is worth a look?"""
        return (self.mode == "detect" and self.pose_auto and self._person_at is not None
                and now - self._person_at <= self.pose_hold_s)

    def turn(self, now):
        """(faces, objects): which of the two networks run on this frame."""
        if not self.person_near(now):
            faces = objects = True
        else:
            faces = now - self._faces_at >= FACES_EVERY_S
            objects = now - self._objects_at >= (2 if faces else 1) * OBJECTS_EVERY_S    # rather not both at once
        if faces:
            self._faces_at = now
        if objects:
            self._objects_at = now
        return faces, objects

    def follow_person(self, rgb, people):
        """Mode detect, after the object detector: keypoints while a person (box) is or just was there.
        True if the pose network ran."""
        now = time.monotonic()
        if people:
            from .pose import choose_person
            self._person = choose_person(people, self._person if self.person_near(now) else None)
            self._person_at = now
        if self.person_near(now) and now - self._pose_at >= self.pose_every_s:
            return self.publish_pose(rgb, self._person)
        return False

    def publish_pose(self, rgb, box=None):
        """Runs on every call and returns True (see attempt)."""
        from .pose import head_box, person_score
        frame_ts = time.time()
        keypoints, ms = self.pose.estimate(rgb, box)
        self.pose_ms = round(ms, 1)
        if self.mode == "pose":
            self.inference_ms = self.pose_ms
        self.count_inference(ms)
        now = time.monotonic()
        score = person_score(keypoints)
        box = head_box(keypoints, self.aspect) if score else None
        self.blur.update_heads([box] if box else [], now)
        if now - self._pose_at >= self.pose_every_s:
            self._pose_at = now
            payload = {"frame_ts": frame_ts, "score": score, "keypoints": keypoints if score else [],
                       "aspect": round(self.aspect, 4)}
            where = self.stands_at(rgb, keypoints) if score else None
            if where:
                payload["person"] = where
            self.bus.publish(POSE_TOPIC, payload)
        return True

    def stands_at(self, rgb, keypoints):
        """{bearing_deg, floor_cm} where the person's feet are (seen ankles), for pointing gestures; or None."""
        if rgb is None:
            return None
        feet = [p for p in keypoints[15:17] if p[2] >= 0.3 and p[1] < 0.98]
        if not feet:
            return None
        h, w = rgb.shape[:2]
        x = sum(p[0] for p in feet) / len(feet)
        y = max(p[1] for p in feet)
        hit = self.geometry(rgb).ground(x * w, y * h)
        return {"bearing_deg": round(hit[1], 1), "floor_cm": round(hit[0], 1)} if hit else None

    def detect_objects(self, detector, rgb):
        """One run of the object detector, published. Returns the boxes of the people."""
        frame_ts = time.time()
        if rgb is not None and getattr(detector, "true_shape", False):
            if self._object_letterbox is None or self._object_letterbox.size != tuple(detector.input_size):
                self._object_letterbox = Letterbox(self.aspect, detector.input_size)
            objects, ms = detector.detect(self._object_letterbox(rgb))
            for o in objects:
                o["box"] = [round(v, 4) for v in self._object_letterbox.unmap(o["box"])]
        else:
            objects, ms = detector.detect(rgb)
        self.inference_ms = round(ms, 1)
        self.count_inference(ms)
        people = [o["box"] for o in objects if o.get("label") == "person"]
        if people:
            self._people_at = time.monotonic()
        self.blur.update_people(people, time.monotonic())
        self._things = [o["box"] for o in objects if o.get("label") != "person"]
        if self.imprint is not None:
            objects = objects + self.imprint.objects(time.monotonic())
        if rgb is not None:
            locate(objects, CameraGeometry.from_config(self._geometry_cfg, rgb.shape[1], rgb.shape[0],
                                                       *self.leaning(time.monotonic())), rgb.shape[1], rgb.shape[0])
        now = time.monotonic()
        if now - self._last_published >= 1.0 / self.max_rate_hz:
            self._last_published = now
            self.bus.publish("sensor/vision/detections", {"frame_ts": frame_ts, "objects": objects})
        return people

    def detector_lost(self, now):
        return self._failing_since is not None and now - self._failing_since >= GIVE_UP_S

    def run_inference(self, stopping):
        while not stopping.is_set():
            self.pause()
            try:
                rgb = self.camera.capture_lores()
                self.errors.pop("camera", None)
            except OSError as e:          # another daemon's camera (mediad.py): it may restart
                self.errors["camera"] = "no picture: %s" % e
                stopping.wait(1.0)
                continue
            small = small_frame(rgb)
            self.attempt("floor", "floor estimate", self.publish_floor, small)
            self.attempt("flow", "floor flow", self.publish_flow, small)
            self.attempt("place", "place descriptor", self.publish_place, small)
            faces_due, objects_due = self.turn(time.monotonic())
            if faces_due:
                self.detect_faces(rgb)
            try:
                self.publish_depth(rgb)
            except Exception as e:
                self.depth_error = "depth failed: %s" % e
            with self._lock:
                detector = self.detector if self.mode == "detect" else None
                posing = self.mode == "pose"
            if posing:
                if not self.attempt("pose", "pose", self.publish_pose, rgb):
                    stopping.wait(1.0)
                if rgb is None:
                    stopping.wait(0.1)
                continue
            if detector is None:
                if rgb is None:
                    stopping.wait(0.1)
                continue
            people = []
            if objects_due:
                try:
                    people = self.detect_objects(detector, rgb)
                    self._failing_since = None
                    self.errors.pop("objects", None)
                except Exception as e:
                    self.errors["objects"] = "inference failed: %s" % e
                    if self._failing_since is None:
                        self._failing_since = time.monotonic()
                    stopping.wait(1.0)
                    continue
            try:
                self.look_for_learned(rgb)
            except Exception as e:
                self.imprint_error = "learned objects failed: %s" % e     # the rest goes on
            self.attempt("pose", "pose", self.follow_person, rgb, people)


def main():
    args = config.arg_parser("PiCrawler vision service").parse_args()
    cfg = config.load(args.config)
    cam_cfg = cfg.get("camera", {})
    det_cfg = cfg.get("detect", {})
    stream_cfg = cfg.get("stream", {})
    privacy_cfg = cfg.get("privacy", {})
    depth_cfg = cfg.get("depth", {})
    size = cam_cfg.get("size", [960, 540])

    geometry_cfg = cfg.get("geometry", {})

    buffer = FrameBuffer()
    if args.fake:
        camera = FakeCamera(buffer)
        factory = FakeDetector
        face_factory = FakeFaceDetector
    else:
        if cam_cfg.get("source") == "mediad":
            from .mediad import SOCKET, MediadCamera
            camera = MediadCamera(buffer, cam_cfg.get("socket", SOCKET), fps=cam_cfg.get("fps", 2),
                                  quality=cam_cfg.get("quality", 70), stream_fps=cam_cfg.get("stream_fps", 10))
        else:
            sensor, profile = pick_profile(cam_cfg.get("sensors", {}), sensor_names())
            if sensor:
                print("vision: camera settings for %s" % sensor, flush=True)
                geometry_cfg = {**geometry_cfg, **{k: profile[k] for k in ("hfov_deg", "vfov_deg") if k in profile}}
            camera = PiCamera(buffer, size=size, lores=cam_cfg.get("lores", [300, 300]),
                              fps=cam_cfg.get("fps", 15), quality=cam_cfg.get("quality", 70), profile=profile)

        def factory():
            return make_detector(det_cfg["model"], det_cfg.get("labels"), det_cfg.get("threshold", 0.4))

        face_factory = None
        if privacy_cfg.get("model"):
            def face_factory():
                return make_detector(privacy_cfg["model"], None, privacy_cfg.get("threshold", 0.5), max_objects=20,
                                     faces=True)

    depth_factory = None
    if depth_cfg.get("enabled", False):
        grid_cfg = {k: depth_cfg[k] for k in ("rows", "cols", "max_cm") if k in depth_cfg}
        if args.fake:
            def depth_factory():
                from .depth import FakeDepth
                return FakeDepth(**grid_cfg)
        elif depth_cfg.get("model"):
            def depth_factory():
                from .depth import DepthEstimator, TpuDepth
                if depth_cfg["model"].endswith(".hef"):
                    from .hailo import HailoDepth as Model
                else:
                    Model = TpuDepth
                return DepthEstimator(Model(depth_cfg["model"]), clearance_cm=depth_cfg.get("clearance_cm", 25.0),
                                      hold_s=depth_cfg.get("hold_s", 2.0), **grid_cfg)

    pose_factory = None
    if args.fake or cfg.get("pose", {}).get("model"):
        def pose_factory():
            from .pose import FakePose, make_pose
            return FakePose() if args.fake else make_pose(cfg["pose"]["model"], size[0] / size[1])

    imprint_factory = None
    if cfg.get("imprint", {}).get("model") and not args.fake:
        def imprint_factory():
            from .hailo import HailoEmbedder
            from .imprint import Imprint
            learn = cfg["imprint"]
            return Imprint(HailoEmbedder(learn["model"]), learn["path"], size[0] / size[1], learn.get("threshold", 0.82))

    bus = make_bus(cfg, "picrawler-vision", STATUS_TOPIC, fake=args.fake)
    vision = Vision(bus, camera, buffer, factory, cfg.get("vision", {}), cfg.get("floor", {}), geometry_cfg,
                    face_factory=face_factory, privacy_cfg=privacy_cfg, aspect=size[0] / size[1],
                    depth_factory=depth_factory, depth_cfg=depth_cfg, pose_factory=pose_factory,
                    pose_cfg=cfg.get("pose", {}), imprint_factory=imprint_factory)
    if not args.fake and str(det_cfg.get("model", "")).endswith(".hef"):
        from .hailo import card_stats
        vision.card_stats = card_stats
    camera.set_filter(vision.filter_frame)
    bus.subscribe("vision/mode")
    bus.subscribe("vision/privacy")
    bus.subscribe("vision/imprint")
    bus.subscribe(ECHO_TOPIC)
    bus.subscribe(IMU_TOPIC)
    bus.subscribe(MOTION_TOPIC)
    bus.on_message = vision.on_message
    bus.on_connect = vision.publish_status

    server = StreamServer(buffer, stream_cfg.get("host", "127.0.0.1"), stream_cfg.get("port", 8081),
                          on_viewer=vision.on_viewer)
    vision.viewers = lambda: server.viewers
    if hasattr(camera, "viewers"):
        camera.viewers = vision.viewers
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    vision.set_privacy(vision.blur.enabled)    # loads the face detector before the first frame
    camera.start()
    server.start()
    vision.set_mode(vision.mode)
    vision.load_depth()
    bus.start()
    vision.load_imprint()
    worker = threading.Thread(target=vision.run_inference, args=(stopping,), daemon=True)
    worker.start()
    print("vision: streaming on http://%s:%d/stream.mjpg, mode %s"
          % (stream_cfg.get("host", "127.0.0.1"), server.port, vision.mode))
    while not stopping.wait(STATUS_EVERY_S):
        vision.publish_status()
        if vision.detector_lost(time.monotonic()):
            print("vision: %s; giving up, systemd starts the service again" % vision.error, flush=True)
            os._exit(1)         # a regular exit can hang in the broken runtime
    server.stop()
    camera.stop()
    bus.stop()


if __name__ == "__main__":
    main()
