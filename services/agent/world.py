"""The agent's view of the robot and the blocking actions its tools use.

MQTT messages arrive on the network thread (on_message); tools run on the
agent's worker thread and wait for the body to finish a command. Movement
goes to the arbiter as agent/goal; it decides when (and whether) the body
gets it, so manual control, the obstacle stop and the body's lockout win.
Stop goes straight to the body as cmd/stop.

Tools block in act(); missions (missions.py) must not, so they use
send_goal() and poll take_outcome() from the agent's tick loop, and read
the robot's state as a WorldSnapshot.
"""
import math
import threading
import time
import uuid

from ..common.depth_check import DepthCheck

ACTION_TIMEOUT_S = 30.0
STALE_S = 2.0
IMU_STALE_S = 0.5
MANUAL_HOLD_S = 3.0               # gamepad in use this long after its last input
STICK_THRESHOLD = 0.5


def new_id():
    return uuid.uuid4().hex[:16]


def position(box):
    """Normalized box -> 'left' / 'center' / 'right' and a rough distance word."""
    x0, y0, x1, y1 = box
    cx = (x0 + x1) / 2
    side = "left" if cx < 0.4 else "right" if cx > 0.6 else "center"
    height = y1 - y0
    near = "close" if height > 0.5 else "far away" if height < 0.15 else "at medium distance"
    return side, near


def walking_minutes(battery):
    """Learned minutes left walking from a state/battery payload, or None."""
    left = battery.get("minutes_left")
    v = left.get("walking") if isinstance(left, dict) else None
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


class World:

    def __init__(self, publish, wall=time.time, mono=time.monotonic):
        self.publish = publish            # fn(suffix, payload, qos, retain)
        self._wall = wall
        self._mono = mono
        self._lock = threading.Lock()
        self._waiters = {}                # command id -> [Event, result]
        self.detections = []
        self.detections_at = None
        self.detects = None               # what a detector for a few things knows, None: COCO (missions.DETECTABLE)
        self.learned = []                 # names of objects shown to the robot (vision/imprint.py)
        self.distance_cm = None
        self.distance_at = None
        self.body_online = False
        self.arbiter_online = False
        self.motion = {}
        self.halted_at = None             # mono time of the last stop by a person or a safety rule
        self.battery = {}                 # last state/battery payload
        self.manual_at = None             # mono time of the last gamepad input
        self.frontier = None              # map/frontier from the mapper (explore_room)
        self.frontier_at = None
        self.route = None                 # map/route (go_to_room)
        self.route_at = None
        self.gait = None                  # classic or policy (state/gait)
        self.gyro_z = None                # rad/s, left positive
        self.gyro_at = None
        self.walking = None               # has the drive begun to walk, or is the robot still standing up (state/drive)?
        self._drive_id = None
        self.floor = None                 # bands of sensor/vision/floor
        self.floor_at = None
        self._floor_edge_at = None        # floor_at of the floor edge; else floor is the checked depth grid
        self.depth_check = DepthCheck()
        self.rooms = None                 # map/rooms: named rooms, the current one

    # --- incoming (network thread) ---

    def on_message(self, suffix, payload, retain=False):
        if not isinstance(payload, dict):
            return
        if suffix == "status":
            self.body_online = payload.get("status") == "online"
        elif suffix == "arbiter/status":
            self.arbiter_online = payload.get("status") == "online"
        elif suffix == "state/motion":
            self.motion = payload
            if payload.get("status") in ("idle", "error"):
                self._resolve(payload.get("command_id"), "error" if payload.get("status") == "error" else "done",
                              payload.get("error"))
        elif suffix in ("event/rejected", "arbiter/rejected"):
            self._resolve(payload.get("id"), "rejected", payload.get("reason"))
        elif suffix == "event/stop":
            # a stop aborts whatever we were waiting for, and a mission also
            # between two steps. Not halts: an obstacle (missions go around
            # it) and the runner's own stop when a mission ends.
            reason = str(payload.get("reason") or "")
            if not retain and "obstacle" not in reason and not reason.startswith("mission "):
                self.halted_at = self._mono()
            with self._lock:
                waiting = list(self._waiters)
            for cmd_id in waiting:
                self._resolve(cmd_id, "stopped", payload.get("reason"))
        elif suffix == "sensor/vision/detections" and not retain:
            objects = payload.get("objects")
            self.detections = objects if isinstance(objects, list) else []
            self.detections_at = self._mono()
        elif suffix == "sensor/vision/status":
            if payload.get("status") == "online":
                labels = payload.get("labels")
                self.detects = frozenset(v for v in labels if isinstance(v, str)) if isinstance(labels, list) else None
        elif suffix == "sensor/vision/imprint":
            objects = payload.get("objects")
            self.learned = [o["name"] for o in objects if isinstance(o, dict) and isinstance(o.get("name"), str)] \
                if isinstance(objects, list) else []
        elif suffix == "state/battery":
            self.battery = payload
        elif suffix == "sensor/gamepad/state" and not retain:
            x, y, buttons = payload.get("x", 0), payload.get("y", 0), payload.get("buttons")
            stick = [v for v in (x, y) if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if any(abs(v) >= STICK_THRESHOLD for v in stick) or (isinstance(buttons, list) and buttons):
                self.manual_at = self._mono()
        elif suffix == "map/frontier" and not retain:
            self.frontier, self.frontier_at = payload, self._mono()
        elif suffix == "map/route" and not retain:
            self.route, self.route_at = payload, self._mono()
        elif suffix == "state/drive" and not retain:
            moving = bool(payload.get("vx") or payload.get("wz"))
            self.walking = moving or (self.walking if payload.get("id") == self._drive_id else False)
            self._drive_id = payload.get("id")
        elif suffix == "state/gait":
            self.gait = payload.get("gait")
        elif suffix == "sensor/imu/attitude" and not retain:
            gyro = payload.get("gyro")
            z = gyro[2] if isinstance(gyro, list) and len(gyro) == 3 else None
            if isinstance(z, (int, float)) and not isinstance(z, bool):
                self.gyro_z, self.gyro_at = math.radians(z), self._mono()
        elif suffix == "sensor/vision/floor" and not retain:
            if isinstance(payload.get("bands"), list):
                self.floor, self.floor_at = payload["bands"], self._mono()
                self._floor_edge_at = self.floor_at
        elif suffix == "sensor/vision/depth" and not retain:
            now = self._mono()
            bands = self.depth_check.saw(payload, now)
            if self._floor_edge_at is None or now - self._floor_edge_at > 2.0:     # else the floor edge says it already
                self.floor, self.floor_at = (bands, now) if bands else (None, None)
        elif suffix == "map/rooms":
            self.rooms = payload
        elif suffix == "sensor/ultrasonic/distance" and not retain:
            cm = payload.get("cm")
            self.depth_check.heard(cm, self._mono())
            if isinstance(cm, (int, float)) and not isinstance(cm, bool):
                self.distance_cm, self.distance_at = cm, self._mono()

    def _resolve(self, cmd_id, outcome, detail):
        with self._lock:
            waiter = self._waiters.get(cmd_id)
        # the first outcome counts: after a stop the body also reports "idle",
        # which must not turn "stopped" into "done"
        if waiter is not None and not waiter[0].is_set():
            waiter[1] = (outcome, detail)
            waiter[0].set()

    # --- actions (worker thread) ---

    def offline_reason(self):
        if not self.body_online:
            return "the body service is offline"
        if not self.arbiter_online:
            return "the arbiter is offline"
        return None

    def act(self, name, steps=1, speed=60, timeout=ACTION_TIMEOUT_S):
        """Ask the arbiter for an action and wait for it. Returns (outcome, detail)."""
        cmd_id = self.send_goal(name, steps, speed)
        if cmd_id is None:
            return "failed", self.offline_reason() or "the body or the arbiter was offline"
        waiter = self._waiters[cmd_id]
        try:
            waiter[0].wait(timeout)
            return waiter[1]
        finally:
            with self._lock:
                self._waiters.pop(cmd_id, None)

    def send_goal(self, name, steps=1, speed=60):
        """Ask the arbiter for an action without waiting; returns its id for
        take_outcome(), or None while body or arbiter are offline."""
        if self.offline_reason():
            return None
        cmd_id = new_id()
        with self._lock:
            self._waiters[cmd_id] = [threading.Event(), ("timeout", None)]
        self.publish("agent/goal", {"id": cmd_id, "name": name, "steps": steps, "speed": speed,
                                    "ts": self._wall()}, 1, False)
        return cmd_id

    def send_drive(self, drive_id, vx, wz):
        """Start a drive (drive_id None) or go on with it; returns its id, or
        None while body or arbiter are offline. take_outcome() tells when it ended."""
        if self.offline_reason():
            return None
        if drive_id is None:
            drive_id = new_id()
            with self._lock:
                self._waiters[drive_id] = [threading.Event(), ("timeout", None)]
        self.publish("agent/drive", {"id": drive_id, "vx": round(vx, 3), "wz": round(wz, 3), "ts": self._wall()}, 0, False)
        return drive_id

    def take_outcome(self, cmd_id):
        """(outcome, detail) once the command finished, else None. Forgets it then."""
        with self._lock:
            waiter = self._waiters.get(cmd_id)
            if waiter is None or not waiter[0].is_set():
                return None
            del self._waiters[cmd_id]
        return waiter[1]

    def forget(self, cmd_id):
        with self._lock:
            self._waiters.pop(cmd_id, None)

    def name_room(self, name):
        """The room the crawler stands in is called `name` (the mapper keeps it)."""
        self.publish("agent/room", {"name": name, "ts": self._wall()}, 1, False)

    def room_names(self):
        rooms = self.rooms.get("rooms") if isinstance(self.rooms, dict) else None
        return [r["name"] for r in rooms or [] if isinstance(r, dict) and isinstance(r.get("name"), str)]

    def stop(self, reason, sit=False):
        self.publish("cmd/stop", {"id": new_id(), "sit": sit, "reason": reason[:64], "ts": self._wall()}, 1, False)

    # --- perception ---

    def snapshot(self):
        """The robot's state for missions, as one immutable value."""
        from .missions import WorldSnapshot   # missions.py imports this module
        now = self._mono()
        battery = self.battery if self.battery.get("present") else {}
        percent = battery.get("percent")
        return WorldSnapshot(
            now=now,
            body_online=self.body_online,
            arbiter_online=self.arbiter_online,
            body_busy=self.motion.get("status") == "running",
            halted_at=self.halted_at,
            detections=None if self.fresh_detections() is None else tuple(self.detections),
            detections_at=self.detections_at,
            distance_cm=self.fresh_distance(),
            battery_percent=percent if isinstance(percent, (int, float)) and not isinstance(percent, bool) else None,
            battery_level=battery.get("level"),
            battery_minutes=walking_minutes(battery),
            manual_active=self.manual_at is not None and now - self.manual_at <= MANUAL_HOLD_S,
            frontier=self.frontier if self.frontier_at is not None and now - self.frontier_at <= STALE_S else None,
            frontier_at=self.frontier_at,
            route=self.route if self.route_at is not None and now - self.route_at <= STALE_S else None,
            route_at=self.route_at,
            rooms=self.rooms if isinstance(self.rooms, dict) else None,
            gait=self.gait,
            gyro_z=self.gyro_z if self.gyro_at is not None and now - self.gyro_at <= IMU_STALE_S else None,
            walking=self.walking,
            floor=self.floor,
            floor_at=self.floor_at,
        )

    def fresh_detections(self):
        if self.detections_at is None or self._mono() - self.detections_at > STALE_S:
            return None
        return self.detections

    def fresh_distance(self):
        if self.distance_at is None or self._mono() - self.distance_at > STALE_S:
            return None
        return self.distance_cm

    def describe(self):
        """Short text of what the camera sees right now, for the model."""
        objects = self.fresh_detections()
        if objects is None:
            return "The camera reports nothing (vision service offline or detection off)."
        if not objects:
            return "Nothing recognized in view."
        parts = []
        for o in objects[:5]:
            box = o.get("box")
            if not (isinstance(box, list) and len(box) == 4):
                continue
            side, near = position(box)
            parts.append("%s on the %s, %s (score %.2f)" % (o.get("label", "?"), side, near, o.get("score", 0)))
        return "I see: " + "; ".join(parts) + "." if parts else "Nothing recognized in view."

    def find(self, label):
        """Best fresh detection with this label, or None."""
        for o in self.fresh_detections() or []:
            if o.get("label") == label:
                return o
        return None
