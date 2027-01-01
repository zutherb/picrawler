"""Turn sensor facts into commands (docs/target-architecture.md, section 6).

Transport-agnostic like the body adapter: feed messages to on_message(),
call tick() periodically, outgoing messages go through publish().
"""
import collections
import math
import operator
import re
import statistics
import time
import uuid

from services.body.drive import MOVES, magnitude

from . import scan as localmap
from .gestures import LEFT_UP, RIGHT_UP, WAVE, Gestures

HEARTBEAT_S = 0.25
STALE_S = 1.0
PENDING_TIMEOUT_S = 5.0
RETRY_AFTER_REJECT_S = 0.5
DRIVE_FORWARD = "drive forward"   # in a rule's when_motion: a drive (agent/drive) while its speed is forward
DRIVE_FRESH_S = 1.0
DRIVE_EVERY_S = 0.1
DRIVE_GAITS = ("auto", "policy", "trot")     # they walk on without a break (cmd/drive); classic goes step by step
GOAL_WAIT_S = 5.0                 # an agent goal not started by then is rejected

OPERATORS = {
    "<": operator.lt, "<=": operator.le, ">": operator.gt,
    ">=": operator.ge, "==": operator.eq, "!=": operator.ne,
}
CONDITION = re.compile(r"^\s*([A-Za-z_]\w*)\s*(<=|>=|==|!=|<|>)\s*(-?\d+(?:\.\d+)?)\s*$")
RULE_PRIORITIES = ("goal", "reflex", "safety")


def new_id():
    return uuid.uuid4().hex[:16]


def parse_condition(text):
    """'cm < 15' -> (field, compare, value). No eval, only this one form."""
    m = CONDITION.match(text or "")
    if not m:
        raise ValueError("condition must look like 'field < number': %r" % (text,))
    return m.group(1), OPERATORS[m.group(2)], float(m.group(3))


def sensor_of(suffix):
    parts = suffix.split("/")
    return parts[1] if len(parts) >= 3 and parts[0] == "sensor" else None


class Rule:

    def __init__(self, spec):
        self.name = spec["name"]
        self.when = spec["when"]
        self.sensor = sensor_of(self.when)
        if self.sensor is None:
            raise ValueError("rule %s: 'when' must be a sensor topic" % self.name)
        self.field, self.compare, self.value = parse_condition(spec["condition"])
        self.then = dict(spec["then"])
        if self.then.get("kind") not in ("stop", "action"):
            raise ValueError("rule %s: then.kind must be stop or action" % self.name)
        self.priority = spec.get("priority", "goal")
        if self.priority not in RULE_PRIORITIES:
            raise ValueError("rule %s: unknown priority %r" % (self.name, self.priority))
        if self.priority == "safety" and self.then["kind"] != "stop":
            raise ValueError("rule %s: only stop can have priority safety" % self.name)
        self.cooldown_s = spec.get("cooldown_s", 1.0)
        # Only fire while one of these actions is running, e.g. ["forward"]
        # for the obstacle stop, so the crawler can still turn or back away.
        self.when_motion = tuple(spec.get("when_motion", ()))
        # Not in these walking gaits (state/gait): "climb" goes closer, the body's interlock still stops it.
        self.except_gaits = tuple(spec.get("except_gaits", ()))
        self.window = collections.deque(maxlen=spec.get("median_of", 3))
        # What an explicit null means: normally no reading (an ultrasonic
        # without an echo), skipped; for the cliff "no edge in this frame",
        # so single false edges seconds apart must not add up.
        self.null_clears = bool(spec.get("null_clears", False))
        self.last_fired = None

    def motion_matches(self, motion):
        if not self.when_motion:
            return True
        return motion.get("status") == "running" and motion.get("name") in self.when_motion

    def feed(self, payload):
        """Add a reading; True if the debounced condition holds."""
        value = payload.get(self.field) if isinstance(payload, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            if self.null_clears and isinstance(payload, dict) and self.field in payload and value is None:
                self.window.clear()
            return False
        self.window.append(value)
        if len(self.window) < self.window.maxlen:
            return False
        return self.compare(statistics.median(self.window), self.value)

    def reset(self):
        self.window.clear()


class Arbiter:

    def __init__(self, publish, cfg=None, wall=time.time, mono=time.monotonic):
        cfg = cfg or {}
        self.publish = publish            # fn(suffix, payload, qos, retain)
        self.rules = [Rule(spec) for spec in cfg.get("rule", [])]
        self._wall = wall
        self._mono = mono
        self._last_heartbeat = None
        self._sensor_seen = {}            # sensor -> mono time of last reading
        self._sensor_offline = set()
        self.body_online = False
        self.agent_busy = False           # the language model agent is acting
        self.mcp_busy = False             # an MCP client's movement is running
        self.motion = {}                  # last state/motion payload
        self.gait = None                  # walking gait of the body
        # Order is precedence: manual control, a requested scan, the agent, gestures, wander.
        self.manual = Manual(self, cfg.get("manual", {}))
        self.scan = Scan(self, cfg.get("scan", {}))
        self.agent = AgentGoals(self)
        self.gestures = GestureGoals(self, cfg.get("gestures", {}))
        self.wander = Wander(self, cfg.get("wander", {}))
        self.behaviors = (self.manual, self.scan, self.agent, self.gestures, self.wander)

    # --- incoming ---

    def on_message(self, suffix, payload, retain=False):
        if suffix == "status":
            self.body_online = isinstance(payload, dict) and payload.get("status") == "online"
            return
        if suffix == "state/motion":
            if isinstance(payload, dict):
                self.motion = payload
                for behavior in self.behaviors:
                    behavior.on_motion(payload)
            return
        if suffix == "state/gait":
            self.gait = payload.get("gait") if isinstance(payload, dict) else None
            return
        if suffix == "event/rejected":
            if isinstance(payload, dict):
                for behavior in self.behaviors:
                    behavior.on_rejected(payload)
            return
        if suffix == "agent/status":
            self.agent_busy = isinstance(payload, dict) and payload.get("status") == "online" and bool(payload.get("busy"))
            return
        if suffix == "mcp/status":
            self.mcp_busy = isinstance(payload, dict) and payload.get("status") == "online" and bool(payload.get("busy"))
            return
        if suffix == AgentGoals.topic:
            if not retain:
                self.agent.on_goal(payload)
            return
        if suffix == AgentGoals.drive_topic:
            if not retain:
                self.agent.on_drive(payload)
            return
        if suffix == Scan.request_topic:
            if not retain:
                self.scan.request(payload)
            return
        if suffix == self.manual.remote_topic:
            if not retain:
                self.manual.on_reading(suffix, payload)
            return
        sensor = sensor_of(suffix)
        if sensor is None:
            return
        if suffix == "sensor/%s/status" % sensor:
            self._on_sensor_status(sensor, payload)
            return
        if retain:
            return  # an old reading is not a fact about now
        self._sensor_seen[sensor] = self._mono()
        for rule in self.rules:
            if rule.when == suffix and rule.feed(payload):
                self._fire(rule)
        for behavior in self.behaviors:
            behavior.on_reading(suffix, payload)

    def _on_sensor_status(self, sensor, payload):
        online = isinstance(payload, dict) and payload.get("status") == "online"
        if online:
            self._sensor_offline.discard(sensor)
            return
        self._sensor_offline.add(sensor)
        for rule in self.rules:
            if rule.sensor == sensor:
                rule.reset()

    def sensor_fresh(self, sensor):
        seen = self._sensor_seen.get(sensor)
        return (sensor not in self._sensor_offline and seen is not None
                and self._mono() - seen <= STALE_S)

    def body_idle(self):
        return self.motion.get("status", "idle") == "idle" and not self.motion.get("queue_len", 0)

    # --- rules ---

    def _fire(self, rule):
        now = self._mono()
        if self.gait in rule.except_gaits or not rule.motion_matches(self.agent.named(self.motion)):
            return
        if rule.last_fired is not None and now - rule.last_fired < rule.cooldown_s:
            return
        rule.last_fired = now
        then = rule.then
        if then["kind"] == "stop":
            self.send_stop(reason=then.get("reason", rule.name), sit=bool(then.get("sit", False)))
        else:
            self.send_action(then["name"], steps=then.get("steps", 1), speed=then.get("speed", 50),
                             priority=rule.priority)

    # --- outgoing ---

    def send_stop(self, reason, sit=False):
        print("arbiter: stop (%s)" % reason, flush=True)
        self.publish("cmd/stop", {"id": new_id(), "sit": sit, "reason": reason, "ts": self._wall()}, 1, False)

    def send_action(self, name, steps=1, speed=50, priority="goal", cmd_id=None):
        cmd_id = cmd_id or new_id()
        print("arbiter: %s x%s speed %s (%s)" % (name, steps, speed, priority), flush=True)
        self.publish("cmd/action", {"id": cmd_id, "name": name, "steps": steps, "speed": speed,
                                    "priority": priority, "ts": self._wall()}, 1, False)
        return cmd_id

    # --- periodic ---

    def tick(self):
        now = self._mono()
        if self._last_heartbeat is None or now - self._last_heartbeat >= HEARTBEAT_S:
            self._last_heartbeat = now
            self.publish("cmd/heartbeat", {"ts": self._wall()}, 0, False)
        for rule in self.rules:
            if not self.sensor_fresh(rule.sensor):
                rule.reset()
        for behavior in self.behaviors:
            behavior.tick()


class Behavior:
    """A goal source that keeps at most one command in flight."""

    def __init__(self, arbiter):
        self.arbiter = arbiter
        self.pending = None               # (command id, mono time sent)
        self.next_send = 0.0

    def on_reading(self, suffix, payload):
        pass

    def on_motion(self, payload):
        if self.pending and payload.get("command_id") == self.pending[0] \
                and payload.get("status") in ("idle", "error"):
            self.pending = None

    def on_rejected(self, payload):
        # e.g. still locked out after a safety stop: back off a little
        if self.pending and payload.get("id") == self.pending[0]:
            self.pending = None
            self.next_send = self.arbiter._mono() + RETRY_AFTER_REJECT_S

    def ready(self):
        """True if a new command may be sent now."""
        a = self.arbiter
        now = a._mono()
        if not a.body_online or now < self.next_send:
            return False
        if self.pending:
            if now - self.pending[1] < PENDING_TIMEOUT_S:
                return False
            self.pending = None
        return a.body_idle()

    def send(self, name, speed, steps=1, cmd_id=None):
        a = self.arbiter
        self.pending = (a.send_action(name, steps=steps, speed=speed, priority="goal", cmd_id=cmd_id), a._mono())

    def tick(self):
        pass


class Manual(Behavior):
    """Manual control: the Bluetooth gamepad and the web remote.

    Both publish stick facts ({"x", "y"} in -1..1, up is negative): the pad
    on sensor/gamepad/state with button names, the web remote on
    remote/state with an optional one-shot "action" and a "speed". The
    freshest source drives; a source that has been silent for INPUT_STALE_S
    counts as centered (dead man: a closed browser tab stops the robot after
    the current step). Active while used within hold_s; wander pauses
    meanwhile. Commands are plain goals, so the safety stop still wins.

    With a gait in DRIVE_GAITS the stick is one drive (cmd/drive) from the
    first push until it is let go, also when the direction changes. As single
    steps the robot went back into its stance and stood after each of them.
    How far the stick is pushed counts there (stick_drive), and forward and
    turn together make a curve. The other gaits only know whole steps.

    Gait "auto": the ultrasonic hears a door sill like an obstacle, and the
    drive stops in front of it. Whoever keeps pushing straight on for
    climb_after_s wants to get over it: then come classic steps (action
    "climb") until climb_steps after the last near reading, the sill is below
    the sensor's cone by then. The body still stops them close to a wall
    (climb_cm). Only by hand: the sensor cannot tell a sill from an obstacle.
    """

    DEFAULT_BUTTONS = {"BTN_SOUTH": "stand", "BTN_EAST": "sit", "BTN_NORTH": "wave"}
    REMOTE_ACTIONS = ("stand", "sit", "fold", "wave", "dance", "push up", "look left", "look right", "look up", "look down",
                      "nod", "shake head", "excited")
    INPUT_STALE_S = 1.0

    def __init__(self, arbiter, cfg):
        super().__init__(arbiter)
        self.enabled = cfg.get("enabled", True)
        self.topic = cfg.get("topic", "sensor/gamepad/state")
        self.remote_topic = cfg.get("remote_topic", "remote/state")
        self.speed = cfg.get("speed", 70)
        self.threshold = cfg.get("threshold", 0.5)      # gaits with whole steps: from here on the stick counts
        self.dead = min(0.9, max(0.0, cfg.get("dead", 0.15)))      # drives: less than this on an axis is nothing, so that straight stays straight
        self.hold_s = cfg.get("hold_s", 3.0)
        self.buttons = dict(cfg.get("buttons", self.DEFAULT_BUTTONS))
        self.stop_button = cfg.get("stop_button", "BTN_SELECT")
        self.inputs = {}                  # topic -> (x, y, speed or None, mono time)
        self.pressed = set()
        self.queued_button = None
        self.last_input = None
        # Nearer than this the slowed drive (common.effective_vx: full from 40 cm, none at 15) is below about a third
        # of its speed and the feet only drag: with 18 the robot stuck at 18.5 cm in front of an edge (2027-01-01).
        self.climb_below_cm = cfg.get("climb_below_cm", 24.0)
        self.climb_after_s = cfg.get("climb_after_s", 1.0)
        self.climb_steps = cfg.get("climb_steps", 14)
        self.ahead = collections.deque(maxlen=3)                  # (cm, mono time)
        self.edge_since = None
        self.climb_left = 0               # climbing steps still to go
        self.drive_id = None              # the drive under way
        self.drive_way = None             # signs of (vx, wz) sent last
        self.drive = None                 # (vx, mono time) sent last

    def _fresh_input(self):
        now = self.arbiter._mono()
        fresh = [i for i in self.inputs.values() if now - i[3] <= self.INPUT_STALE_S]
        return max(fresh, key=lambda i: i[3]) if fresh else None

    @property
    def stick(self):
        current = self._fresh_input()
        return (current[0], current[1]) if current else (0.0, 0.0)

    def active(self):
        return (self.enabled and self.last_input is not None and self._fresh_input() is not None
                and self.arbiter._mono() - self.last_input <= self.hold_s)

    def on_reading(self, suffix, payload):
        if suffix == "sensor/ultrasonic/distance" and isinstance(payload, dict):
            cm = payload.get("cm")
            if isinstance(cm, (int, float)) and not isinstance(cm, bool):
                self.ahead.append((cm, self.arbiter._mono()))
            return
        if not self.enabled or suffix not in (self.topic, self.remote_topic) or not isinstance(payload, dict):
            return
        x, y = payload.get("x", 0.0), payload.get("y", 0.0)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (x, y)):
            return
        x, y = max(-1.0, min(1.0, x)), max(-1.0, min(1.0, y))
        now = self.arbiter._mono()
        speed = payload.get("speed")
        speed = int(speed) if isinstance(speed, int) and not isinstance(speed, bool) and 1 <= speed <= 100 else None
        self.inputs[suffix] = (x, y, speed, now)
        moving = max(abs(x), abs(y)) >= (self.dead if self.arbiter.gait in DRIVE_GAITS else self.threshold)
        if suffix == self.remote_topic:
            action = payload.get("action")
            if action in self.REMOTE_ACTIONS:
                self.queued_button = action
            if moving or action:
                self.last_input = now
            return
        buttons = payload.get("buttons", [])
        pressed = {b for b in buttons if isinstance(b, str)} if isinstance(buttons, list) else set()
        new = pressed - self.pressed
        self.pressed = pressed
        if moving or pressed:
            self.last_input = now
        if self.stop_button in new:
            self.queued_button = None
            self.arbiter.send_stop(reason="gamepad")
            return
        for button in sorted(new):
            if button in self.buttons:
                self.queued_button = self.buttons[button]

    def stick_action(self):
        x, y = self.stick
        if max(abs(x), abs(y)) < self.threshold:
            return None
        if abs(y) >= abs(x):
            return "forward" if y < 0 else "backward"   # evdev: up is negative
        return "turn right" if x > 0 else "turn left"

    def stick_drive(self, speed):
        """(vx, wz) for a drive, None with the stick centered. speed is what a full push gives.

        The turn rate rises slowly at first: half a push turns at about a quarter of the full rate.
        """
        def push(v):                      # 0..1 beyond the dead zone
            return max(0.0, abs(v) - self.dead) / (1.0 - self.dead)

        x, y = self.stick
        if max(abs(x), abs(y)) < self.dead:
            return None
        top, vx, wz = magnitude(speed), 0.0, 0.0
        if push(y) > 0:                   # below 0.3 the feet only drag
            way = MOVES["forward" if y < 0 else "backward"][0]      # evdev: up is negative
            vx = way * top * (0.3 + 0.7 * push(y))
        if push(x) > 0:
            t = push(x)
            wz = -math.copysign(top * (0.1 + 0.9 * (0.3 * t + 0.7 * t ** 3)), x)
        return (vx, wz) if vx or wz else None

    def climbs(self):
        """True while the way straight on goes in climbing steps (gait "auto")."""
        x, y = self.stick
        now = self.arbiter._mono()
        if not self.active() or max(abs(x), abs(y)) < self.dead:
            self.edge_since = None        # let go: on the edge it goes on climbing with the next push
            return False
        if self.arbiter.gait != "auto" or -y < max(self.threshold, 2 * abs(x)):
            self.edge_since, self.climb_left = None, 0
            return False
        near = [cm for cm, at in self.ahead if now - at <= self.INPUT_STALE_S]
        if len(near) == self.ahead.maxlen and statistics.median(near) < self.climb_below_cm:
            if self.edge_since is None:
                self.edge_since = now
            if self.climb_left or now - self.edge_since >= self.climb_after_s:
                self.climb_left = self.climb_steps
        else:
            self.edge_since = None
        return self.climb_left > 0

    def on_motion(self, payload):
        super().on_motion(payload)
        if payload.get("command_id") == self.drive_id and payload.get("status") in ("idle", "error"):
            self.drive_id = None

    def on_rejected(self, payload):
        super().on_rejected(payload)
        if self.drive_id is not None and payload.get("id") == self.drive_id:
            self.drive_id = None
            self.next_send = self.arbiter._mono() + RETRY_AFTER_REJECT_S

    def _send_drive(self, vx, wz, **extra):
        a = self.arbiter
        self.drive = (vx, a._mono())
        a.publish("cmd/drive", dict({"id": self.drive_id, "vx": round(vx, 3), "wz": round(wz, 3), "ts": a._wall()}, **extra), 0, False)

    def _drive(self, wanted):
        """wanted: (vx, wz) or None. True while the stick is a drive."""
        if self.drive_id is None:
            if wanted is None or not self.ready():
                return wanted is not None
            self.drive_id = new_id()
            print("arbiter: drive (vx %.2f, wz %.2f)" % wanted, flush=True)
            self.drive_way = None
        elif wanted is None:
            self._send_drive(0.0, 0.0, end=True)
            self.pending = (self.drive_id, self.arbiter._mono())      # the next command waits until it stands
            self.drive_id = None
            return True
        way = tuple((v > 0) - (v < 0) for v in wanted)
        if self.drive_way == way and self.arbiter._mono() - self.drive[1] < DRIVE_EVERY_S:
            return True
        self.drive_way = way
        self._send_drive(*wanted)
        return True

    def tick(self):
        current = self._fresh_input()
        speed = current[2] if current and current[2] else self.speed
        active, drives = self.active(), self.arbiter.gait in DRIVE_GAITS
        climbs = self.climbs()
        wanted = self.stick_drive(speed) if active and drives and not climbs and not self.queued_button else None
        name = (self.queued_button or ("climb" if climbs else None if drives else self.stick_action())) if active else None
        if self._drive(wanted) or name is None or not self.ready():
            return
        self.queued_button = None
        if name == "climb":
            self.climb_left -= 1
        self.send(name, speed)


class Scan(Behavior):
    """Look around: turn on the spot and measure after every step.

    Requested on map/scan (web UI). Publishes the growing map, retained,
    on map/local after every reading (see scan.py). Waits settle_s after
    each turn so the body stands still, then takes the median of
    `readings` ultrasonic values, plus the camera's floor edge and located
    objects from frames taken after settling (if the vision service sends
    them). Manual control, a rejected turn or a lost body or ultrasonic
    sensor aborts it; agent goals and wander wait meanwhile.

    Headings: legged turns slip, so `turn_deg` per step is only a guess.
    While the IMU (sensor/imu/attitude) sends yaw, every step's real turn
    is measured instead, and the sweep ends after a measured full circle
    (at most 2 x `turns` steps). A step without a fresh yaw falls back to
    `turn_deg`.
    """

    request_topic = "map/scan"
    map_topic = "map/local"
    READING_TIMEOUT_S = 2.0
    FLOOR_TOPIC = "sensor/vision/floor"
    DETECTIONS_TOPIC = "sensor/vision/detections"
    VISION_ALIVE_S = 5.0              # wait for a floor frame only if one came lately
    CENTER_DEG = 8.0                  # object this close to straight ahead: ultrasonic gives its distance
    IMU_TOPIC = "sensor/imu/attitude"
    IMU_FRESH_S = 1.0                 # a yaw older than this is not used

    def __init__(self, arbiter, cfg):
        super().__init__(arbiter)
        self.turns = cfg.get("turns", 16)
        self.turn_deg = cfg.get("turn_deg", 22.5)        # calibrate: steps for a full turn
        self.turn = cfg.get("turn", "turn left")
        self.speed = cfg.get("speed", 60)
        self.settle_s = cfg.get("settle_s", 0.4)
        self.readings_needed = cfg.get("readings", 3)
        self.topic = cfg.get("topic", "sensor/ultrasonic/distance")
        self.sensor = sensor_of(self.topic)
        self.grid_cfg = {k: cfg[k] for k in ("cell_cm", "radius_cm", "beam_deg", "max_cm",
                                             "floor_beam_deg", "floor_max_cm") if k in cfg}
        self.phase = None                 # None | "measure" | "turn"
        self.samples = []
        self.readings = []
        self.measure_from = 0.0
        self.sent = False
        self.requested_by = None
        self.floor_points = []            # (heading_deg, cm or None) from the camera
        self.objects = []
        self.floor_frame = None           # newest floor/detections since settling
        self.seen_objects = None
        self.floor_seen_at = None
        self.yaw = None                   # newest IMU yaw (degrees, left positive) and when it came
        self.yaw_at = None
        self.prev_yaw = None              # yaw at the previous stop
        self.rotation = 0.0               # turned so far, unwrapped (left positive)
        self.imu_steps = []               # measured turn per step
        self.guessed_steps = 0            # steps without a fresh yaw

    def active(self):
        return self.phase is not None

    def request(self, payload):
        if self.active():
            return
        a = self.arbiter
        user = payload.get("user") if isinstance(payload, dict) else None
        self.requested_by = user if isinstance(user, str) else None
        if a.manual.active():
            self._publish("refused", "manual control active")
            return
        if not a.body_online:
            self._publish("refused", "body offline")
            return
        if not a.sensor_fresh(self.sensor):
            self._publish("refused", "no ultrasonic readings")
            return
        self.samples, self.floor_points, self.objects = [], [], []
        self.prev_yaw, self.rotation, self.imu_steps, self.guessed_steps = None, 0.0, [], 0
        self._measure()
        self._publish("scanning")

    def _measure(self):
        self.phase = "measure"
        self.readings = []
        self.floor_frame = None
        self.seen_objects = None
        self.measure_from = self.arbiter._mono() + self.settle_s

    def on_reading(self, suffix, payload):
        if not isinstance(payload, dict):
            return
        now = self.arbiter._mono()
        if suffix == self.FLOOR_TOPIC:
            self.floor_seen_at = now
        if suffix == self.IMU_TOPIC:
            yaw = payload.get("yaw")
            if isinstance(yaw, (int, float)) and not isinstance(yaw, bool):
                self.yaw, self.yaw_at = float(yaw), now
            return
        settled = self.phase == "measure" and now >= self.measure_from
        if not settled:
            return
        if suffix == self.topic:
            cm = payload.get("cm")
            if isinstance(cm, (int, float)) and not isinstance(cm, bool):
                self.readings.append(float(cm))
        elif suffix == self.FLOOR_TOPIC and isinstance(payload.get("bands"), list):
            self.floor_frame = payload["bands"]
        elif suffix == self.DETECTIONS_TOPIC and isinstance(payload.get("objects"), list):
            self.seen_objects = payload["objects"]

    def _vision_alive(self):
        return self.floor_seen_at is not None and self.arbiter._mono() - self.floor_seen_at <= self.VISION_ALIVE_S

    def on_rejected(self, payload):
        if self.pending and payload.get("id") == self.pending[0]:
            self.pending = None
            self._abort("body refused the turn: %s" % payload.get("reason", "?"))

    def _abort(self, reason):
        self.phase = None
        self.pending = None
        self._publish("aborted", reason)

    def tick(self):
        if not self.active():
            return
        a = self.arbiter
        now = a._mono()
        if a.manual.active():
            self._abort("manual control")
            return
        if not a.body_online:
            self._abort("body offline")
            return
        if self.phase == "turn":
            if not self.sent:
                if self.ready():
                    self.send(self.turn, self.speed)
                    self.sent = True
            elif self.pending is None and a.body_idle():
                self._measure()
            return
        # measure: the body has to stand still for settle_s first
        if not a.body_idle():
            self.measure_from = now + self.settle_s
            self.readings = []
            return
        timed_out = now - self.measure_from > self.READING_TIMEOUT_S
        if self.floor_frame is None and self._vision_alive() and not timed_out:
            return                        # a settled camera frame is on its way
        if len(self.readings) >= self.readings_needed:
            cm = statistics.median(self.readings)
        elif timed_out:
            if not a.sensor_fresh(self.sensor):
                self._abort("ultrasonic sensor stopped")
                return
            cm = None                     # sensor alive but no echo: nothing in range
        else:
            return
        heading = self._heading(now)
        self.samples.append((heading, None if cm is None else round(cm, 1)))
        self._add_vision(heading, cm)
        if self._sweep_done():
            self.phase = None
            self._publish("done")
            return
        self._publish("scanning")
        self.phase = "turn"
        self.sent = False

    def _imu_yaw(self, now):
        """The settled yaw at this stop, or None without a fresh one."""
        if self.yaw_at is None or now - self.yaw_at > self.IMU_FRESH_S or self.yaw_at < self.measure_from:
            return None
        return self.yaw

    def _heading(self, now):
        """Heading of this stop: measured turn since the last stop, else turn_deg."""
        yaw = self._imu_yaw(now)
        if self.samples:
            if yaw is not None and self.prev_yaw is not None:
                step = (yaw - self.prev_yaw + 180.0) % 360.0 - 180.0
                self.imu_steps.append(step)
            else:
                step = -self.turn_deg if "right" in self.turn else self.turn_deg
                self.guessed_steps += 1
            self.rotation += step
        self.prev_yaw = yaw
        return round(self.rotation % 360.0, 1)

    @property
    def heading_source(self):
        if not self.imu_steps:
            return "steps"
        return "imu" if not self.guessed_steps else "mixed"

    def _sweep_done(self):
        n = len(self.samples)
        if self.heading_source == "imu":
            # a measured full circle, minus half a step so the start is not measured twice
            return abs(self.rotation) >= 360.0 - self.turn_deg / 2.0 or n >= 2 * self.turns
        return n >= self.turns

    def _add_vision(self, heading, ultrasonic_cm):
        """Camera facts from this stop, turned into the scan's headings."""
        for band in self.floor_frame or []:
            if not isinstance(band, dict):
                continue
            bearing, cm = band.get("bearing_deg"), band.get("cm")
            if isinstance(bearing, (int, float)):
                self.floor_points.append((round((heading + bearing) % 360, 1),
                                          cm if isinstance(cm, (int, float)) else None))
        for o in self.seen_objects or []:
            bearing = o.get("bearing_deg") if isinstance(o, dict) else None
            if not isinstance(bearing, (int, float)) or not isinstance(o.get("label"), str):
                continue
            cm = o.get("floor_cm")
            if not isinstance(cm, (int, float)) and abs(bearing) <= self.CENTER_DEG:
                cm = ultrasonic_cm
            self.objects.append({"label": o["label"], "heading_deg": round((heading + bearing) % 360, 1),
                                 "cm": round(cm, 1) if isinstance(cm, (int, float)) else None,
                                 "score": o.get("score", 0)})

    def _publish(self, status, message=None):
        total = self.turns
        if status == "scanning" and len(self.samples) >= total:
            total = len(self.samples) + 1         # measured turns came up short: more steps
        measured = (round(statistics.mean(abs(d) for d in self.imu_steps), 1) if self.imu_steps else None)
        payload = localmap.map_payload(self.samples, status, total, self.turn_deg, self.arbiter._wall(),
                                       message=message, user=self.requested_by, floor=self.floor_points,
                                       objects=self.objects, heading_source=self.heading_source,
                                       turn_deg_measured=measured, **self.grid_cfg)
        self.arbiter.publish(self.map_topic, payload, 1, True)


class AgentGoals(Behavior):
    """Goals from the language model agent (agent/goal).

    The agent asks, the arbiter decides: a goal waits until the body is
    idle and is passed on as cmd/action with the agent's id, so the agent
    sees the body's state/motion and event/rejected for it. Manual control
    wins: while it is active, goals are refused on arbiter/rejected, as are
    goals that could not start within GOAL_WAIT_S. One goal at a time; a
    newer one replaces a waiting one.

    A drive (agent/drive) is a speed and turn rate several times a second
    under one id, passed on as cmd/drive under the same precedence. The body
    ends it when the updates stop, so refusing them is enough to stop it.
    """

    topic = "agent/goal"
    drive_topic = "agent/drive"

    def __init__(self, arbiter):
        super().__init__(arbiter)
        self.waiting = None               # (goal dict, mono time received)
        self.drive = None                 # (vx, mono time) passed on last
        self.drive_refused = None         # id refused last: a refused drive needs a new id

    def on_drive(self, payload):
        cmd_id = payload.get("id") if isinstance(payload, dict) else None
        if not isinstance(cmd_id, str) or not 0 < len(cmd_id) <= 64 or cmd_id == self.drive_refused:
            return
        a = self.arbiter
        vx, wz = payload.get("vx"), payload.get("wz")
        numbers = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (vx, wz))
        reason = ("invalid drive" if not numbers else "manual control active" if a.manual.active()
                  else "scan in progress" if a.scan.active() else None if a.body_online else "body busy or offline")
        if reason is not None:
            self.drive_refused = cmd_id
            self.reject(cmd_id, reason)
            return
        self.drive = (vx, a._mono())
        # the sender's ts: the body refuses updates that were held up on the way
        a.publish("cmd/drive", {"id": cmd_id, "vx": vx, "wz": wz, "ts": payload.get("ts")}, 0, False)

    def driving(self):
        return self.drive is not None and self.arbiter._mono() - self.drive[1] <= DRIVE_FRESH_S

    def named(self, motion):
        """state/motion for the rules: a drive that goes forward by its own name."""
        manual = self.arbiter.manual
        drive = manual.drive if manual.drive_id is not None else self.drive
        if motion.get("name") == "drive" and drive is not None and drive[0] > 0:
            return dict(motion, name=DRIVE_FORWARD)
        return motion

    def on_goal(self, payload):
        goal = self._valid(payload)
        if goal is None:
            cmd_id = payload.get("id") if isinstance(payload, dict) else None
            self.reject(cmd_id if isinstance(cmd_id, str) else None, "invalid goal")
            return
        if self.waiting:
            self.reject(self.waiting[0]["id"], "replaced by a newer goal")
        self.waiting = (goal, self.arbiter._mono())

    @staticmethod
    def _valid(payload):
        if not isinstance(payload, dict):
            return None
        cmd_id, name = payload.get("id"), payload.get("name")
        steps, speed = payload.get("steps", 1), payload.get("speed", 50)
        if not (isinstance(cmd_id, str) and 0 < len(cmd_id) <= 64 and isinstance(name, str) and name):
            return None
        for value, hi in ((steps, 10), (speed, 100)):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= hi:
                return None
        return {"id": cmd_id, "name": name, "steps": steps, "speed": speed}

    def active(self):
        return self.waiting is not None or self.pending is not None or self.driving()

    def reject(self, cmd_id, reason):
        self.arbiter.publish("arbiter/rejected", {"id": cmd_id, "reason": reason, "ts": self.arbiter._wall()}, 1, False)

    def tick(self):
        if not self.waiting:
            return
        goal, received = self.waiting
        if self.arbiter.manual.active() or self.arbiter.scan.active():
            self.waiting = None
            self.reject(goal["id"], "manual control active" if self.arbiter.manual.active() else "scan in progress")
            return
        if self.ready():
            self.waiting = None
            self.send(goal["name"], goal["speed"], steps=goal["steps"], cmd_id=goal["id"])
        elif self.arbiter._mono() - received > GOAL_WAIT_S:
            self.waiting = None
            self.reject(goal["id"], "body busy or offline")


class GestureGoals(Behavior):
    """Gestures in front of the camera: right arm up -> stand, left arm up -> sit, wave -> wave.

    Only looked for while nothing else moves the robot: its own steps move
    the camera, and a standing person then seems to wave. Plain goals, so
    every safety stop wins. With the body service off nothing can move either:
    gestures are then still found and reported, with no action.
    """

    POSE_TOPIC = "sensor/vision/pose"
    GESTURE_TOPIC = "arbiter/gesture"
    ACTIONS = {RIGHT_UP: "stand", LEFT_UP: "sit", WAVE: "wave"}

    def __init__(self, arbiter, cfg):
        super().__init__(arbiter)
        self.enabled = cfg.get("enabled", True)
        self.speed = cfg.get("speed", 60)
        self.settle_s = cfg.get("settle_s", 1.0)      # after a movement the picture still shakes
        self.tracker = Gestures()
        self.quiet_from = 0.0

    def free(self):
        a = self.arbiter
        return not (a.manual.active() or a.scan.active() or a.agent.active() or a.agent_busy or a.mcp_busy)

    def on_reading(self, suffix, payload):
        if not self.enabled or suffix != self.POSE_TOPIC or not isinstance(payload, dict):
            return
        a = self.arbiter
        now = a._mono()
        if not self.free() or (a.body_online and not self.ready()):
            self.tracker.reset()
            self.quiet_from = now + self.settle_s
            return
        if now < self.quiet_from:
            return
        gesture = self.tracker.feed(payload.get("keypoints"), now)
        if gesture is None:
            return
        if not a.body_online:
            a.publish(self.GESTURE_TOPIC, {"gesture": gesture, "action": None, "reason": "body is off",
                                           "ts": a._wall()}, 1, False)
            return
        action = self.ACTIONS[gesture]
        a.publish(self.GESTURE_TOPIC, {"gesture": gesture, "action": action, "ts": a._wall()}, 1, False)
        self.send(action, self.speed)


class Wander(Behavior):
    """Optional demo goal: walk forward, turn away from obstacles.

    Off by default. Only acts on fresh distance readings while the body is
    online and idle, one command at a time, and pauses while the gamepad
    or the agent or an MCP client is in use. The safety stop rule still does the actual emergency stop.
    """

    def __init__(self, arbiter, cfg):
        super().__init__(arbiter)
        self.enabled = cfg.get("enabled", False)
        self.topic = cfg.get("topic", "sensor/ultrasonic/distance")
        self.sensor = sensor_of(self.topic)
        self.clear_cm = cfg.get("clear_cm", 25.0)
        self.speed = cfg.get("speed", 70)
        self.turn = cfg.get("turn", "turn left")
        self.distance = None

    def on_reading(self, suffix, payload):
        if suffix == self.topic and isinstance(payload, dict):
            cm = payload.get("cm")
            if isinstance(cm, (int, float)) and not isinstance(cm, bool):
                self.distance = cm

    def tick(self):
        a = self.arbiter
        if not self.enabled or self.distance is None or not a.sensor_fresh(self.sensor):
            return
        if a.manual.active() or a.scan.active() or a.agent_busy or a.mcp_busy or a.agent.active() or not self.ready():
            return
        self.send("forward" if self.distance > self.clear_cm else self.turn, self.speed)
