"""Live map while the crawler moves: dead reckoning plus a fading grid.

Pure logic without MQTT (see __main__.py). Runs only while the IMU sends
yaw: without a measured heading, a walking legged robot loses its
direction within a few steps and the map would smear.

Pose: heading from the IMU's yaw (relative to the first yaw seen), distance
from the walking commands (cmd/action "forward"/"backward" with steps):
while one runs, the pose advances at an assumed pace, capped at steps x
step_cm; a command that ends normally is topped up to steps x step_cm,
one that was stopped (event/stop) keeps what was covered so far. Legs
slip, so the pose drifts; old cells fade (decay_per_s) for that reason.

Grid: world-fixed cells of cell_cm, scores between -LIMIT and +LIMIT.
Each ultrasonic reading and each camera floor band is drawn from the
current pose as a cone: cells before the echo get freer, the arc at the
echo gets more occupied. Coordinates: heading 0 = where the crawler faced
when mapping started, counter-clockwise positive; x to the right of that,
y ahead (as on screen, up = ahead).

map/world (retained, every publish_s while mapping):
    {"status": "mapping", "pose": {"x_cm", "y_cm", "heading_deg"},
     "heading_deg", "grid": [str], "cell_cm", "radius_cm",
     "trail": [[dx_cm, dy_cm], ...], "distance_cm", "since", "ts"}
grid rows are a window of radius_cm around the crawler, world-aligned
(row 0 = farthest ahead), cells "#" occupied, "." free, "?" unknown;
trail points are relative to the crawler. Without IMU: {"status":
"waiting_imu", "ts"} once.
"""
import collections
import math

WALKS = {"forward": 1.0, "backward": -1.0}
LIMIT = 3.0
OCCUPIED_W = 1.0
FREE_W = 0.4
SHOW = 0.6                    # |score| above this is shown as occupied/free
IMU_FRESH_S = 1.0
IMU_LOST_S = 5.0              # pause mapping after this long without yaw


def direction(heading_deg):
    """Unit vector (x right, y ahead) of a heading (0 = ahead, left positive)."""
    a = math.radians(heading_deg)
    return -math.sin(a), math.cos(a)


def wrap360(deg):
    return deg % 360.0


class Grid:

    def __init__(self, cell_cm=5.0):
        self.cell = cell_cm
        self.cells = {}                       # (i, j) -> score

    def key(self, x, y):
        return int(math.floor(x / self.cell)), int(math.floor(y / self.cell))

    def cone(self, x, y, heading_deg, cm, beam_deg, max_cm):
        """One reading from (x, y): free up to cm, occupied at cm; cm None = free up to max_cm."""
        hit = cm is not None and cm <= max_cm
        reach = min(cm, max_cm) if cm is not None else max_cm
        if reach <= 0:
            return
        spread = math.radians(beam_deg)
        rays = max(1, int(math.ceil(spread * reach / self.cell)) + 1)
        rays += 1 - rays % 2                  # odd: one ray straight along the heading
        free, occupied = set(), set()
        for k in range(rays):
            angle = heading_deg + (beam_deg * (k / (rays - 1) - 0.5) if rays > 1 else 0.0)
            dx, dy = direction(angle)
            d = 0.0
            while d < reach - self.cell / 2:
                free.add(self.key(x + dx * d, y + dy * d))
                d += self.cell / 2
            if hit:
                occupied.add(self.key(x + dx * reach, y + dy * reach))
        for c in free - occupied:
            self.cells[c] = max(-LIMIT, self.cells.get(c, 0.0) - FREE_W)
        for c in occupied:
            self.cells[c] = min(LIMIT, self.cells.get(c, 0.0) + OCCUPIED_W)

    def decay(self, factor):
        for c in list(self.cells):
            v = self.cells[c] * factor
            if abs(v) < 0.05:
                del self.cells[c]
            else:
                self.cells[c] = v

    def window(self, x, y, radius_cm):
        """Rows of "#", "." and "?" around (x, y), row 0 = farthest ahead."""
        n = int(round(2 * radius_cm / self.cell))
        half = n / 2.0
        rows = []
        for r in range(n):
            cy = y + (half - r - 0.5) * self.cell
            row = []
            for c in range(n):
                cx = x + (c - half + 0.5) * self.cell
                v = self.cells.get(self.key(cx, cy), 0.0)
                row.append("#" if v > SHOW else "." if v < -SHOW else "?")
            rows.append("".join(row))
        return rows


class DeadReckoning:
    """Pose from the IMU's yaw and the walking commands."""

    def __init__(self, step_cm=4.5, step_s=0.5):
        self.step_cm = step_cm
        self.step_s = step_s                  # seconds per step at speed 100
        self.x = self.y = 0.0
        self.heading = 0.0
        self.distance = 0.0
        self.yaw0 = None
        self.commands = collections.OrderedDict()     # id -> (name, steps, speed)
        self.walk = None                      # the running walk: dict
        self.last_t = None

    def on_yaw(self, yaw):
        if self.yaw0 is None:
            self.yaw0 = yaw
        self.heading = wrap360(yaw - self.yaw0)

    def on_command(self, payload):
        cmd_id, name = payload.get("id"), payload.get("name")
        if not isinstance(cmd_id, str) or name not in WALKS:
            return
        steps = payload.get("steps", 1)
        speed = payload.get("speed", 50)
        steps = steps if isinstance(steps, int) and not isinstance(steps, bool) and steps > 0 else 1
        speed = speed if isinstance(speed, (int, float)) and not isinstance(speed, bool) and speed > 0 else 50
        self.commands[cmd_id] = (name, steps, speed)
        while len(self.commands) > 32:
            self.commands.popitem(last=False)

    def on_motion(self, payload, now):
        status, cmd_id = payload.get("status"), payload.get("command_id")
        if self.walk is not None and (cmd_id != self.walk["id"] or status != "running"):
            self.advance(now)
            if status == "idle" and cmd_id == self.walk["id"] and not self.walk["stopped"]:
                self._move(self.walk["budget"] - self.walk["done"], self.walk["sign"])   # ended normally
            self.walk = None
        if status == "running" and self.walk is None and cmd_id in self.commands:
            name, steps, speed = self.commands[cmd_id]
            pace = self.step_cm / (self.step_s * 100.0 / speed)        # cm per second
            self.walk = {"id": cmd_id, "sign": WALKS[name], "budget": steps * self.step_cm, "done": 0.0,
                         "pace": pace, "stopped": False}
            self.last_t = now

    def on_stop(self, now):
        if self.walk is not None:
            self.advance(now)
            self.walk["stopped"] = True

    def advance(self, now):
        if self.walk is None or self.last_t is None or self.walk["stopped"]:
            self.last_t = now
            return
        d = min(self.walk["pace"] * max(0.0, now - self.last_t), self.walk["budget"] - self.walk["done"])
        self.last_t = now
        if d > 0:
            self.walk["done"] += d
            self._move(d, self.walk["sign"])

    def _move(self, d, sign):
        if d <= 0:
            return
        dx, dy = direction(self.heading)
        self.x += dx * d * sign
        self.y += dy * d * sign
        self.distance += d


class WorldMapper:
    """on_message(suffix, payload, retain), tick(); publish(suffix, payload, qos, retain)."""

    MAP_TOPIC = "map/world"
    IMU_TOPIC = "sensor/imu/attitude"
    IMU_STATUS_TOPIC = "sensor/imu/status"
    DISTANCE_TOPIC = "sensor/ultrasonic/distance"
    FLOOR_TOPIC = "sensor/vision/floor"
    MOTION_TOPIC = "state/motion"
    ACTION_TOPIC = "cmd/action"
    STOP_TOPIC = "event/stop"

    def __init__(self, publish, cfg=None, mono=None, wall=None):
        import time
        cfg = cfg or {}
        self.publish = publish
        self._mono = mono or time.monotonic
        self._wall = wall or time.time
        self.cell_cm = float(cfg.get("cell_cm", 5.0))
        self.radius_cm = float(cfg.get("radius_cm", 150.0))
        self.step_cm = float(cfg.get("step_cm", 4.5))
        self.step_s = float(cfg.get("step_s", 0.5))
        self.decay_per_s = float(cfg.get("decay_per_s", 0.99))
        self.beam_deg = float(cfg.get("beam_deg", 15.0))
        self.max_cm = float(cfg.get("max_cm", 200.0))
        self.no_echo_cm = float(cfg.get("no_echo_cm", 100.0))
        self.floor_beam_deg = float(cfg.get("floor_beam_deg", 2.5))
        self.floor_max_cm = float(cfg.get("floor_max_cm", 150.0))
        self.publish_s = float(cfg.get("publish_s", 1.0))
        self.tilt_max_deg = float(cfg.get("tilt_max_deg", 25.0))
        self.distance_every_s = float(cfg.get("distance_every_s", 0.2))
        self.floor_every_s = float(cfg.get("floor_every_s", 0.5))
        self.trail_len = int(cfg.get("trail", 60))
        self._reset()
        self.yaw_at = None
        self.tilt = 0.0
        self.imu_online = None
        self._last_publish = None
        self._last_decay = None
        self._waiting_sent = False

    def _reset(self):
        self.grid = Grid(self.cell_cm)
        self.pose = DeadReckoning(self.step_cm, self.step_s)
        self.trail = collections.deque(maxlen=self.trail_len)
        self.since = None
        self._last_distance = self._last_floor = None

    @property
    def mapping(self):
        return self.yaw_at is not None and self._mono() - self.yaw_at <= IMU_LOST_S

    def _usable(self, now):
        """Sensor readings are drawn only with a fresh heading and the crawler upright."""
        return self.yaw_at is not None and now - self.yaw_at <= IMU_FRESH_S and self.tilt <= self.tilt_max_deg

    def on_message(self, suffix, payload, retain=False):
        if not isinstance(payload, dict):
            return
        now = self._mono()
        if suffix == self.IMU_STATUS_TOPIC:
            online = payload.get("status") == "online"
            if online and self.imu_online is False:
                # the IMU service restarted: its yaw starts from zero again, so does the map
                self._reset()
                self.yaw_at = None
            self.imu_online = online
            return
        if retain and suffix != self.MOTION_TOPIC:
            return                            # an old reading is not a fact about now
        if suffix == self.IMU_TOPIC:
            yaw = payload.get("yaw")
            if isinstance(yaw, (int, float)) and not isinstance(yaw, bool):
                self.pose.advance(now)        # the part walked so far belongs to the old heading
                self.pose.on_yaw(float(yaw))
                self.yaw_at = now
                if self.since is None:
                    self.since = self._wall()
            tilt = payload.get("tilt")
            if isinstance(tilt, (int, float)) and not isinstance(tilt, bool):
                self.tilt = float(tilt)
        elif suffix == self.ACTION_TOPIC:
            self.pose.on_command(payload)
        elif suffix == self.MOTION_TOPIC:
            self.pose.on_motion(payload, now)
        elif suffix == self.STOP_TOPIC:
            self.pose.on_stop(now)
        elif suffix == self.DISTANCE_TOPIC and self._usable(now):
            if self._last_distance is not None and now - self._last_distance < self.distance_every_s:
                return
            self._last_distance = now
            self.pose.advance(now)
            cm = payload.get("cm")
            cm = float(cm) if isinstance(cm, (int, float)) and not isinstance(cm, bool) and cm > 0 else None
            # no echo: free only up to no_echo_cm, the beam fades long before its nominal range
            self.grid.cone(self.pose.x, self.pose.y, self.pose.heading, cm, self.beam_deg,
                           self.max_cm if cm is not None else self.no_echo_cm)
        elif suffix == self.FLOOR_TOPIC and self._usable(now) and isinstance(payload.get("bands"), list):
            if self._last_floor is not None and now - self._last_floor < self.floor_every_s:
                return
            self._last_floor = now
            self.pose.advance(now)
            for band in payload["bands"]:
                if not isinstance(band, dict):
                    continue
                bearing, cm = band.get("bearing_deg"), band.get("cm")
                if not isinstance(bearing, (int, float)):
                    continue
                cm = float(cm) if isinstance(cm, (int, float)) and not isinstance(cm, bool) else None
                self.grid.cone(self.pose.x, self.pose.y, self.pose.heading + bearing, cm,
                               self.floor_beam_deg, self.floor_max_cm)

    def tick(self):
        now = self._mono()
        if not self.mapping:
            if not self._waiting_sent:
                self._waiting_sent = True
                self.publish(self.MAP_TOPIC, {"status": "waiting_imu", "ts": self._wall()}, 0, True)
            return
        self._waiting_sent = False
        self.pose.advance(now)
        if self._last_decay is None:
            self._last_decay = now
        elif now - self._last_decay >= 1.0:
            self.grid.decay(self.decay_per_s ** (now - self._last_decay))
            self._last_decay = now
        if self._last_publish is not None and now - self._last_publish < self.publish_s:
            return
        self._last_publish = now
        p = self.pose
        if not self.trail or math.hypot(self.trail[-1][0] - p.x, self.trail[-1][1] - p.y) >= self.cell_cm:
            self.trail.append((p.x, p.y))
        self.publish(self.MAP_TOPIC, self.payload(), 0, True)

    def payload(self):
        p = self.pose
        return {
            "status": "mapping",
            "pose": {"x_cm": round(p.x, 1), "y_cm": round(p.y, 1), "heading_deg": round(p.heading, 1)},
            "heading_deg": round(p.heading, 1),
            "grid": self.grid.window(p.x, p.y, self.radius_cm),
            "cell_cm": self.cell_cm,
            "radius_cm": self.radius_cm,
            "trail": [[round(x - p.x, 1), round(y - p.y, 1)] for x, y in self.trail],
            "distance_cm": round(p.distance, 1),
            "since": self.since,
            "ts": self._wall(),
        }
