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

Corrections, each only when its own checks pass:
- yaw drift: while the body has stood still for STILL_AFTER_S, a slow
  turn the IMU reports is drift; its rate is learned and subtracted.
- ultrasonic: a straight walk toward (or away from) a flat surface makes
  the echo shrink (or grow) by the distance really walked; a line fit
  over the walk replaces the step estimate, and learns step_cm.
- floor flow (sensor/vision/flow): the camera's top-view floor motion,
  summed over a walk with enough textured frames; used when the
  ultrasonic check fails, also learns step_cm.
- scan matching: after a look-around scan (map/local done), its echoes
  and floor edges are shifted (+-30 cm) and turned (+-10 deg) against the
  map from before the scan; a clearly better fit moves the pose.

Grid: world-fixed cells of cell_cm, scores between -LIMIT and +LIMIT.
Each ultrasonic reading, each camera floor band and each obstacle column
of the camera depth grid (sensor/vision/depth) is drawn from the
current pose as a cone: cells before the echo get freer, the arc at the
echo gets more occupied. Coordinates: heading 0 = where the crawler faced
when mapping started, counter-clockwise positive; x to the right of that,
y ahead (as on screen, up = ahead).

map/world (retained, every publish_s while mapping):
    {"status": "mapping", "pose": {"x_cm", "y_cm", "heading_deg"},
     "heading_deg", "grid": [str], "cell_cm", "radius_cm",
     "trail": [[dx_cm, dy_cm], ...], "distance_cm", "step_cm" (learned),
     "yaw_bias_deg_s", "corrections": {"ultrasonic", "flow", "scan",
     "rejected"}, "since", "ts"}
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
STILL_AFTER_S = 1.0           # body idle this long: the IMU's turning is drift
STILL_RATE_DEG_S = 3.0        # faster than this while idle: really turned (pushed, picked up)
BIAS_GAIN = 0.05
MAX_BIAS_DEG_S = 0.5
STEP_GAIN = 0.3               # how fast step_cm follows a measured walk
STEP_RANGE_CM = (1.5, 8.0)
FLOW_MIN_QUALITY = 0.15       # services/vision/flow.MIN_QUALITY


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
        self.last_yaw = None
        self.yaw_t = None
        self.bias = 0.0                       # deg/s of yaw drift, learned while standing still
        self.still = False                    # set by the mapper from state/motion
        self.commands = collections.OrderedDict()     # id -> (name, steps, speed)
        self.walk = None                      # the running walk: dict
        self.finished = None                  # the last finished walk, taken by the mapper
        self.last_t = None

    def on_yaw(self, yaw, now=None):
        if self.last_yaw is None:
            self.last_yaw, self.yaw_t = yaw, now
            return
        delta = (yaw - self.last_yaw + 180.0) % 360.0 - 180.0
        dt = now - self.yaw_t if now is not None and self.yaw_t is not None else 0.0
        self.last_yaw, self.yaw_t = yaw, now
        if self.still and dt > 0 and abs(delta) / dt < STILL_RATE_DEG_S:
            # standing still: whatever turn the IMU reports is drift
            self.bias += BIAS_GAIN * (delta / dt - self.bias)
            self.bias = max(-MAX_BIAS_DEG_S, min(MAX_BIAS_DEG_S, self.bias))
            return
        self.heading = wrap360(self.heading + delta - self.bias * dt)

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
            w = self.walk
            clean = status == "idle" and cmd_id == w["id"] and not w["stopped"]
            if clean:                                 # ended normally: all steps were made
                self._move(w["budget"] - w["done"], w["sign"])
                w["done"] = w["budget"]
            self.finished = dict(w, t1=now, heading1=self.heading, clean=clean)
            self.walk = None
        if status == "running" and self.walk is None and cmd_id in self.commands:
            name, steps, speed = self.commands[cmd_id]
            pace = self.step_cm / (self.step_s * 100.0 / speed)        # cm per second
            self.walk = {"id": cmd_id, "sign": WALKS[name], "steps": steps, "budget": steps * self.step_cm,
                         "done": 0.0, "pace": pace, "stopped": False, "t0": now, "heading0": self.heading}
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

    def correct(self, delta_cm, heading, sign):
        """A walk was delta_cm longer (negative: shorter) than counted."""
        dx, dy = direction(heading)
        self.x += dx * delta_cm * sign
        self.y += dy * delta_cm * sign
        self.distance = max(0.0, self.distance + delta_cm)


def line_fit(points):
    """(slope, intercept, rms residual) of y over t for [(t, y)]."""
    n = len(points)
    mt = sum(t for t, _ in points) / n
    my = sum(y for _, y in points) / n
    var = sum((t - mt) ** 2 for t, _ in points)
    if var <= 1e-12:
        return None
    slope = sum((t - mt) * (y - my) for t, y in points) / var
    intercept = my - slope * mt
    rms = math.sqrt(sum((y - intercept - slope * t) ** 2 for t, y in points) / n)
    return slope, intercept, rms


def wrap180(deg):
    return (deg + 180.0) % 360.0 - 180.0


class WorldMapper:
    """on_message(suffix, payload, retain), tick(); publish(suffix, payload, qos, retain)."""

    MAP_TOPIC = "map/world"
    IMU_TOPIC = "sensor/imu/attitude"
    IMU_STATUS_TOPIC = "sensor/imu/status"
    DISTANCE_TOPIC = "sensor/ultrasonic/distance"
    FLOOR_TOPIC = "sensor/vision/floor"
    FLOW_TOPIC = "sensor/vision/flow"
    DEPTH_TOPIC = "sensor/vision/depth"
    SCAN_TOPIC = "map/local"
    MOTION_TOPIC = "state/motion"
    ACTION_TOPIC = "cmd/action"
    STOP_TOPIC = "event/stop"
    # ultrasonic walk check
    RANGE_MIN_READINGS = 4
    RANGE_MAX_CM = 150.0
    RANGE_MAX_RMS_CM = 2.0
    RANGE_MAX_TURN_DEG = 5.0
    COVERAGE = 0.6                    # share of the walk the readings (or good flow frames) must span
    PLAUSIBLE = (0.3, 1.6)            # measured / counted distance outside this: not believed
    # scan matching
    SCAN_SHIFT_CM = 30.0
    SCAN_TURN_DEG = 10.0
    SCAN_MAX_POINTS = 120
    SCAN_MIN_KNOWN = 8                # occupied cells around the scan in the old map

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
        self.learn_step = bool(cfg.get("learn_step", True))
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
        # depth grid columns: only obstacles are drawn (the floor bands already clear the floor)
        self.depth_beam_deg = float(cfg.get("depth_beam_deg", 6.0))
        self.depth_every_s = float(cfg.get("depth_every_s", 0.5))
        self.trail_len = int(cfg.get("trail", 60))
        self._reset()
        self.yaw_at = None
        self.tilt = 0.0
        self.imu_online = None
        self.motion_status = None
        self.idle_since = None
        self._last_publish = None
        self._last_decay = None
        self._waiting_sent = False

    def _reset(self):
        self.grid = Grid(self.cell_cm)
        self.pose = DeadReckoning(self.step_cm, self.step_s)
        self.trail = collections.deque(maxlen=self.trail_len)
        self.since = None
        self._last_distance = self._last_floor = self._last_depth = None
        self._last_range = None               # (t, cm) of the newest echo
        self._walk_ranges = []                # echoes during the running walk
        self._walk_flow = []                  # (dt, ahead_cm) of good flow frames during it
        self._scan = None                     # pose and old map at the start of a scan
        self.corrections = {"ultrasonic": 0, "flow": 0, "scan": 0, "rejected": 0}

    @property
    def mapping(self):
        return self.yaw_at is not None and self._mono() - self.yaw_at <= IMU_LOST_S

    def _usable(self, now):
        """Sensor readings are drawn only with a fresh heading and the crawler upright."""
        return self.yaw_at is not None and now - self.yaw_at <= IMU_FRESH_S and self.tilt <= self.tilt_max_deg

    def _still(self, now):
        return (self.motion_status == "idle" and self.idle_since is not None
                and now - self.idle_since >= STILL_AFTER_S and self.pose.walk is None)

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
                self.pose.still = self._still(now)
                self.pose.on_yaw(float(yaw), now)
                self.yaw_at = now
                if self.since is None:
                    self.since = self._wall()
            tilt = payload.get("tilt")
            if isinstance(tilt, (int, float)) and not isinstance(tilt, bool):
                self.tilt = float(tilt)
        elif suffix == self.ACTION_TOPIC:
            self.pose.on_command(payload)
        elif suffix == self.MOTION_TOPIC:
            self._on_motion(payload, now)
        elif suffix == self.STOP_TOPIC:
            self.pose.on_stop(now)
        elif suffix == self.DISTANCE_TOPIC:
            cm = payload.get("cm")
            cm = float(cm) if isinstance(cm, (int, float)) and not isinstance(cm, bool) and cm > 0 else None
            self._last_range = (now, cm)
            if self.pose.walk is not None:
                self._walk_ranges.append((now, cm))
            if not self._usable(now):
                return
            if self._last_distance is not None and now - self._last_distance < self.distance_every_s:
                return
            self._last_distance = now
            self.pose.advance(now)
            # no echo: free only up to no_echo_cm, the beam fades long before its nominal range
            self.grid.cone(self.pose.x, self.pose.y, self.pose.heading, cm, self.beam_deg,
                           self.max_cm if cm is not None else self.no_echo_cm)
        elif suffix == self.FLOW_TOPIC:
            ahead, dt, quality = payload.get("ahead_cm"), payload.get("dt_s"), payload.get("quality")
            if self.pose.walk is not None and all(isinstance(v, (int, float)) for v in (ahead, dt, quality)) \
                    and quality >= FLOW_MIN_QUALITY and 0 < dt < 1.0:
                self._walk_flow.append((float(dt), float(ahead)))
        elif suffix == self.SCAN_TOPIC:
            self._on_scan(payload)
        elif suffix == self.DEPTH_TOPIC and self._usable(now) and payload.get("status") == "ok" \
                and isinstance(payload.get("columns"), list):
            if self._last_depth is not None and now - self._last_depth < self.depth_every_s:
                return
            self._last_depth = now
            self.pose.advance(now)
            for col in payload["columns"]:
                if not isinstance(col, dict):
                    continue
                bearing, cm = col.get("bearing_deg"), col.get("cm")
                if isinstance(bearing, (int, float)) and isinstance(cm, (int, float)) and not isinstance(cm, bool) \
                        and 0 < cm <= self.floor_max_cm:
                    self.grid.cone(self.pose.x, self.pose.y, self.pose.heading + bearing, float(cm),
                                   self.depth_beam_deg, self.floor_max_cm)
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

    # --- walks: measured distance instead of counted steps ---

    def _on_motion(self, payload, now):
        status = payload.get("status")
        if status != self.motion_status:
            self.idle_since = now if status == "idle" else None
        self.motion_status = status
        walking = self.pose.walk is not None
        self.pose.on_motion(payload, now)
        if not walking and self.pose.walk is not None:          # a walk started
            self._walk_ranges = []
            if self._last_range is not None and now - self._last_range[0] <= 0.5:
                self._walk_ranges.append(self._last_range)
            self._walk_flow = []
        if self.pose.finished is not None:
            walk, self.pose.finished = self.pose.finished, None
            self._correct(walk)

    def _correct(self, w):
        counted = w["done"]
        if counted < 2.0 or not self.mapping:
            return
        measured, source = self._range_travel(w), "ultrasonic"
        if measured is None:
            measured, source = self._flow_travel(w), "flow"
        if measured is None:
            return
        if not self.PLAUSIBLE[0] * counted <= measured <= self.PLAUSIBLE[1] * counted:
            self.corrections["rejected"] += 1         # probably not the same surface, or a bad flow
            return
        self.pose.correct(measured - counted, w["heading1"], w["sign"])
        self.corrections[source] += 1
        if w["clean"] and self.learn_step:
            lo, hi = STEP_RANGE_CM
            step = self.pose.step_cm + STEP_GAIN * (measured / w["steps"] - self.pose.step_cm)
            self.pose.step_cm = max(lo, min(hi, step))

    def _range_travel(self, w):
        """Distance walked from the echo's change, or None if the walk was no clean range measurement."""
        t0, t1 = w["t0"], w["t1"]
        if abs(wrap180(w["heading1"] - w["heading0"])) > self.RANGE_MAX_TURN_DEG or t1 <= t0:
            return None
        points = [(t, cm) for t, cm in self._walk_ranges if t0 - 0.5 <= t <= t1 + 0.3]
        if len(points) < self.RANGE_MIN_READINGS or any(cm is None or cm > self.RANGE_MAX_CM for _, cm in points):
            return None
        if points[-1][0] - points[0][0] < self.COVERAGE * (t1 - t0):
            return None
        fit = line_fit(points)
        if fit is None or fit[2] > self.RANGE_MAX_RMS_CM:
            return None
        travel = -w["sign"] * fit[0] * (t1 - t0)     # forward: the echo shrinks
        return travel if travel > 0 else None

    def _flow_travel(self, w):
        duration = w["t1"] - w["t0"]
        covered = sum(dt for dt, _ in self._walk_flow)
        if duration <= 0 or covered < self.COVERAGE * duration:
            return None
        travel = w["sign"] * sum(ahead for _, ahead in self._walk_flow) * min(1.0, duration / covered)
        return travel if travel > 0 else None

    # --- scans: fit the look-around against the map from before ---

    def _on_scan(self, payload):
        status = payload.get("status")
        if status == "scanning" and self._scan is None and self.mapping:
            p = self.pose
            self._scan = {"x": p.x, "y": p.y, "heading": p.heading, "old": dict(self.grid.cells)}
        elif status == "done" and self._scan is not None:
            scan, self._scan = self._scan, None
            self._match_scan(scan, payload)
        elif status in ("aborted", "refused"):
            self._scan = None

    def _match_scan(self, scan, payload):
        polar = []
        for key in ("samples", "floor"):
            for s in payload.get(key) or []:
                if not isinstance(s, dict):
                    continue
                h, cm = s.get("heading_deg"), s.get("cm")
                if isinstance(h, (int, float)) and isinstance(cm, (int, float)) and 0 < cm <= self.RANGE_MAX_CM:
                    polar.append((float(h), float(cm)))
        if len(polar) > self.SCAN_MAX_POINTS:
            polar = polar[::int(math.ceil(len(polar) / self.SCAN_MAX_POINTS))]
        old, cell = scan["old"], self.cell_cm
        known = sum(1 for (i, j), v in old.items() if v > SHOW
                    and math.hypot((i + 0.5) * cell - scan["x"], (j + 0.5) * cell - scan["y"]) <= 200)
        if len(polar) < 6 or known < self.SCAN_MIN_KNOWN:
            return                            # first visit: nothing to fit against

        def score(dx, dy, turn):
            total = 0
            for h, cm in polar:
                ux, uy = direction(scan["heading"] + turn + h)
                v = old.get(self.grid.key(scan["x"] + dx + ux * cm, scan["y"] + dy + uy * cm), 0.0)
                total += 1 if v > SHOW else -1 if v < -SHOW else 0
            return total

        steps = int(self.SCAN_SHIFT_CM // cell)
        turns = [k * 2.5 for k in range(-int(self.SCAN_TURN_DEG / 2.5), int(self.SCAN_TURN_DEG / 2.5) + 1)]
        zero = score(0.0, 0.0, 0.0)
        best = (zero, 0.0, 0.0, 0.0)
        for turn in turns:
            for i in range(-steps, steps + 1):
                for j in range(-steps, steps + 1):
                    s = score(i * cell, j * cell, turn)
                    # ties go to the smaller correction
                    if s > best[0] or (s == best[0] and abs(i) + abs(j) + abs(turn) / 2.5
                                       < abs(best[1]) / cell + abs(best[2]) / cell + abs(best[3]) / 2.5):
                        best = (s, i * cell, j * cell, turn)
        s, dx, dy, turn = best
        if s < max(6, 0.25 * len(polar)) or s - zero < 3 or (dx, dy, turn) == (0.0, 0.0, 0.0):
            return
        self.pose.x += dx
        self.pose.y += dy
        self.pose.heading = wrap360(self.pose.heading + turn)
        self.corrections["scan"] += 1

    # --- periodic ---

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
            "step_cm": round(p.step_cm, 2),
            "yaw_bias_deg_s": round(p.bias, 3),
            "corrections": dict(self.corrections),
            "since": self.since,
            "ts": self._wall(),
        }
