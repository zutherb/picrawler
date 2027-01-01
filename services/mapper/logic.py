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
- compass (compass.py): standing where it stood before, facing the same way,
  north must still be where it was; otherwise the heading has drifted.
- ultrasonic: a straight walk toward (or away from) a flat surface makes
  the echo shrink (or grow) by the distance really walked; a line fit
  over the walk replaces the step estimate, and learns step_cm.
- floor flow (sensor/vision/flow): the camera's top-view floor motion,
  summed over a walk with enough textured frames; used when the
  ultrasonic check fails, also learns step_cm.
- scan matching: after a look-around scan (map/local done), its echoes
  and floor edges, plus the depth grid's obstacle columns seen while it
  turned (up to scan_depth_max_cm, direction from the IMU), are shifted
  (+-30 cm) and turned (+-10 deg) against the map from before the scan; a
  clearly better fit moves the pose.

Quiet step calibration: around every straight walk of at least
CAL_MIN_STEPS the echo is averaged while the body stands still, before the
walk and after it has settled. Standing echoes are far steadier than the
ones taken while walking, so their difference over the step count is the
best step length measurement there is; step_cm follows it (CAL_GAIN).
Needs a flat surface 20-150 cm ahead and nothing more; the calibrate_step
mission (services/agent) does exactly such walks on request.

Recognized objects (sensor/vision/detections with bearing and floor
distance): things that stay put (not people, animals, balls) are drawn as
obstacles where their foot meets the floor and kept as named landmarks
(merged within OBJECT_MERGE_CM); map/world, map/room and the store carry
them, so the map says where the sofa or the table is.

Exploring a room (the explore_room mission, agent/mission started/ended):
the grid stops fading, map/frontier says once a second where to go next
(explore.py), and when the mission ends the explored area is kept as the
room map (map/room, retained, and in the store). Meanwhile every point of
the camera's depth point cloud (sensor/vision/points, 32 x 32 per frame:
bearing, distance, height above the floor) is counted in voxels of
cell_cm x cell_cm x VOXEL_CM; without the cloud (older vision service) the
depth grid's obstacle cells stand in;
voxels seen at least VOXEL_MIN_HITS times go into the room as a simple
3D model: "voxels": [[col, row, level, hits]] in the room grid's
columns/rows, level = height // VOXEL_CM.

Rooms: a room explored by name ("erkunde die Küche") or named where the
crawler stands (agent/room {"name"}, "das ist die Küche") is kept with its
centre and radius; explored without a name it is "Raum N". explore_home
explores like explore_room with home_bound_cm ("erkunde die Wohnung").
map/rooms (retained): {"rooms": [{"name", "x_cm", "y_cm", "radius_cm",
"free_m2"}], "current": the room it stands in or None, "usable", "ts"}.
Rooms are in the saved map's frame: after a restart they are usable (named,
found, walked to) only once a place was recognized. While the agent's
go_to_room mission runs (or another one is on a leg to a room, agent/mission
"leg"), map/route says once a second how to get there
over known free floor (explore.route): {"status": "target", "bearing_deg",
"distance_cm", "remaining_cm", "room"}, "arrived", "no_path",
"unknown_room", "lost" (not localized yet) or "no_map".
After explore_home the free floor is split at doorways (explore.segment,
door_cm): every part without a known room becomes "Raum N", to be named
where it is.

Back at a place of this session after min_travel walked (places.LoopCloser),
the pose is set to that place: the drift collected on the way is gone
(corrections["loop"], last_loop). A jolt felt by the IMU while walking
forward (bump_ms2) puts an obstacle in front, like a walk that did not move
(map/blocked, source "bump").

Kept across restarts (store.py, on the NVMe): step_cm, the map and the
places the camera saw (places.py). After a restart the pose starts at zero;
once the camera recognizes a saved place, the new session is moved into
the saved map's frame and continues it. Until then the saved map stays as
it is (replaced only after forget_after_s of mapping without recognition:
probably a different place).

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
import statistics

from ..common.depth_check import DepthCheck
from . import explore
from .compass import Compass
from .places import LoopCloser, Places, Recognizer, rigid_transform, valid_descriptor

DRIVE_CM_S = 5.0               # policy gait at vx = 1 (learned_locomotion/goto/contract.py VX_GAIN)
DRIVE_STALE_S = 0.6
WALKS = {"forward": 1.0, "climb": 1.0, "backward": -1.0}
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
# quiet step calibration from standing echoes
CAL_STILL_S = 1.0             # standing at least this long before the walk
CAL_SETTLE_S = 0.5            # after the walk: let the body settle
CAL_WINDOW_S = 1.0            # echoes averaged before and after
CAL_MIN_READINGS = 3
CAL_SPREAD_CM = 2.0           # standing echoes further apart than this: not a flat, steady target
CAL_MIN_STEPS = 3
CAL_RANGE_CM = (20.0, 150.0)
CAL_MAX_TURN_DEG = 5.0
CAL_PLAUSIBLE = (0.5, 2.0)    # measured step / current step_cm
CAL_GAIN = 0.5
MOVING_LABELS = {"person", "cat", "dog", "bird", "horse", "sports ball", "frisbee", "kite"}
OBJECT_MIN_SCORE = 0.5
OBJECT_MERGE_CM = 30.0
OBJECT_BEAM_DEG = 4.0
MAX_OBJECTS = 60
MAX_ROOMS = 20
NAMED_ROOM_RADIUS_CM = 200.0  # a room named where the crawler stands, without exploring it
SPLIT_MIN_RADIUS_CM = 100.0   # a room found by splitting the home (explore.segment)
# Distance to things on the way to a room, share of robot_cm. A door 85 cm wide closes on the map when a
# few cells are drawn wrong by a position 20 cm off; then the way is planned tighter. The sensors
# keep the crawler off what is really there.
ROUTE_MARGINS = (1.0, 0.66, 0.33)      # of 15 cm: three, two and one cell of the grid
ARRIVE_CM = 40.0              # go_to_room: this close to the room's centre is there
STUCK_MIN_CM = 10.0           # walks shorter than this are not judged
STUCK_RATIO = 0.25            # measured below this share of the counted distance: held back
BLOCK_AHEAD_CM = 12.0         # where the unseen obstacle is put (in front of the legs)
BLOCK_HALF_WIDTH_CM = 10
BLOCK_W = 2.0
VOXEL_CM = 5.0                # height of one voxel of the room's 3D model
VOXEL_MIN_HITS = 3            # MiDaS is noisy: a voxel seen once or twice is not kept
VOXEL_MIN_HEIGHT_CM = 3.0     # lower is the floor
MAX_VOXELS = 20000
POINTS_FRESH_S = 3.0          # the depth grid's cells stand in for the cloud when none came this long
WIFI_FRESH_S = 120.0          # older Wi-Fi fingerprints are not stored with a place


def room_name(text):
    """'küche' -> 'Küche'; None for nothing usable. Names are data from speech: kept short."""
    if not isinstance(text, str):
        return None
    words = text.strip().split()[:3]
    if not words:
        return None
    name = " ".join(words)[:32]
    return name[0].upper() + name[1:]


def still_echo(echoes, t0, t1):
    """Median of the echoes in [t0, t1] if there are enough and they agree, else None."""
    values = [cm for t, cm in echoes if t0 <= t <= t1]
    if len(values) < CAL_MIN_READINGS or max(values) - min(values) > CAL_SPREAD_CM:
        return None
    return statistics.median(values)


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
        self.drive = None                     # (cm/s, last update) while a policy drives

    def on_drive(self, vx, now):
        """state/drive: the speed walked since the last update and from now on."""
        self.advance(now)
        self.drive = (vx * DRIVE_CM_S, now)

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
        if status != "running" and self.drive is not None:
            self.advance(now)
            self.drive = None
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
        if self.drive is not None and self.last_t is not None:
            speed, at = self.drive
            d = speed * max(0.0, min(now, at + DRIVE_STALE_S) - self.last_t)
            self._move(abs(d), 1.0 if d > 0 else -1.0)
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
    POINTS_TOPIC = "sensor/vision/points"
    SCAN_TOPIC = "map/local"
    MOTION_TOPIC = "state/motion"
    ACTION_TOPIC = "cmd/action"
    DRIVE_TOPIC = "state/drive"
    STOP_TOPIC = "event/stop"
    PLACE_TOPIC = "sensor/vision/place"
    MISSION_TOPIC = "agent/mission"
    DETECTIONS_TOPIC = "sensor/vision/detections"
    FRONTIER_TOPIC = "map/frontier"
    ROOM_TOPIC = "map/room"
    BLOCKED_TOPIC = "map/blocked"
    EXPLORE_MISSION = "explore_room"
    HOME_MISSION = "explore_home"
    GO_MISSION = "go_to_room"
    ROOM_NAME_TOPIC = "agent/room"
    ROOMS_TOPIC = "map/rooms"
    ROUTE_TOPIC = "map/route"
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

    def __init__(self, publish, cfg=None, mono=None, wall=None, store=None):
        import time
        cfg = cfg or {}
        self.store = store
        self.publish = publish
        self._mono = mono or time.monotonic
        self._wall = wall or time.time
        self.cell_cm = float(cfg.get("cell_cm", 5.0))
        self.radius_cm = float(cfg.get("radius_cm", 150.0))
        self.step_cm = float(cfg.get("step_cm", 4.5))
        self.step_s = float(cfg.get("step_s", 0.5))
        self.bump_ms2 = float(cfg.get("bump_ms2", 5.0))     # IMU jolt that counts as running into something
        self.door_cm = float(cfg.get("door_cm", 90.0))     # narrower passages split rooms (explore_home)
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
        # depth columns collected during a look-around for the scan fit; MiDaS cm get rough beyond ~1.5 m
        self.scan_depth_max_cm = float(cfg.get("scan_depth_max_cm", 120.0))
        self.trail_len = int(cfg.get("trail", 60))
        self.save_s = float(cfg.get("save_s", 60.0))
        self.explore_bound_cm = float(cfg.get("explore_bound_cm", 400.0))
        self.home_bound_cm = float(cfg.get("home_bound_cm", 1000.0))
        self.rooms = {}                       # name -> {"name", "x_cm", "y_cm", "radius_cm", "free_m2", "auto", "ts"}
        self.current_room = None
        self._rooms_sent = False
        self.going = None                     # {"name"} while go_to_room runs
        self._last_route = None
        self.robot_cm = float(cfg.get("robot_cm", 15.0))
        self.exploring = None                 # {"origin": (x, y), "since"} while the mission runs
        self.voxels = {}                      # (i, j, level) -> hits, while exploring
        self.objects_every_s = float(cfg.get("objects_every_s", 0.5))
        self.room = None                      # the last explored room (map/room payload)
        self._room_sent = False
        self._last_frontier = None
        self.forget_after_s = float(cfg.get("forget_after_s", 1800.0))
        self.calibrations = 0
        self._echoes = collections.deque(maxlen=64)   # (t, cm) of recent echoes, for the quiet calibration
        self._cal_before = None                # (walk id, standing echo) taken when a walk started
        self._cal_pending = None               # a finished walk waiting for its standing echo after
        self._saved = None                     # {"cells", "places"}: the map from before, not yet recognized
        self._dirty = False
        self._last_save = None
        self.relocalized = 0
        self.wifi, self.wifi_at = None, None
        self._load()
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
        if getattr(self, "grid", None) is not None:
            self._archive()
        self.grid = Grid(self.cell_cm)
        self.places = Places()
        self.objects = []                      # landmarks: {"label", "x", "y", "score", "n"}
        self._last_objects = None
        self.recognizer = Recognizer(self._saved["places"]) if self._saved else None
        self.mapping_since = None              # monotonic start of this session's mapping
        self.exploring = None
        self.joined = False                    # this session continues the saved map
        self.loops = LoopCloser()              # back at a place of this session: drift corrected
        self.last_loop = None
        self.compass = Compass()
        self.pose = DeadReckoning(self.step_cm, self.step_s)
        self.trail = collections.deque(maxlen=self.trail_len)
        self.since = None
        self._last_distance = self._last_floor = self._last_depth = self._last_points = None
        self.depth_check = DepthCheck()       # depth is drawn only while the echo confirms it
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
        if suffix == self.DISTANCE_TOPIC and not retain:
            cm = payload.get("cm")
            if isinstance(cm, (int, float)) and not isinstance(cm, bool) and cm > 0:
                self._echoes.append((now, float(cm)))
        if suffix == self.DRIVE_TOPIC and not retain:
            vx = payload.get("vx")
            if isinstance(vx, (int, float)) and not isinstance(vx, bool) and abs(vx) <= 1.0:
                self.pose.on_drive(float(vx), now)
            return
        if suffix == self.PLACE_TOPIC and not retain:
            self._on_place(payload.get("desc"), now)
            return
        if suffix == self.DETECTIONS_TOPIC and not retain:
            self._on_detections(payload.get("objects"), now)
            return
        if suffix == self.MISSION_TOPIC and not retain:
            self._on_mission(payload, now)
            return
        if suffix == self.ROOM_NAME_TOPIC and not retain:
            self._name_room(payload.get("name"))
            return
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
                turn = self.compass.feed(now, self.pose.still and self._scan is None,
                                         (self.pose.x, self.pose.y, self.pose.heading), payload.get("mag"))
                if turn is not None:
                    self.pose.heading = wrap360(self.pose.heading + turn)
                    self.corrections["compass"] = self.corrections.get("compass", 0) + 1
                if self.since is None:
                    self.since = self._wall()
            tilt = payload.get("tilt")
            if isinstance(tilt, (int, float)) and not isinstance(tilt, bool):
                self.tilt = float(tilt)
            bump = payload.get("bump_ms2")
            walk = self.pose.walk
            if isinstance(bump, (int, float)) and not isinstance(bump, bool) and bump >= self.bump_ms2 \
                    and walk is not None and walk["sign"] > 0 and not walk.get("bumped") and self.mapping:
                walk["bumped"] = True
                self._bumped(bump)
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
            self.depth_check.heard(cm, now)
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
        elif suffix == self.DEPTH_TOPIC and payload.get("status") == "ok" and isinstance(payload.get("columns"), list):
            confirmed = self.depth_check.saw(payload, now) is not None              # compared also while not mapping
            if not self._usable(now):
                return
            if self._scan is not None and confirmed:        # every grid while turning, not only every depth_every_s
                self.pose.advance(now)
                self._scan_depth(payload)
            if self._last_depth is not None and now - self._last_depth < self.depth_every_s:
                return
            self._last_depth = now
            self.pose.advance(now)
            for col in payload["columns"] if confirmed else ():
                if not isinstance(col, dict):
                    continue
                bearing, cm = col.get("bearing_deg"), col.get("cm")
                if isinstance(bearing, (int, float)) and isinstance(cm, (int, float)) and not isinstance(cm, bool) \
                        and 0 < cm <= self.floor_max_cm:
                    self.grid.cone(self.pose.x, self.pose.y, self.pose.heading + bearing, float(cm),
                                   self.depth_beam_deg, self.floor_max_cm)
            for bearing, cm in self._drop_columns(payload):     # stair edges: the echo cannot confirm them,
                # drawn all the same, a detour is better than a fall
                self.grid.cone(self.pose.x, self.pose.y, self.pose.heading + bearing, cm,
                               self.depth_beam_deg, self.floor_max_cm)
            if confirmed and self.exploring is not None and (self._last_points is None
                                               or now - self._last_points > POINTS_FRESH_S):
                self._add_voxels(payload)
        elif suffix == self.POINTS_TOPIC and isinstance(payload.get("points"), list):
            self._last_points = now
            if self.exploring is not None and self._usable(now) and self.depth_check.trusted(now):
                self.pose.advance(now)
                for p in payload["points"]:
                    if isinstance(p, list) and len(p) == 3:
                        self._voxel(*p)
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
        was_still_s = now - self.idle_since if self.motion_status == "idle" and self.idle_since is not None else 0.0
        if status != self.motion_status:
            self.idle_since = now if status == "idle" else None
        self.motion_status = status
        walking = self.pose.walk is not None
        self.pose.on_motion(payload, now)
        if not walking and self.pose.walk is not None:          # a walk started
            self._cal_pending = None
            before = still_echo(self._echoes, now - CAL_WINDOW_S, now) if was_still_s >= CAL_STILL_S else None
            self._cal_before = (self.pose.walk["id"], before) if before is not None else None
            self._walk_ranges = []
            if self._last_range is not None and now - self._last_range[0] <= 0.5:
                self._walk_ranges.append(self._last_range)
            self._walk_flow = []
        if self.pose.finished is not None:
            walk, self.pose.finished = self.pose.finished, None
            if self._cal_before and self._cal_before[0] == walk["id"] and walk["clean"] \
                    and walk["steps"] >= CAL_MIN_STEPS:
                self._cal_pending = dict(walk, before=self._cal_before[1])
            self._cal_before = None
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
        if counted >= STUCK_MIN_CM and measured < STUCK_RATIO * counted:
            self._blocked(w, counted, measured, source)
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

    def _mark_ahead(self, heading):
        """An obstacle right in front of the crawler, as seen walking toward heading."""
        p = self.pose
        dx, dy = direction(heading)
        sx, sy = -dy, dx
        for ahead in (BLOCK_AHEAD_CM, BLOCK_AHEAD_CM + self.cell_cm):
            for side in range(-BLOCK_HALF_WIDTH_CM, BLOCK_HALF_WIDTH_CM + 1, int(self.cell_cm)):
                key = self.grid.key(p.x + dx * ahead + sx * side, p.y + dy * ahead + sy * side)
                self.grid.cells[key] = min(LIMIT, self.grid.cells.get(key, 0.0) + BLOCK_W)

    def _bumped(self, jolt):
        """The IMU felt a jolt while walking forward: it ran into something."""
        p = self.pose
        p.advance(self._mono())
        self._mark_ahead(p.heading)
        self.corrections["bump"] = self.corrections.get("bump", 0) + 1
        self.publish(self.BLOCKED_TOPIC, {"x_cm": round(p.x, 1), "y_cm": round(p.y, 1),
                                          "heading_deg": round(p.heading % 360.0, 1), "source": "bump",
                                          "jolt_ms2": round(float(jolt), 2), "ts": self._wall()}, 0, False)

    def _blocked(self, w, counted, measured, source):
        """The legs walked, the echo and the floor say it hardly moved: something holds it (a cable,
        a chair leg the ultrasonic misses, a rug). Trust the measurement, put an obstacle right in
        front (behind, walking backward) so the planner goes around, and tell (map/blocked)."""
        p = self.pose
        p.correct(max(0.0, measured) - counted, w["heading1"], w["sign"])
        heading = w["heading1"] + (0.0 if w["sign"] > 0 else 180.0)
        self._mark_ahead(heading)
        self.corrections["stuck"] = self.corrections.get("stuck", 0) + 1
        self.publish(self.BLOCKED_TOPIC, {"x_cm": round(p.x, 1), "y_cm": round(p.y, 1),
                                          "heading_deg": round(heading % 360.0, 1), "counted_cm": round(counted, 1),
                                          "measured_cm": round(max(0.0, measured), 1), "source": source,
                                          "ts": self._wall()}, 0, False)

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
        return -w["sign"] * fit[0] * (t1 - t0)       # forward: the echo shrinks; ~0 when stuck

    def _flow_travel(self, w):
        duration = w["t1"] - w["t0"]
        covered = sum(dt for dt, _ in self._walk_flow)
        if duration <= 0 or covered < self.COVERAGE * duration:
            return None
        return w["sign"] * sum(ahead for _, ahead in self._walk_flow) * min(1.0, duration / covered)

    # --- quiet step calibration ---

    def _calibrate(self, now):
        w = self._cal_pending
        if w is None or now < w["t1"] + CAL_SETTLE_S + CAL_WINDOW_S:
            return
        self._cal_pending = None
        if self.pose.walk is not None or self.motion_status != "idle":
            return                            # moved again before the echo settled
        after = still_echo(self._echoes, w["t1"] + CAL_SETTLE_S, w["t1"] + CAL_SETTLE_S + CAL_WINDOW_S)
        lo, hi = CAL_RANGE_CM
        if after is None or not (lo <= w["before"] <= hi and lo <= after <= hi):
            return
        if self.yaw_at is not None and abs(wrap180(w["heading1"] - w["heading0"])) > CAL_MAX_TURN_DEG:
            return
        step = w["sign"] * (w["before"] - after) / w["steps"]
        if not CAL_PLAUSIBLE[0] * self.pose.step_cm <= step <= CAL_PLAUSIBLE[1] * self.pose.step_cm:
            self.corrections["rejected"] += 1
            return
        lo, hi = STEP_RANGE_CM
        self.pose.step_cm = max(lo, min(hi, self.pose.step_cm + CAL_GAIN * (step - self.pose.step_cm)))
        self.step_cm = self.pose.step_cm          # a new session starts from it, too
        self.calibrations += 1
        self.corrections["calibration"] = self.corrections.get("calibration", 0) + 1
        self._dirty = True

    # --- places: recognize the saved map, remember new views ---

    def on_wifi(self, fingerprint):
        """The current Wi-Fi fingerprint (wifi.read), from the service's reader thread."""
        if isinstance(fingerprint, dict):
            self.wifi, self.wifi_at = fingerprint, self._mono()

    def _on_place(self, desc, now):
        if not valid_descriptor(desc) or not self.mapping or not self._still(now) or not self._usable(now):
            return
        fingerprint = self.wifi if self.wifi_at is not None and now - self.wifi_at <= WIFI_FRESH_S else None
        p = self.pose
        if self.recognizer is not None:
            place = self.recognizer.feed(desc, fingerprint)
            if place is not None:
                self._join(place)
                return
        else:
            place = self.loops.feed(self.places, desc, p.distance, (p.x, p.y, p.heading), fingerprint)
            if place is not None:
                self._close_loop(place)
                return
        if self.places.add(p.x, p.y, p.heading, desc, fingerprint, odometer=p.distance):
            self._dirty = True

    def _close_loop(self, place):
        """Back at a place kept earlier on the way: what the pose is off from it is drift."""
        p = self.pose
        self.last_loop = {"dx_cm": round(place["x"] - p.x, 1), "dy_cm": round(place["y"] - p.y, 1),
                          "turn_deg": round(wrap180(place["h"] - p.heading), 1), "ts": self._wall()}
        p.x, p.y, p.heading = place["x"], place["y"], place["h"]
        self.corrections["loop"] = self.corrections.get("loop", 0) + 1
        self._dirty = True

    def _join(self, place):
        """Move this session into the saved map's frame: the crawler stands where the place was seen."""
        p = self.pose
        f = rigid_transform((p.x, p.y, p.heading), (place["x"], place["y"], place["h"]))
        cells = dict(self._saved["cells"])
        cell = self.cell_cm
        for (i, j), v in self.grid.cells.items():
            x, y, _ = f((i + 0.5) * cell, (j + 0.5) * cell)
            key = self.grid.key(x, y)
            cells[key] = max(-LIMIT, min(LIMIT, cells.get(key, 0.0) + v))
        self.grid.cells = cells
        merged = Places(self._saved["places"].items)
        for q in self.places.transformed(f).items:
            merged.add(q["x"], q["y"], q["h"], q["d"], q.get("w"))
        self.places = merged
        self.trail = collections.deque(((round(f(x, y)[0], 1), round(f(x, y)[1], 1)) for x, y in self.trail),
                                       maxlen=self.trail_len)
        moved = []
        for obj in self.objects:
            x, y, _ = f(obj["x"], obj["y"])
            moved.append(dict(obj, x=round(x, 1), y=round(y, 1)))
        self.compass.transform(f)
        self.objects = list(self._saved.get("objects", []))
        for obj in moved:
            self._remember(obj["label"], obj["x"], obj["y"], obj["score"])
        p.x, p.y, p.heading = place["x"], place["y"], place["h"]
        if self._scan is not None:
            self._scan = None                 # its old-map snapshot is in the other frame
        self._saved, self.recognizer = None, None
        self.joined = True
        self.relocalized += 1
        self._dirty = True

    # --- recognized objects ---

    def _on_detections(self, objects, now):
        if not isinstance(objects, list) or not self._usable(now):
            return
        if self.motion_status == "running" and self.pose.walk is None:
            return                            # turning: bearings smear
        if self._last_objects is not None and now - self._last_objects < self.objects_every_s:
            return
        self._last_objects = now
        self.pose.advance(now)
        p = self.pose
        for o in objects:
            if not isinstance(o, dict) or o.get("label") in MOVING_LABELS or o.get("learned") or not isinstance(o.get("label"), str):
                continue
            score, bearing, cm = o.get("score"), o.get("bearing_deg"), o.get("floor_cm")
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (score, bearing, cm)):
                continue
            if score < OBJECT_MIN_SCORE or not 5.0 < cm <= self.floor_max_cm:
                continue
            self.grid.cone(p.x, p.y, p.heading + bearing, float(cm), OBJECT_BEAM_DEG, self.floor_max_cm)
            dx, dy = direction(p.heading + bearing)
            self._remember(o["label"], p.x + dx * cm, p.y + dy * cm, float(score))

    def _remember(self, label, x, y, score):
        for obj in self.objects:
            if obj["label"] == label and math.hypot(obj["x"] - x, obj["y"] - y) <= OBJECT_MERGE_CM:
                n = min(obj["n"], 20)             # keeps following a slowly drifting pose
                obj["x"] = round((obj["x"] * n + x) / (n + 1), 1)
                obj["y"] = round((obj["y"] * n + y) / (n + 1), 1)
                obj["score"] = round(max(obj["score"], score), 2)
                obj["n"] += 1
                return
        self.objects.append({"label": label, "x": round(x, 1), "y": round(y, 1), "score": round(score, 2), "n": 1})
        if len(self.objects) > MAX_OBJECTS:
            self.objects.remove(min(self.objects, key=lambda obj: obj["n"]))
        self._dirty = True

    def _objects_around(self, x, y, radius_cm, min_n=2):
        """Landmarks seen at least min_n times, as heading/cm from (x, y) (map up = heading 0)."""
        out = []
        for obj in self.objects:
            dx, dy = obj["x"] - x, obj["y"] - y
            cm = math.hypot(dx, dy)
            if obj["n"] >= min_n and cm <= radius_cm:
                out.append({"label": obj["label"], "heading_deg": round(math.degrees(math.atan2(-dx, dy)), 1),
                            "cm": round(cm, 1), "score": obj["score"]})
        return out

    # --- exploring a room ---

    def _on_mission(self, payload, now):
        mission, event = payload.get("mission"), payload.get("event")
        if event == "leg":                                 # another mission wants to get to a room, search_object
            self.going = {"name": room_name(payload["room"])} if payload.get("room") else None
            self._last_route = None
            return
        if mission == self.GO_MISSION:
            self.going = {"name": room_name(payload.get("label"))} if event == "started" else None
            self._last_route = None
            return
        if event == "ended":
            self.going = None
        if mission not in (self.EXPLORE_MISSION, self.HOME_MISSION):
            return
        if event == "started":
            home = mission == self.HOME_MISSION
            self.exploring = {"origin": (self.pose.x, self.pose.y), "since": now, "home": home,
                              "bound": self.home_bound_cm if home else self.explore_bound_cm,
                              "name": None if home else room_name(payload.get("label"))}
            self._last_frontier = None
            self.voxels = {}
        elif event == "ended" and self.exploring is not None:
            self._finish_room()

    def _frontier(self, now):
        if self._last_frontier is not None and now - self._last_frontier < 1.0:
            return
        self._last_frontier = now
        if not self.mapping:
            self.publish(self.FRONTIER_TOPIC, {"status": "no_map", "ts": self._wall()}, 0, False)
            return
        p = self.pose
        result = explore.plan(self.grid.cells, self.cell_cm, (p.x, p.y, p.heading), self.exploring["origin"],
                              bound_cm=self.exploring["bound"], robot_cm=self.robot_cm)
        self.publish(self.FRONTIER_TOPIC, dict(result, step_cm=round(p.step_cm, 2), ts=self._wall()), 0, False)

    @staticmethod
    def _drop_columns(payload):
        """[(bearing, cm)]: per depth grid column the nearest cell where the floor ends."""
        drop, cols = payload.get("drop"), payload.get("columns")
        if not isinstance(drop, list) or not isinstance(cols, list):
            return []
        out = []
        for c, col in enumerate(cols):
            bearing = col.get("bearing_deg") if isinstance(col, dict) else None
            cms = [row[c] for row in drop if isinstance(row, list) and c < len(row)
                   and isinstance(row[c], (int, float)) and not isinstance(row[c], bool) and row[c] > 0]
            if isinstance(bearing, (int, float)) and cms:
                out.append((float(bearing), float(min(cms))))
        return out

    def _add_voxels(self, payload):
        """Obstacle cells of a depth grid -> 3D points -> voxel hits (pose already advanced)."""
        cm, height, obstacle, cols = (payload.get(k) for k in ("cm", "height_cm", "obstacle", "columns"))
        if not all(isinstance(v, list) for v in (cm, height, obstacle)):
            return
        for r, row in enumerate(cm):
            if not (isinstance(row, list) and r < len(height) and r < len(obstacle)
                    and isinstance(height[r], list) and isinstance(obstacle[r], list)):
                continue
            for c, forward in enumerate(row):
                if c >= len(cols) or c >= len(height[r]) or c >= len(obstacle[r]) or obstacle[r][c] is not True:
                    continue
                self._voxel(cols[c].get("bearing_deg") if isinstance(cols[c], dict) else None, forward, height[r][c])

    def _voxel(self, bearing, forward, h):
        """One depth point (bearing, forward distance, height above the floor) -> a voxel hit."""
        num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
        if not (num(forward) and num(h) and num(bearing)) or not 0 < forward <= self.floor_max_cm \
                or h < VOXEL_MIN_HEIGHT_CM or abs(bearing) >= 80:
            return
        dx, dy = direction(self.pose.heading + bearing)
        reach = forward / math.cos(math.radians(bearing))
        key = self.grid.key(self.pose.x + dx * reach, self.pose.y + dy * reach) + (int(h // VOXEL_CM),)
        if key in self.voxels or len(self.voxels) < MAX_VOXELS:
            self.voxels[key] = self.voxels.get(key, 0) + 1

    def _room_voxels(self, ox, oy, bound_cm):
        """Voxels seen often enough, in the room window's columns/rows (as Grid.window)."""
        n = int(round(2 * bound_cm / self.cell_cm))
        half = n / 2.0
        out = []
        for (i, j, level), hits in sorted(self.voxels.items()):
            col = int(math.floor(((i + 0.5) * self.cell_cm - ox) / self.cell_cm + half))
            row = int(math.floor(half - ((j + 0.5) * self.cell_cm - oy) / self.cell_cm))
            if hits >= VOXEL_MIN_HITS and 0 <= col < n and 0 <= row < n:
                out.append([col, row, level, hits])
        return out

    def _finish_room(self):
        ox, oy = self.exploring["origin"]
        bound, home, name = self.exploring["bound"], self.exploring["home"], self.exploring["name"]
        self.exploring = None
        free = sum(1 for (i, j), v in self.grid.cells.items() if v < -SHOW
                   and abs((i + 0.5) * self.cell_cm - ox) <= bound and abs((j + 0.5) * self.cell_cm - oy) <= bound)
        free_m2 = round(free * self.cell_cm ** 2 / 10000.0, 2)
        if not home and self._rooms_usable():
            auto = name is None
            name = name or self._auto_name()
            radius = min(bound, max(NAMED_ROOM_RADIUS_CM, math.sqrt(free_m2) * 100.0 / 2))
            self._put_room(name, ox, oy, radius, free_m2, auto)
        elif home and self._rooms_usable():
            self._split_home(ox, oy, bound)
        self.room = {"status": "room", "name": "home" if home else name, "x_cm": round(ox, 1), "y_cm": round(oy, 1),
                     "cell_cm": self.cell_cm, "radius_cm": bound, "heading_deg": 0.0,
                     "grid": self.grid.window(ox, oy, bound), "free_m2": free_m2,
                     "objects": self._objects_around(ox, oy, bound),
                     "voxels": self._room_voxels(ox, oy, bound), "voxel_cm": VOXEL_CM, "ts": self._wall()}
        self.voxels = {}
        self.publish(self.ROOM_TOPIC, self.room, 0, True)
        self._room_sent = True
        self._dirty = True

    # --- rooms: named areas of the map, and the way there ---

    def _rooms_usable(self):
        """The pose is in the saved map's frame (recognized, or nothing saved to be in)."""
        return self.mapping and (self.joined or self._saved is None)

    def _split_home(self, ox, oy, bound):
        """After explore_home: the free floor split at doorways (explore.segment); every part that
        holds no known room yet becomes "Raum N", to be named where it is ("das ist die Küche")."""
        c = self.cell_cm
        inside = lambda k: abs((k[0] + 0.5) * c - ox) <= bound and abs((k[1] + 0.5) * c - oy) <= bound
        for part in explore.segment(self.grid.cells, c, self.door_cm, inside=inside):
            if any(self.grid.key(r["x_cm"], r["y_cm"]) in part["cells"] for r in self.rooms.values()):
                continue
            radius = max(SPLIT_MIN_RADIUS_CM, math.sqrt(part["m2"] / math.pi) * 100.0)
            if not self._put_room(self._auto_name(), part["x_cm"], part["y_cm"], radius, part["m2"], auto=True):
                break

    def _auto_name(self):
        k = 1
        while "Raum %d" % k in self.rooms:
            k += 1
        return "Raum %d" % k

    def _put_room(self, name, x, y, radius, free_m2, auto=False):
        if name not in self.rooms and len(self.rooms) >= MAX_ROOMS:
            return False
        self.rooms[name] = {"name": name, "x_cm": round(x, 1), "y_cm": round(y, 1), "radius_cm": round(radius, 1),
                            "free_m2": free_m2, "auto": auto, "ts": self._wall()}
        self._rooms_sent = False
        self._dirty = True
        return True

    def _room_at(self, x, y):
        inside = [r for r in self.rooms.values() if math.hypot(r["x_cm"] - x, r["y_cm"] - y) <= r["radius_cm"]]
        return min(inside, key=lambda r: math.hypot(r["x_cm"] - x, r["y_cm"] - y)) if inside else None

    def _name_room(self, name):
        """agent/room: the room the crawler stands in is called `name` (renames an unnamed one)."""
        name = room_name(name)
        if name is None or not self._rooms_usable():
            self.publish(self.ROOMS_TOPIC, dict(self._rooms_payload(), named=None), 0, True)
            return
        p = self.pose
        here = self._room_at(p.x, p.y)
        if here is not None and (here["auto"] or here["name"] == name):
            del self.rooms[here["name"]]
            self._put_room(name, here["x_cm"], here["y_cm"], here["radius_cm"], here["free_m2"])
        else:
            self.rooms.pop(name, None)                     # a name moves to where it is said
            r = NAMED_ROOM_RADIUS_CM
            free = sum(1 for (i, j), v in self.grid.cells.items() if v < -SHOW
                       and math.hypot((i + 0.5) * self.cell_cm - p.x, (j + 0.5) * self.cell_cm - p.y) <= r)
            self._put_room(name, p.x, p.y, r, round(free * self.cell_cm ** 2 / 10000.0, 2))
        self.current_room = name
        self.publish(self.ROOMS_TOPIC, dict(self._rooms_payload(), named=name), 0, True)
        self._rooms_sent = True

    def _rooms_payload(self):
        return {"rooms": [{k: r[k] for k in ("name", "x_cm", "y_cm", "radius_cm", "free_m2")}
                          for r in sorted(self.rooms.values(), key=lambda r: r["name"])],
                "current": self.current_room, "usable": self._rooms_usable(), "ts": self._wall()}

    def _update_current_room(self):
        here = self._room_at(self.pose.x, self.pose.y) if self._rooms_usable() else None
        name = here["name"] if here else None
        if name != self.current_room:
            self.current_room = name
            self._rooms_sent = False

    def _route(self, now):
        if self._last_route is not None and now - self._last_route < 1.0:
            return
        self._last_route = now
        name = self.going["name"]
        out = {"room": name, "ts": self._wall()}
        room = self.rooms.get(name)
        if not self.mapping:
            out["status"] = "no_map"
        elif room is None:
            out["status"] = "unknown_room"
        elif not self._rooms_usable():
            out["status"] = "lost"
        else:
            p = self.pose
            for share in ROUTE_MARGINS:
                way = explore.route(self.grid.cells, self.cell_cm, (p.x, p.y, p.heading),
                                    (room["x_cm"], room["y_cm"]), robot_cm=self.robot_cm * share,
                                    arrive_cm=min(ARRIVE_CM, room["radius_cm"]), reach_cm=room["radius_cm"])
                if way["status"] != "no_path":
                    break
            out.update(way, step_cm=round(p.step_cm, 2))
        self.publish(self.ROUTE_TOPIC, out, 0, False)

    # --- persistence ---

    def _load(self):
        data = self.store.load() if self.store else {}
        step = data.get("step_cm")
        if isinstance(step, (int, float)) and STEP_RANGE_CM[0] <= step <= STEP_RANGE_CM[1]:
            self.step_cm = float(step)
        if isinstance(data.get("room"), dict) and isinstance(data["room"].get("grid"), list):
            self.room = data["room"]
        if isinstance(data.get("calibrations"), int):
            self.calibrations = data["calibrations"]
        for r in data.get("rooms") or []:
            if isinstance(r, dict) and room_name(r.get("name")) and all(
                    isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)
                    for k in ("x_cm", "y_cm", "radius_cm")) and len(self.rooms) < MAX_ROOMS:
                self.rooms[room_name(r["name"])] = dict(r, name=room_name(r["name"]), auto=bool(r.get("auto")),
                                                        free_m2=r.get("free_m2"))
        if data.get("cell_cm") == self.cell_cm and isinstance(data.get("cells"), list):
            cells = {}
            for c in data["cells"]:
                if isinstance(c, list) and len(c) == 3 and all(isinstance(v, (int, float)) for v in c):
                    cells[(int(c[0]), int(c[1]))] = max(-LIMIT, min(LIMIT, float(c[2])))
            places = Places(data.get("places"))
            objects = [o for o in data.get("objects") or [] if isinstance(o, dict) and isinstance(o.get("label"), str)
                       and all(isinstance(o.get(k), (int, float)) for k in ("x", "y", "score", "n"))]
            if cells or places.items:
                self._saved = {"cells": cells, "places": places, "objects": objects[:MAX_OBJECTS]}

    def _archive(self):
        """The session ends (IMU restart): what it mapped becomes the map to recognize next."""
        if self._session_is_the_map() and (self.grid.cells or self.places.items):
            self._saved = {"cells": dict(self.grid.cells), "places": Places(self.places.items),
                           "objects": [dict(o) for o in self.objects]}

    def _session_is_the_map(self):
        """Saved from this session (else the saved map is kept untouched)."""
        if self._saved is None or self.joined:
            return True
        if self.mapping_since is not None and self._mono() - self.mapping_since >= self.forget_after_s:
            self._saved, self.recognizer = None, None     # never recognized: a different place
            if self.rooms:
                self.rooms, self.current_room, self._rooms_sent = {}, None, False   # they were there
            return True
        return False

    def save(self):
        if not self.store:
            return False
        data = {"step_cm": round(self.step_cm, 3), "calibrations": self.calibrations, "cell_cm": self.cell_cm,
                "saved_at": self._wall()}
        if self._session_is_the_map():
            cells, places, objects = self.grid.cells, self.places, self.objects
        else:
            cells, places, objects = self._saved["cells"], self._saved["places"], self._saved.get("objects", [])
        data["cells"] = [[i, j, round(v, 2)] for (i, j), v in cells.items() if abs(v) >= 0.3]
        data["places"] = places.items
        data["objects"] = objects
        if self.room:
            data["room"] = self.room
        data["rooms"] = list(self.rooms.values())
        ok = self.store.save(data)
        if ok:
            self._dirty = False
        return ok

    # --- scans: fit the look-around against the map from before ---

    def _on_scan(self, payload):
        status = payload.get("status")
        if status == "scanning" and self._scan is None and self.mapping:
            p = self.pose
            self._scan = {"x": p.x, "y": p.y, "heading": p.heading, "old": dict(self.grid.cells), "depth": []}
        elif status == "done" and self._scan is not None:
            scan, self._scan = self._scan, None
            self._match_scan(scan, payload)
        elif status in ("aborted", "refused"):
            self._scan = None

    def _scan_depth(self, payload):
        """Obstacle columns of a depth grid, as (heading from the scan's start, cm), for _match_scan.
        The turn so far comes from the IMU, which is good over the few seconds of a scan."""
        turned = self.pose.heading - self._scan["heading"]
        for col in payload["columns"]:
            if not isinstance(col, dict):
                continue
            bearing, cm = col.get("bearing_deg"), col.get("cm")
            if isinstance(bearing, (int, float)) and isinstance(cm, (int, float)) and not isinstance(cm, bool) \
                    and 0 < cm <= self.scan_depth_max_cm:
                self._scan["depth"].append((turned + float(bearing), float(cm)))

    def _match_scan(self, scan, payload):
        polar = list(scan.get("depth", ()))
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
        self._calibrate(now)
        if self.room and not self._room_sent:
            self._room_sent = True
            self.publish(self.ROOM_TOPIC, self.room, 0, True)
        if self.exploring is not None:
            self._frontier(now)
        if self.going is not None:
            self._route(now)
        self._update_current_room()
        if not self._rooms_sent:
            self._rooms_sent = True
            self.publish(self.ROOMS_TOPIC, self._rooms_payload(), 0, True)
        if self._dirty and (self._last_save is None or now - self._last_save >= self.save_s):
            self._last_save = now
            self.save()
        if not self.mapping:
            if not self._waiting_sent:
                self._waiting_sent = True
                self.publish(self.MAP_TOPIC, {"status": "waiting_imu", "ts": self._wall()}, 0, True)
            return
        self._waiting_sent = False
        if self.mapping_since is None:
            self.mapping_since = now
        self.pose.advance(now)
        if self._last_decay is None:
            self._last_decay = now
        elif now - self._last_decay >= 1.0:
            if self.exploring is None:        # a room being explored does not fade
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
            "objects": self._objects_around(p.x, p.y, self.radius_cm),
            "distance_cm": round(p.distance, 1),
            "step_cm": round(p.step_cm, 2),
            "yaw_bias_deg_s": round(p.bias, 3),
            "corrections": dict(self.corrections),
            "calibrations": self.calibrations,
            "places": len(self.places.items),
            "wifi_aps": len(self.wifi) if self.wifi else 0,
            "wifi_vetoes": self.recognizer.vetoed if self.recognizer else 0,
            "saved_map": "joined" if self.joined else "looking" if self._saved else "none",
            "store_error": self.store.error if self.store else None,
            "exploring": self.exploring is not None,
            "room": self.current_room,
            "last_loop": self.last_loop,
            "since": self.since,
            "ts": self._wall(),
        }
