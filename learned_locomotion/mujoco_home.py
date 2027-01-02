"""The crawler maps a simulated home with four rooms (MuJoCo).

    VENV/bin/python -m learned_locomotion.mujoco_home --out home.npz     (VENV: see mujoco_sim.py)

With --tour the way through the rooms is given (TOUR, steered by the true position);
map, stops and gait stay the robot's. Only the body, the home and what the sensors measure are simulated. The robot's
own code decides and draws, on the simulation's clock: the explore_home mission
with its runner and World (services/agent), Arbiter, BodyAdapter with the
policy gait, and WorldMapper (services/mapper). Settings are those of the
Ansible role, so there is no floor edge from the camera (picrawler_vision_floor).

Sensor errors: ultrasonic +-1 cm, 5 % without echo, 1 % false echoes; depth grid
6 % per picture and 5 % per column; floor flow 8 % per walk; IMU yaw drift 0.2
deg/min; detections with the errors of goto/world.py. Not simulated: slanted walls that
swallow the echo, lighting, carpets, people, the battery and place recognition.

The recording has the true and the believed pose, the map over time and the
mission's steps; errors are printed at the end.
"""
import argparse
import json
import math

import mujoco
import numpy as np

from learned_locomotion import common, mujoco_sim
from learned_locomotion.goto.world import ColumnErrors
from picrawler.executor import MotionExecutor
from services.agent.missions import ExploreHomeMission, MissionResult, MissionRunner, MissionStatus, running
from services.agent.world import World
from services.arbiter.arbiter import Arbiter
from services.body.adapter import BodyAdapter
from services.body.walker import PolicyWalker, Sensors
from services.mapper.logic import WorldMapper

WIDTH, DEPTH, WALL_H, WALL = 6.0, 5.0, 0.45, 0.04          # m; walls are cut low, to look in from above
START = (2.3, 0.75)
SOLID_GROUP = 2                                             # what rays can hit; the robot is in 1 and 3
HFOV_DEG, RANGE_CM, DEPTH_COLUMNS = 102.0, 150.0, 8
SONAR_RANGE_CM = 300.0
CAMERA_M, CAMERA_H, SONAR_H = 0.066, 0.09, 0.055
TILT, VFOV = math.radians(8.0), math.radians(67.0)          # as in goto/world.py
SETTLE_TICKS = 10                                           # into and out of the stance
GRID_CM, GRID_HALF = 5.0, 90
ROOMS = {"Wohnzimmer": (0, 0, 3.2, 2.7), "Küche": (3.2, 0, 6, 2.4),
         "Schlafzimmer": (0, 2.7, 3.2, 5), "Arbeitszimmer": (3.2, 2.4, 6, 5)}
# x0, y0, x1, y1; the gaps are doors, 85 cm wide
WALLS = ((0, 0, WIDTH, 0), (0, DEPTH, WIDTH, DEPTH), (0, 0, 0, DEPTH), (WIDTH, 0, WIDTH, DEPTH),
         (3.2, 0, 3.2, 0.9), (3.2, 1.75, 3.2, DEPTH), (0, 2.7, 1.9, 2.7), (2.75, 2.7, 3.2, 2.7),
         (3.2, 2.4, 4.9, 2.4), (5.75, 2.4, WIDTH, 2.4))
# way points in m; True: look around there
TOUR = ((2.3, 0.75, True), (1.35, 0.6, True), (2.4, 0.9, False), (2.35, 2.0, True), (1.4, 2.1, True), (2.3, 2.2, False),
        (2.33, 3.3, True), (1.9, 3.9, True), (2.33, 3.3, False), (2.33, 2.2, False), (2.5, 1.33, False), (3.6, 1.3, True),
        (3.75, 0.95, False), (4.8, 0.92, True), (5.68, 1.0, False), (5.65, 1.95, True), (5.32, 2.1, False),
        (5.2, 2.75, True), (5.0, 3.7, True), (4.5, 3.2, False), (3.7, 3.2, True))
WOOD, WHITE, CLOTH, GREEN = (0.60, 0.43, 0.28, 1), (0.92, 0.92, 0.90, 1), (0.35, 0.45, 0.60, 1), (0.25, 0.50, 0.28, 1)
# COCO label (None: the detector does not know it), kind, x0, y0, x1, y1, height, colour
FURNITURE = (("couch", "box", 0.05, 0.6, 0.75, 2.2, 0.42, CLOTH),
             ("dining table", "legs", 1.15, 1.15, 1.85, 1.6, 0.40, WOOD),
             ("potted plant", "round", 2.75, 2.25, 3.05, 2.55, 0.6, GREEN),
             (None, "box", 3.8, 0.03, 5.35, 0.6, 0.85, WHITE),
             ("refrigerator", "box", 5.38, 0.03, 5.97, 0.6, 1.2, (0.75, 0.78, 0.82, 1)),
             ("dining table", "legs", 4.1, 1.25, 4.9, 1.85, 0.72, WOOD),
             ("chair", "legs", 5.05, 1.35, 5.4, 1.7, 0.45, CLOTH),
             ("bed", "box", 0.05, 3.1, 1.4, 4.95, 0.42, (0.70, 0.52, 0.50, 1)),
             (None, "box", 1.65, 4.45, 3.05, 4.95, 1.2, WOOD),
             (None, "legs", 3.4, 4.35, 4.6, 4.95, 0.72, WOOD),
             ("chair", "legs", 3.85, 3.85, 4.2, 4.2, 0.45, CLOTH),
             (None, "box", 5.65, 3.2, 5.95, 4.6, 1.2, WOOD),
             ("suitcase", "box", 5.45, 2.95, 5.75, 3.15, 0.45, (0.75, 0.30, 0.25, 1)))


def furnish(spec, solid):
    box, tube = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    spec.geom("floor").size = (12, 12, 0.1)              # drawn that far; for contacts it has no end

    def put(x0, y0, x1, y1, z0, z1, rgba, kind=box):
        half = ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)
        spec.worldbody.add_geom(type=kind, pos=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), rgba=rgba,
                                size=half if kind == box else (half[0], half[2], 0), group=SOLID_GROUP, **solid)

    for x0, y0, x1, y1 in WALLS:
        put(x0 - WALL, y0 - WALL, x1 + WALL, y1 + WALL, 0, WALL_H, (0.90, 0.88, 0.84, 1))
    for _, kind, x0, y0, x1, y1, height, rgba in FURNITURE:
        if kind != "legs":
            put(x0, y0, x1, y1, 0, height, rgba, box if kind == "box" else tube)
            continue
        put(x0, y0, x1, y1, height - 0.03, height, rgba)
        for x in (x0, x1 - 0.04):
            for y in (y0, y1 - 0.04):
                put(x, y, x + 0.04, y + 0.04, 0, height - 0.03, rgba)


class Bus:
    """The broker: every message at once to everybody who takes it."""

    def __init__(self):
        self.listeners, self.last = [], {}

    def publish(self, suffix, payload, qos=0, retain=False):
        self.last[suffix] = payload
        for listener in self.listeners:
            listener(suffix, payload, False)


class Executor(MotionExecutor):
    """The robot's executor with the simulation's step in place of its thread."""

    def __init__(self, walker, on_state, clock, lockout_s=1.0):
        super().__init__(None, on_state=on_state, lockout_s=lockout_s, clock=clock, walker=walker)
        self.frames, self.epoch, self.hold = None, 0, 0

    def tick(self):
        """The next foot targets, or None to keep the legs where they are."""
        if self.hold:
            self.hold -= 1
            return None
        if self.frames is None:
            with self._lock:
                if not self._queue:
                    return None
                self._current, self.epoch = self._queue.popleft(), self._epoch
            self._emit()
            self.frames = iter(self._walker.frames(self._current)) if self._walker.handles(self._current.name) else iter(())
        frame = next(self.frames, None) if self._epoch == self.epoch else None
        if frame is None:
            cmd, self.frames = self._current, None
            with self._lock:
                self._current = None
                self._last_active[cmd.priority] = self._clock()
            self._emit(cmd=cmd)
            return None
        targets, speed = frame
        self.hold = SETTLE_TICKS if speed < 100 else 0
        return targets

    def _legs(self):
        return None


class Tour:
    """explore_home for the mapper and the runner, but along TOUR instead of the mapper's plan."""

    name, label, extended, max_duration_s, max_steps = "explore_home", None, True, 3600.0, 1500

    def __init__(self, pose):
        self.pose, self.left, self.turns, self.failed, self.last, self.ready = pose, list(TOUR), 0, 0, None, None

    def act(self, name, steps):
        self.last, self.ready = name, None
        return running({"name": name, "steps": steps})

    def tick(self, world, now):
        if world.last_outcome is not None and world.last_outcome[0] != "done" and self.last == "forward":
            self.failed += 1
            if self.failed > 5:                              # held up here: on to the next one
                self.left.pop(0)
                self.failed = 0
            return self.act("turn left" if self.failed % 2 else "turn right", 2)
        self.ready = self.ready if self.ready is not None else now
        if now - self.ready < 0.8:                           # as the mission: let sonar and camera draw this view
            return running()
        if self.turns:
            self.turns -= 1
            return self.act("turn left", 3)
        if not self.left:
            return MissionResult(MissionStatus.DONE, reason="Die Runde ist zu Ende.")
        x, y, yaw = self.pose()
        dx, dy = self.left[0][0] - x, self.left[0][1] - y
        far = math.hypot(dx, dy) * 100
        if far < 12:
            self.turns, self.failed = 5 if self.left.pop(0)[2] else 0, 0
            return running()
        bearing = math.degrees(common.wrap_pi(math.atan2(-dx, dy) - yaw))
        if abs(bearing) > 12:
            return self.act("turn left" if bearing > 0 else "turn right", max(1, min(4, round(abs(bearing) / 11))))
        return self.act("forward", max(1, min(6, int(far // 4))))


class Home:
    def __init__(self, seed=0, noise=1.0):
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.column_errors = ColumnErrors(1, np.random.default_rng([seed, 1]))
        self.column_errors.reset(0)
        self.t = 0.0
        self.crawler = mujoco_sim.Crawler(furnish)
        self.crawler.data.qpos[:2] = START
        mujoco.mj_forward(self.crawler.model, self.crawler.data)
        mono, wall = (lambda: self.t), (lambda: 1.8e9 + self.t)
        self.bus = Bus()
        publish = self.bus.publish
        self.sensors = Sensors(lambda: self.body.interlock.distance(), mono)
        walker = PolicyWalker(self.sensors, sleep=lambda s: None, clock=mono, log=lambda text: None)
        self.executor = Executor(walker, lambda state: self.body.on_state(state), mono)
        self.body = BodyAdapter(self.executor, publish, {
            "gait": {"default": "policy"}, "interlock": {"min_cm": 15, "clear_cm": 60},
            "limits": {"steps_max": 10, "actions": ["forward", "backward", "turn left", "turn right", "stand", "sit"]}},
            wall=wall, mono=mono, walker=walker)
        self.arbiter = Arbiter(publish, {"wander": {"enabled": False}, "gestures": {"enabled": False}, "rule": [
            {"name": "obstacle_stop", "when": "sensor/ultrasonic/distance", "condition": "cm < 15",
             "then": {"kind": "stop", "reason": "obstacle"}, "priority": "safety", "cooldown_s": 1.0,
             "when_motion": ["forward"]}]}, wall=wall, mono=mono)
        self.mapper = WorldMapper(publish, {"step_cm": 4.5, "step_s": 0.5, "decay_per_s": 0.99}, mono=mono, wall=wall)
        self.world = World(publish, wall=wall, mono=mono)
        self.runner = MissionRunner(self.world.send_goal, self.world.take_outcome, self.world.stop, forget=self.world.forget,
                                    on_event=lambda e: publish("agent/mission", e), announce=self.say, speed=90,
                                    max_duration_s=600)
        for part in (self.body, self.arbiter, self.world, self.mapper):
            self.bus.listeners.append(part.on_message)
        self.said, self.drift, self.flow_scale, self.flow_from = [], 0.0, 1.0, None
        self.targets = self.crawler.aim.copy()
        self.body.on_connect()
        publish("arbiter/status", {"status": "online"})
        publish("sensor/imu/status", {"status": "online"})

    def say(self, text):
        self.said.append((self.t, text))
        print("%6.0f s  %s" % (self.t, text), flush=True)

    # --- sensors ---

    def pose(self):
        """(x, y, heading), m and rad, the map's axes."""
        x, y = self.crawler.data.xpos[self.crawler.torso][:2]
        return x, y, self.crawler.yaw()

    def cast(self, bearings_deg, height):
        """Distance in cm from the camera to the nearest thing at this height, per bearing (left positive)."""
        x, y, yaw = self.pose()
        eye = np.array([x - math.sin(yaw) * CAMERA_M, y + math.cos(yaw) * CAMERA_M, height])
        out = []
        for bearing in bearings_deg:
            a = yaw + math.radians(bearing)
            hit = mujoco.mj_ray(self.crawler.model, self.crawler.data, eye, np.array([-math.sin(a), math.cos(a), 0.0]),
                                np.array([0, 0, 1, 0, 0, 0], np.uint8), 1, -1, np.zeros(1, np.int32))
            out.append(hit * 100 if hit >= 0 else math.inf)
        return np.array(out)

    def imu(self):
        roll, pitch, gx, gy, gz = (math.degrees(v) for v in self.crawler.imu())
        self.drift += self.noise * 0.2 / 60 / 25
        self.bus.publish("sensor/imu/attitude", {
            "roll": roll, "pitch": -pitch, "yaw": (math.degrees(self.crawler.yaw()) + self.drift) % 360,
            "tilt": math.degrees(math.acos(min(1.0, self.crawler.data.xmat[self.crawler.torso][8]))),
            "gyro": [gy, -gx, gz]})

    def sonar(self):
        cm = self.cast(np.linspace(-7.5, 7.5, 5), SONAR_H).min() + self.noise * self.rng.normal(0, 1.0)
        chance = self.rng.random()
        if chance < 0.01 * self.noise:
            cm = self.rng.uniform(5, 100)
        elif chance < 0.06 * self.noise or cm > SONAR_RANGE_CM:
            cm = None
        self.bus.publish("sensor/ultrasonic/distance", {"cm": None if cm is None else round(max(2.0, cm), 1)})

    def depth(self):
        step = HFOV_DEG / DEPTH_COLUMNS
        middle = HFOV_DEG / 2 - (np.arange(DEPTH_COLUMNS) + 0.5) * step
        rays = (middle[:, None] + step * np.array([-0.33, 0.0, 0.33])).ravel()
        cm = np.minimum(self.cast(rays, 0.04), self.cast(rays, 0.15)).reshape(DEPTH_COLUMNS, 3).min(axis=1)
        if self.noise:
            cm = self.column_errors(cm[None] / 100)[0] * 100
        self.bus.publish("sensor/vision/depth", {"status": "ok", "columns": [
            {"bearing_deg": round(float(b), 1), "cm": round(float(d * np.cos(np.radians(b))), 1) if 3 < d <= RANGE_CM else None}
            for b, d in zip(middle, cm)]})         # straight ahead, as services/vision/depth.py has it

    def things(self):
        """What the detector may see: (label or None, x0, y0, x1, y1, height)."""
        return [(label, x0, y0, x1, y1, height) for label, _, x0, y0, x1, y1, height, _ in FURNITURE]

    def detections(self):
        x, y, yaw = self.pose()
        objects = []
        rocking = 1.6 if self.executor.state.status == "running" else 0.4      # degrees; walking measured on the robot, 2027-01-02
        for label, x0, y0, x1, y1, height in self.things():
            near = np.array([np.clip(x, x0, x1), np.clip(y, y0, y1)])
            middle = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
            dx, dy = middle - (x, y)
            bearing = math.degrees(common.wrap_pi(math.atan2(-dx, dy) - yaw))
            cm = float(np.hypot(*(near - (x, y)))) * 100 - CAMERA_M * 100
            if label is None or abs(bearing) > HFOV_DEG / 2 or not 10 < cm < 250 or self.rng.random() < 0.1:
                continue
            if self.cast([bearing], 0.3 if height > 0.3 else 0.1)[0] < cm - 8:
                continue                                     # something else in front of it
            angle = math.atan2(CAMERA_H * 100, cm) + math.radians(self.noise * self.rng.normal(0, rocking))
            half = math.degrees(math.atan2(max(x1 - x0, y1 - y0) / 2, cm / 100)) / HFOV_DEG
            edges = [min(1.0, max(0.0, 0.5 - math.tan(math.atan2(h, cm / 100) + TILT) / (2 * math.tan(VFOV / 2))))
                     for h in (height - CAMERA_H, -CAMERA_H)]
            middle_x = 0.5 - bearing / HFOV_DEG
            objects.append({"box": [round(v, 3) for v in (max(0.0, middle_x - half), edges[0], min(1.0, middle_x + half), edges[1])],
                            "label": label, "score": round(float(self.rng.uniform(0.55, 0.9)), 2),
                            "bearing_deg": round(bearing + self.noise * self.rng.normal(0, 1.5), 1),
                            "floor_cm": round(CAMERA_H * 100 / math.tan(max(angle, 0.02)), 1)})
        self.bus.publish("sensor/vision/detections", {"objects": objects})

    def flow(self):
        x, y, yaw = self.pose()
        if self.flow_from is not None and self.executor.state.status == "running":
            dx, dy = x - self.flow_from[0], y - self.flow_from[1]
            ahead = (-math.sin(yaw) * dx + math.cos(yaw) * dy) * 100
            self.bus.publish("sensor/vision/flow", {"ahead_cm": ahead * self.flow_scale, "dt_s": 0.2, "quality": 0.4})
        else:
            self.flow_scale = self.rng.normal(1, 0.08 * self.noise)
        self.flow_from = (x, y)

    # --- time ---

    def step(self, tick):
        self.t = tick * common.DT
        frame = self.executor.tick()
        if frame is not None:
            self.targets = common.joint_angles(common.servo_angles(frame))
        self.crawler.step(self.targets)
        for every, at, work in ((2, 0, self.imu), (5, 1, self.sonar), (25, 3, self.depth), (25, 13, self.detections),
                                (10, 4, self.flow), (5, 0, self.arbiter.tick), (5, 2, self.body.tick),
                                (5, 3, self.mapper.tick)):
            if tick % every == at:
                work()
        if tick % 10 == 5:
            self.runner.tick(self.world.snapshot(), self.t)

    def explore(self, tour=False):
        reason = self.runner.start(Tour(self.pose) if tour else ExploreHomeMission("de"), self.world.snapshot(), self.t)
        if reason:
            raise SystemExit("mission refused: %s" % reason)


def cells(mapper):
    """The map as int8 [row, column] around the start: 1 occupied, -1 free, 0 unknown; row 0 = farthest ahead."""
    rows = mapper.grid.window(0.0, 0.0, GRID_HALF * GRID_CM)
    return np.array([[{"#": 1, ".": -1, "?": 0}[c] for c in row] for row in rows], np.int8)


def score(grid, reach_cm=10):
    """(share of the free floor of the home found, share of the occupied cells within reach_cm of a real surface)."""
    n = grid.shape[0]
    cx = START[0] + (np.arange(n) - GRID_HALF + 0.5) * GRID_CM / 100
    cy = START[1] + (GRID_HALF - np.arange(n) - 0.5) * GRID_CM / 100
    x, y = np.meshgrid(cx, cy)
    solid = to_solid(x, y)
    floor = (solid > 0) & (x > 0) & (x < WIDTH) & (y > 0) & (y < DEPTH)
    return float(((grid < 0) & floor).sum() / floor.sum()), float((solid[grid > 0] * 100 <= reach_cm).mean())


def to_solid(x, y):
    """Distance in m from the points to the nearest wall or thing that stands on the floor, 0 inside."""
    solid = np.full(np.shape(x), np.inf)
    boxes = [(a - WALL, b - WALL, c + WALL, d + WALL) for a, b, c, d in WALLS]
    for _, kind, x0, y0, x1, y1, _, _ in FURNITURE:
        boxes += [(x0, y0, x1, y1)] if kind != "legs" else \
            [(p, q, p + 0.04, q + 0.04) for p in (x0, x1 - 0.04) for q in (y0, y1 - 0.04)]
    for x0, y0, x1, y1 in boxes:
        solid = np.minimum(solid, np.hypot(np.maximum(np.maximum(x0 - x, x - x1), 0), np.maximum(np.maximum(y0 - y, y - y1), 0)))
    return solid


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="home.npz")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise", type=float, default=1.0, help="share of the sensor errors, 0 = perfect sensors")
    parser.add_argument("--minutes", type=float, default=40.0, help="simulated time at most")
    parser.add_argument("--tour", action="store_true", help="walk a given way through all rooms")
    args = parser.parse_args()
    home = Home(args.seed, args.noise)
    log = {k: [] for k in ("t", "qpos", "true", "believed", "action", "waypoint")}
    maps, map_t, events, done_at = [], [], [], None
    home.bus.listeners.append(lambda s, p, r: events.append((home.t, s, dict(p))) if s in (
        "agent/mission", "cmd/action", "event/stop", "event/rejected", "map/blocked") else None)
    for tick in range(int(args.minutes * 60 / common.DT)):
        home.step(tick)
        if home.crawler.fallen():
            print("fell over at %.0f s" % home.t)
            break
        if home.runner.mission is None and tick > 100:
            if home.runner.last_result is None:
                home.explore(args.tour)
            else:
                done_at = done_at or home.t
                if home.t > done_at + 4:
                    break
        if tick % 10 == 0:
            p, state, f = home.mapper.pose, home.executor.state, home.bus.last.get("map/frontier") or {}
            way = (math.nan, math.nan)
            if f.get("status") == "target" and home.runner.mission is not None:
                a = math.radians(p.heading + f["bearing_deg"])
                way = (p.x - math.sin(a) * f["distance_cm"], p.y + math.cos(a) * f["distance_cm"])
            for key, value in (("t", home.t), ("qpos", home.crawler.data.qpos.copy()), ("true", home.pose()),
                               ("believed", (p.x, p.y, p.heading)), ("waypoint", way),
                               ("action", state.name if state.status == "running" else "")):
                log[key].append(value)
        if tick % 50 == 0:
            maps.append(cells(home.mapper))
            map_t.append(home.t)
    maps.append(cells(home.mapper))
    map_t.append(home.t)
    true, believed = np.array(log["true"]), np.array(log["believed"])
    off = np.hypot(true[:, 0] - START[0] - believed[:, 0] / 100, true[:, 1] - START[1] - believed[:, 1] / 100) * 100
    found, right = score(maps[-1])
    print("%.0f s, %.1f m walked, position off by %.0f cm on average, %.0f at most, %.0f at the end"
          % (home.t, np.hypot(*np.diff(true[:, :2], axis=0).T).sum(), off.mean(), off.max(), off[-1]))
    print("%.0f %% of the free floor found, %.0f %% of the occupied cells within 10 cm of a real surface" % (found * 100, right * 100))
    visited = [n for n, (x0, y0, x1, y1) in ROOMS.items()
               if ((true[:, 0] > x0) & (true[:, 0] < x1) & (true[:, 1] > y0) & (true[:, 1] < y1)).any()]
    print("rooms visited:", ", ".join(visited))
    print("rooms on the map:", [(r["name"], r["x_cm"], r["y_cm"], r["free_m2"]) for r in home.mapper.rooms.values()])
    print("objects:", [(o["label"], o["x"], o["y"], o["n"]) for o in home.mapper.objects if o["n"] > 1])
    print("corrections:", home.mapper.corrections, "step %.2f cm" % home.mapper.pose.step_cm)
    np.savez_compressed(args.out, maps=np.array(maps), map_t=np.array(map_t), **{k: np.array(v) for k, v in log.items()},
                        info=json.dumps({"events": events, "said": home.said, "rooms": list(home.mapper.rooms.values()),
                                         "objects": home.mapper.objects, "found": found, "right": right}, default=str))


if __name__ == "__main__":
    main()
