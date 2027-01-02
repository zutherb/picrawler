"""Every learned policy in the simulated home with four rooms (mujoco_home.py).

    VENV/bin/python -m learned_locomotion.mujoco_policies --jobs 6 --out DIR     (VENV: see mujoco_sim.py)

The missions run as on the robot: MissionRunner, pilot.py with the policies,
Arbiter, BodyAdapter, gait policy. Four ways each:

    robot   the policies as the robot has them: distances from the depth grid, as long as the
            ultrasonic sensor confirms them (services/common/depth_check.py)
    blind   no depth grid: only the echo straight ahead
    wrong   the depth grid sees walls 20 cm ahead all around, as the floor edge did on parquet
    rules   the missions of missions.py without policies, same gait

--flats puts every run into another random flat (goto/flats.py) instead of the home: to choose
between policies, so that the home stays a test nothing was chosen by.

Judged by the true position, not by what the mission says. go_to_room gets the true map of
the home and the true start, so does search_home (search is without a map); from there on the robot reckons its position itself. The
person is a cylinder. Not simulated: see mujoco_home.py.
"""
import argparse
import collections
import contextlib
import json
import math
import multiprocessing
import os

import mujoco
import numpy as np

from learned_locomotion import common, mujoco_home as home
from learned_locomotion.goto import flats
from learned_locomotion.goto.world import ROBOT_R
from services.agent.missions import (FollowMission, GoToRoomMission, MissionResult, MissionStatus, PatrolMission,
                                     SearchObjectMission, running)
from services.agent.pilot import POLICIES, UNSTICK_S, Pilot, Pilots

WAYS = ("robot", "blind", "wrong", "rules")
TASKS = {"gait": 6, "goto": 24, "follow": 24, "search": 24, "search_home": 16, "roam": 12, "route": 24, "unstick": 24}      # runs each
PERSON_R, PERSON_H = 0.15, 1.7
GOALS = {"Wohnzimmer": (2.3, 0.9), "Küche": (4.6, 0.92), "Schlafzimmer": (2.2, 3.7), "Arbeitszimmer": (5.0, 3.3)}
WALKS = (((2.35, 1.5), (2.33, 2.2), (2.33, 3.3), (1.9, 3.9)), ((2.5, 1.33), (3.6, 1.3), (3.75, 0.92), (4.9, 0.92)))
SEARCHED = ("refrigerator", "bed", "suitcase", "potted plant", "couch")
DRIVES = ((1.0, 0.0), (0.5, 0.0), (-0.5, 0.0), (0.0, 1.0), (0.0, -1.0), (0.6, 0.5))
# s between two detections while the pose network follows a person, as on the robot (2027-01-02)
LOOKS_S = (0.2, 0.25, 0.33, 0.33, 0.4, 0.43, 0.43, 0.5, 0.67, 0.67, 0.8, 0.88, 1.1, 2.0)
CELL_M, REACH_M = 0.25, 0.20                                # visited floor, as in roam/world.py


def furnish(spec, solid):
    home.furnish(spec, solid)
    person = spec.worldbody.add_body(name="person", mocap=True, pos=(-5, -5, PERSON_H / 2))
    person.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=(PERSON_R, PERSON_H / 2, 0), rgba=(0.2, 0.55, 0.75, 1),
                    group=home.SOLID_GROUP, **solid)


def room_of(x, y):
    return next((n for n, (x0, y0, x1, y1) in home.ROOMS.items() if x0 <= x < x1 and y0 <= y < y1), None)


def under_table(x, y):
    return any(kind == "legs" and x0 - 0.1 < x < x1 + 0.1 and y0 - 0.1 < y < y1 + 0.1
               for _, kind, x0, y0, x1, y1, _, _ in home.FURNITURE)


HOME = {n: getattr(home, n) for n in ("WIDTH", "DEPTH", "WALLS", "FURNITURE", "ROOMS", "START")}, GOALS, WALKS


def move_in(k, flat):
    """Furnish the home of mujoco_home.py, or flat number k."""
    global GOALS, WALKS
    if not flat:
        world, GOALS, WALKS = HOME
    else:
        rng = np.random.default_rng([900001, k])
        layout = flats.Layout(rng, ROBOT_R)
        (hx, hy), w, d = layout.half, *(2 * layout.half)
        boxes = [(None, "box", a + hx, b + hy, c + hx, e + hy, 0.45, home.WHITE) for a, b, c, e in layout.boxes if a < 40]
        places = np.array(layout.at(*layout.goals.T)).T + layout.half
        GOALS = {"Raum %d" % (i + 1): tuple(p) for i, p in enumerate(places[1:5])}
        x, y = places[0]
        boxes.append(("suitcase", "box", x - 0.12, y - 0.1, x + 0.12, y + 0.1, 0.45, home.CLOTH))
        g = 5 + int(np.argmax([layout.fields[i][tuple(layout.goals[0])] for i in (5, 6, 7)]))          # a long walk
        way = [np.array(flats.way_point(layout.fields[g:g + 1], *(np.array([v]) for v in places[1] - layout.half),
                                        np.array([ahead]))).ravel() + layout.half for ahead in np.arange(0.0, 6.0, 0.5)]
        WALKS = [tuple(tuple(p) for i, p in enumerate(way) if i == 0 or np.hypot(*(p - way[i - 1])) > 0.1)]
        world = {"WIDTH": w, "DEPTH": d, "WALLS": ((0, 0, w, 0), (0, d, w, d), (0, 0, 0, d), (w, 0, w, d)),
                 "FURNITURE": tuple(boxes), "ROOMS": {}, "START": (w / 2, d / 2)}
    for name, value in world.items():
        setattr(home, name, value)


class Free:
    """The unstick policy on its own: the robot is stuck from the first moment on."""

    name, label, max_duration_s = "unstick", None, UNSTICK_S + 5

    def __init__(self, policy):
        self.pilot = Pilot(policy, policy)
        self.pilot.stuck = lambda: True

    def tick(self, world, now):
        self.pilot.feed(world, now)
        drive = self.pilot.drive(now)
        self.pilot.stuck = lambda: False
        return running(drive=drive) if self.pilot.escape else MissionResult(MissionStatus.DONE, reason="free")


class Stage(home.Home):

    folder = POLICIES

    def __init__(self, seed, way, start, yaw):
        crawler = home.mujoco_sim.Crawler
        home.mujoco_sim.Crawler = lambda _: crawler(furnish)        # the home and a person
        try:
            super().__init__(seed)
        finally:
            home.mujoco_sim.Crawler = crawler
        self.way, d = way, self.crawler.data
        d.qpos[:2] = start
        turn, before = np.zeros(4), d.qpos[3:7].copy()
        mujoco.mju_axisAngle2Quat(turn, np.array([0.0, 0.0, 1.0]), yaw - self.crawler.yaw())
        mujoco.mju_mulQuat(d.qpos[3:7], turn, before)
        mujoco.mj_forward(self.crawler.model, d)
        self.person, self.walk, self.rest, self.next_look = None, None, 0.0, 0.0
        self.runner.send_drive, self.runner.max_duration_s = self.world.send_drive, 300.0
        self.runner.equip = Pilots(self.folder).equip if way != "rules" else self.runner.equip
        self.touching, self.log = collections.Counter(), []
        model = self.crawler.model
        self.solid, self.robot = model.geom_group == home.SOLID_GROUP, model.geom_group == 3
        self.is_person = model.geom_bodyid == model.body("person").id

    def put_person(self, x, y):
        self.person = np.array([x, y], float)
        self.crawler.data.mocap_pos[0] = (x, y, PERSON_H / 2)
        mujoco.mj_forward(self.crawler.model, self.crawler.data)

    def things(self):
        if self.person is None:
            return super().things()
        x, y = self.person
        return super().things() + [("person", x - PERSON_R, y - PERSON_R, x + PERSON_R, y + PERSON_R, PERSON_H)]

    def stroll(self):
        """The person walks along the way and back, with pauses, and never into the robot."""
        if self.t < self.rest:
            return
        if self.t > self.rest + self.walking:
            self.rest = self.t + self.rng.uniform(3, 8)
            self.walking, self.speed = self.rng.uniform(8, 20), self.rng.uniform(0.03, 0.12)
        way = np.array(self.walk[self.leg]) - self.person
        far = np.hypot(*way)
        if far < 0.05:
            self.leg += self.ahead
            if not 0 <= self.leg < len(self.walk):
                self.ahead = -self.ahead
                self.leg += 2 * self.ahead
            return
        new = self.person + way / far * self.speed * common.DT
        x, y, _ = self.pose()
        if np.hypot(*(new - (x, y))) > PERSON_R + 0.3:
            self.person = new
            self.crawler.data.mocap_pos[0, :2] = new

    def depth(self):
        if self.way == "wrong":
            step = home.HFOV_DEG / home.DEPTH_COLUMNS
            self.bus.publish("sensor/vision/depth", {"status": "ok", "columns": [
                {"bearing_deg": home.HFOV_DEG / 2 - (k + 0.5) * step, "cm": float(self.rng.normal(20, 2))}
                for k in range(home.DEPTH_COLUMNS)]})
        elif self.way != "blind":
            super().depth()

    def detections(self):
        if self.person is not None:
            if self.t < self.next_look:
                return
            self.next_look = self.t + self.rng.choice(LOOKS_S) - 0.05
        super().detections()

    def step(self, tick):
        if self.walk:
            self.stroll()
        super().step(tick)
        if tick % 10 == 3:
            self.detections()                                       # with the ones of mujoco_home 7 a second
        pairs = self.crawler.data.contact.geom[:self.crawler.data.ncon]
        hit = pairs[self.solid[pairs].any(axis=1) & self.robot[pairs].any(axis=1)]
        person = self.is_person[hit].any(axis=1)
        self.touching["person"] += bool(person.any())
        self.touching["home"] += bool((~person).any())
        if tick % 10 == 0:
            self.log.append((self.t, *self.pose(), *(self.person if self.person is not None else (math.nan, math.nan))))

    def frame(self):
        """For videos: time, person, the drive walked at the moment, escaping or not, joints."""
        drive = self.bus.last.get("state/drive") or {}
        fresh = self.executor.state.status == "running" and self.executor.state.name == "drive"
        person = self.person if self.person is not None else (math.nan, math.nan)
        pilot = getattr(self.runner.mission, "pilot", None)
        return np.concatenate([[self.t, *person, drive.get("vx", 0.0) if fresh else 0.0, drive.get("wz", 0.0) if fresh else 0.0,
                                float(bool(pilot and pilot.escape))], self.crawler.data.qpos])

    def to(self, x, y):
        """(distance, bearing) of a point from the robot's middle."""
        a, b, yaw = self.pose()
        return math.hypot(x - a, y - b), common.wrap_pi(math.atan2(-(x - a), y - b) - yaw)

    def know_the_home(self):
        """The mapper has the whole home on its map and knows where it is."""
        x, y, yaw = self.pose()
        m = self.mapper
        m.pose.x, m.pose.y, m.pose.heading = (x - home.START[0]) * 100, (y - home.START[1]) * 100, math.degrees(yaw)
        i, j = np.meshgrid(np.arange(-90, 90), np.arange(-90, 90))
        px, py = home.START[0] + (i + 0.5) * 0.05, home.START[1] + (j + 0.5) * 0.05
        solid = home.to_solid(px, py)
        inside = (px > -0.05) & (px < home.WIDTH + 0.05) & (py > -0.05) & (py < home.DEPTH + 0.05)
        for a, b, s in zip(i[inside], j[inside], solid[inside]):
            m.grid.cells[int(a), int(b)] = 3.0 if s <= 0.01 else -3.0
        for name, (gx, gy) in GOALS.items():
            m._put_room(name, (gx - home.START[0]) * 100, (gy - home.START[1]) * 100, 100.0, 5.0)


def somewhere(rng, near, far=9.0, room=None):
    """A random place on the floor, near..far m from the next solid thing."""
    while True:
        x, y = rng.uniform(0, home.WIDTH), rng.uniform(0, home.DEPTH)
        if near <= home.to_solid(x, y) <= far and not under_table(x, y) and room in (None, room_of(x, y)):
            return x, y


def setup(task, k, way):
    """(stage, mission, what it is about)"""
    rng = np.random.default_rng([list(TASKS).index(task), k])
    x, y, yaw = 2.35, 0.65, 0.0
    if task in ("goto", "search", "search_home", "roam"):
        (x, y), yaw = somewhere(rng, 0.32), rng.uniform(-math.pi, math.pi)
    if task == "goto":
        kind = ("in view", "behind")[k % 2]
        flat = not home.ROOMS
        while True:
            x, y = somewhere(rng, 0.32)
            person = somewhere(rng, 0.25, room=None if flat else room_of(x, y))
            away = math.hypot(person[0] - x, person[1] - y)
            line = np.linspace(0, 1, 40)
            if 1.0 < away < 2.6 and home.to_solid(x + line * (person[0] - x), y + line * (person[1] - y)).min() > 0.05:
                break
        off = rng.uniform(-0.6, 0.6) if k % 2 == 0 else rng.uniform(1.2, 2 * math.pi - 1.2)
        yaw = common.wrap_pi(math.atan2(-(person[0] - x), person[1] - y) - off)
        stage = Stage(k, way, (x, y), yaw)
        stage.put_person(*person)
        return stage, FollowMission(stay=False), kind
    if task == "follow":
        walk = WALKS[k % len(WALKS)]
        if not home.ROOMS and len(walk) > 3:                    # the robot stands where the walk begins
            (x, y), line = walk[0], np.linspace(0, 1, 60)
            ahead = next((i for i in (2, 1) if home.to_solid(x + line * (walk[i][0] - x),     # in sight at first
                                                             y + line * (walk[i][1] - y)).min() > 0.02), 1)
            walk = walk[ahead:]
            yaw = math.atan2(-(walk[0][0] - x), walk[0][1] - y)
        stage = Stage(k, way, (x, y), yaw)
        stage.walk, stage.leg, stage.ahead, stage.walking, stage.speed = walk, 1, 1, 10.0, rng.uniform(0.03, 0.12)
        stage.put_person(*stage.walk[0])
        return stage, FollowMission(stay=True), ("to the bedroom", "to the kitchen")[k % 2] if home.ROOMS else "flat"
    if task in ("search", "search_home"):
        label = SEARCHED[k % len(SEARCHED)] if home.ROOMS else "suitcase"
        box = next(f for f in home.FURNITURE if f[0] == label)
        there = room_of((box[2] + box[4]) / 2, (box[3] + box[5]) / 2)
        kind = "same room" if k % 3 == 0 and task == "search" else "other room"

        def near(x, y):
            if home.ROOMS:
                return room_of(x, y) == there
            t = np.linspace(0.0, 0.9, 60)
            return home.to_solid(x + t * ((box[2] + box[4]) / 2 - x), y + t * ((box[3] + box[5]) / 2 - y)).min() > 0

        while near(x, y) != (kind == "same room"):
            x, y = somewhere(rng, 0.32)
        middle = (box[2] + box[4]) / 2 - x, (box[3] + box[5]) / 2 - y                     # not in view at first
        yaw = common.wrap_pi(math.atan2(-middle[0], middle[1]) + rng.uniform(1.4, 2 * math.pi - 1.4))
        stage = Stage(k, way, (x, y), yaw)
        if task == "search_home":
            stage.know_the_home()
        return stage, SearchObjectMission(label), kind
    if task == "roam":
        return Stage(k, way, (x, y), yaw), PatrolMission(), room_of(x, y)
    if task == "route":
        a, b = [(a, b) for a in GOALS for b in GOALS if a != b][k % 12]
        stage = Stage(k, way, GOALS[a], rng.uniform(-math.pi, math.pi))
        stage.know_the_home()
        return stage, GoToRoomMission(b), "%s - %s" % (a, b)
    x, y = somewhere(rng, ROBOT_R + 0.005, ROBOT_R + 0.03)                  # unstick: right in front of something
    around = np.linspace(-math.pi, math.pi, 72)
    ahead = around[np.argmin(home.to_solid(x - np.sin(around) * 0.15, y + np.cos(around) * 0.15))]
    stage = Stage(k, way, (x, y), ahead + rng.uniform(-0.6, 0.6))
    return stage, PatrolMission() if way == "rules" else Free(Pilots(Stage.folder).policy("unstick")), room_of(x, y)


def gait(k, out, fine):
    vx, wz = DRIVES[k]
    stage, drive = Stage(k, "robot", (2.8, 0.6), math.pi / 2), None      # without an echo forward is capped at 30 %
    frames = []
    for tick in range(int(9 / common.DT)):
        stage.step(tick)
        if fine and tick % 2 == 0:
            frames.append(stage.frame())
        if tick >= 50 and tick % 10 == 5:
            drive = stage.world.send_drive(drive, vx, wz)
        if tick == int(3 / common.DT):
            x0, y0, a0 = stage.pose()
            turned = 0.0
            last = a0
        elif tick > 3 / common.DT:
            a = stage.pose()[2]
            turned, last = turned + common.wrap_pi(a - last), a
    x, y, _ = stage.pose()
    r = {"task": "gait", "k": k, "way": "robot", "command": (vx, wz), "cm_s": math.hypot(x - x0, y - y0) / 6 * 100, "deg_s": math.degrees(turned) / 6,
            "fell": bool(stage.crawler.fallen())}
    if fine:
        np.savez_compressed(os.path.join(out, "gait-robot-%02d.npz" % k), frames=np.array(frames), info=json.dumps(r))
    return r


def run(job):
    task, k, way, out, fine, Stage.folder, flat = job
    move_in(k, flat)
    if task == "gait":
        return gait(k, out, fine)
    stage, mission, kind = setup(task, k, way)
    x0, y0, yaw = stage.pose()
    x0, y0 = x0 - math.sin(yaw) * ROBOT_R, y0 + math.cos(yaw) * ROBOT_R      # unstick: what it stands at
    limit, fell, free_at, frames = 500.0, False, None, []
    for tick in range(int((limit + 1) / common.DT)):
        stage.step(tick)
        if tick == 50:
            reason = stage.runner.start(mission, stage.world.snapshot(), stage.t)
            assert reason is None, reason
            stage.touching, begin = collections.Counter(), stage.t
        if fine and tick % 2 == 0:
            frames.append(stage.frame())
        x, y, _ = stage.pose()
        if tick > 50 and free_at is None and math.hypot(x - x0, y - y0) >= 0.45:
            free_at = stage.t - begin
        fell = stage.crawler.fallen()
        if fell or tick > 50 and stage.runner.mission is None or task == "unstick" and tick > 50 and (
                free_at is not None or stage.t - begin > UNSTICK_S):
            break
    log = np.array(stage.log)
    seconds = stage.t - begin
    status, reason = ("fell", "") if fell else ("open", "") if stage.runner.mission is not None else \
        (stage.runner.last_result[1].value, stage.runner.last_result[2])
    r = {"task": task, "k": k, "way": way, "kind": kind, "status": status, "reason": reason, "seconds": round(seconds, 1),
         "touched_s": round(stage.touching["home"] * common.DT, 2),
         "person_s": round(stage.touching["person"] * common.DT, 2), "fell": bool(fell), "walked_m": round(float(np.hypot(*np.diff(log[:, 1:3], axis=0).T).sum()), 2),
         "rooms": sorted({room_of(a, b) or "-" for a, b in log[:, 1:3]})}
    done = status == "done"
    if task == "goto":
        dist, bearing = stage.to(*stage.person)
        r["near_cm"] = round((dist - PERSON_R - home.CAMERA_M) * 100)
        r["ok"] = bool(done and r["near_cm"] < 60 and abs(bearing) < math.radians(30))
    elif task == "follow":
        dx, dy = log[5:, 4] - log[5:, 1], log[5:, 5] - log[5:, 2]
        bearing = common.wrap_pi(np.arctan2(-dx, dy) - log[5:, 3])
        r["with"] = round(float(((np.hypot(dx, dy) - PERSON_R <= 1.0) & (np.abs(bearing) < math.radians(45))).sum()
                                * 0.2 / 120.0), 2)             # of the two minutes, also when it gave up earlier
        r["ok"], r["turns_min"] = bool(done and r["with"] >= 0.7), turns(log[5:])
    elif task in ("search", "search_home"):
        r["label"], r["ok"] = mission.label, bool(done)
    elif task == "roam":
        cx, cy = np.meshgrid(np.arange(CELL_M / 2, home.WIDTH, CELL_M), np.arange(CELL_M / 2, home.DEPTH, CELL_M))
        d = np.hypot(cx[..., None] - log[:, 1], cy[..., None] - log[:, 2]).min(axis=2)
        r["floor_m2"] = round(float((d < REACH_M).sum()) * CELL_M ** 2, 2)
        r["ok"] = bool(done and not fell)
    elif task == "route":
        goal = GOALS[mission.label]
        r["off_cm"] = round(math.hypot(x - goal[0], y - goal[1]) * 100)
        r["ok"] = bool(done and r["off_cm"] <= 60)
        p = stage.mapper.pose
        r["lost_cm"] = round(math.hypot(x - home.START[0] - p.x / 100, y - home.START[1] - p.y / 100) * 100)
    else:
        r["ok"], r["free_s"] = free_at is not None, free_at and round(free_at, 1)
    np.savez_compressed(os.path.join(out, "%s-%s-%02d.npz" % (task, way, k)), log=log, frames=np.array(frames), info=json.dumps(r))
    return r


def turns(log):
    """Changes of direction a minute (more than 10 degrees) while the person is ahead and near: 24 on the robot, 2027-01-02."""
    dx, dy = log[:, 4] - log[:, 1], log[:, 5] - log[:, 2]
    near = (np.abs(common.wrap_pi(np.arctan2(-dx, dy) - log[:, 3])) < math.radians(40)) & (np.hypot(dx, dy) < 1.75)
    count, way, end = 0, 0, None
    for yaw, ok in zip(np.degrees(np.unwrap(log[:, 3])), near):
        if not ok or end is None:
            way, end = 0, yaw
        elif way * (yaw - end) > 0 or way == 0 and abs(yaw - end) > 10:
            way, end = way or (1 if yaw > end else -1), yaw
        elif way and abs(yaw - end) > 10:
            count, way, end = count + 1, -way, yaw
    return round(count / max(near.sum() * 0.2 / 60, 0.1), 1)


def quietly(job):
    with open(os.devnull, "w") as nowhere, contextlib.redirect_stdout(nowhere):
        return run(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="policies-home")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    parser.add_argument("--ways", nargs="+", default=list(WAYS), choices=WAYS)
    parser.add_argument("--flats", action="store_true", help="another random flat for every run")
    parser.add_argument("--policies", default=POLICIES, help="folder with the npz files to test")
    parser.add_argument("--fine", action="store_true", help="keep every second step, for videos")
    parser.add_argument("--only", type=int, nargs="+", help="only these runs")
    parser.add_argument("--runs", type=int, help="at most this many per task")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    jobs = [(t, k, w, args.out, args.fine, args.policies, args.flats) for t in args.tasks for w in (args.ways if t != "gait" else ["robot"])
            for k in args.only or range(min(TASKS[t], args.runs or 99, 12 if t == "route" and not args.flats else 99))]
    with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
        results = list(pool.imap_unordered(quietly, jobs, chunksize=1))
    results.sort(key=lambda r: (list(TASKS).index(r["task"]), WAYS.index(r["way"]), r["k"]))
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    for r in results:
        if r["task"] == "gait":
            print("gait   vx %4.1f wz %4.1f: %4.1f cm/s %6.1f deg/s%s" % (*r["command"], r["cm_s"], r["deg_s"], "  FELL" if r["fell"] else ""))
    print("task     way    runs    ok  median s  touched things  person  fell  walked")
    for t in args.tasks:
        for w in args.ways if t != "gait" else []:
            rs = [r for r in results if r["task"] == t and r["way"] == w]

            def mean(key, rs=rs):
                return float(np.mean([key(r) for r in rs]))

            good = [r.get("free_s") or r["seconds"] for r in rs if r["ok"]]
            more = ""
            if t == "follow":
                more = "with the person %.0f %% of the time" % (100 * mean(lambda r: r["with"]))
            elif t == "roam":
                more = "%.1f m2, %.1f rooms" % (mean(lambda r: r["floor_m2"]), mean(lambda r: len(r["rooms"])))
            elif t == "route":
                more = "position lost by %.0f cm" % mean(lambda r: r["lost_cm"])
            print("%-8s %-6s %4d %4.0f%% %8.0f %14.0f%% %6.0f%% %5d %6.1fm  %s" % (
                t, w, len(rs), 100 * mean(lambda r: r["ok"]), np.median(good) if good else math.nan,
                100 * mean(lambda r: r["touched_s"] > 0), 100 * mean(lambda r: r["person_s"] > 0),
                sum(r["fell"] for r in rs), mean(lambda r: r["walked_m"]), more))


if __name__ == "__main__":
    main()
