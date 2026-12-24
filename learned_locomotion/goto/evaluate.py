"""Go-to policy against the mission rules, walked in PyBullet with the real gait policy.

    python -m learned_locomotion.goto.evaluate --policy goto.npz --gait gait_policy_ppo.zip --rooms 100

Both controllers get the same rooms, robots and sensor errors (seeded):

- "rules": FollowMission(stay=False) under MissionRunner, the code the robot
  uses today for "komm her", one short walk or turn at a time, with the
  body's 15 cm interlock
- "policy": a new speed and turn rate every 0.2 s, no standing still to look

Success: the controller says it arrived, and the target is at most 60 cm away
within 30 degrees. "clean" additionally needs a run without touching anything.
"""
import argparse
import json
import math
import multiprocessing
import os

import numpy as np

from learned_locomotion import common
from learned_locomotion.goto import contract as C
from learned_locomotion.goto.world import COLUMNS, Rooms

KINDS = ("open", "behind", "blocked")
MISSING = ("none", "imu", "sonar", "floor")
LIMIT_S = 120.0
TICKS = int(round(C.DT / common.DT))        # gait steps per decision


class Walk:
    """One room in PyBullet. walk(vx, wz) advances 0.2 s; the sensors come from Rooms.
    watch(self) is called every 0.1 s (record.py)."""

    def __init__(self, gait, seed, kind, watch=None, rooms=Rooms, missing="none"):
        import pybullet as p
        from learned_locomotion import sim_env
        self.p, self.gait, self.watch = p, gait, watch
        self.rng = np.random.default_rng(seed)
        self.rooms = rooms(1, self.rng, hard=kind)
        self.imu_ok, self.sonar_ok, self.floor_ok = (missing != s for s in ("imu", "sonar", "floor"))
        self.rooms.imu_ok[:], self.rooms.sonar_ok[:], self.rooms.floor_ok[:] = self.imu_ok, self.sonar_ok, self.floor_ok
        x, y, yaw = self.rooms.pose[0]                      # before anything reads the robot's own pose
        self.env = env = sim_env.PiCrawlerVisionEnv(obstacles=False)
        env.sensor_modes = {"imu": "ok" if self.imu_ok else "missing", "vision": "missing",
                            "ultrasonic": "ok" if self.sonar_ok else "missing"}
        env._sample_command = lambda: setattr(env, "cmd", (0.0, 0.0))
        env._obstacle_distance = lambda state: min(1.0, float(self._ahead()))
        env.reset(seed=seed)
        z = p.getBasePositionAndOrientation(env.robot, physicsClientId=env.client)[0][2]
        p.resetBasePositionAndOrientation(env.robot, [x, y, z], p.getQuaternionFromEuler([0, 0, yaw - math.pi / 2]),
                                          physicsClientId=env.client)
        self._pose()
        assert np.hypot(self.rooms.pose[0, 0] - x, self.rooms.pose[0, 1] - y) < 0.03, "robot is not at the start"
        env.sensors = sim_env.Sensors(env, env.np_random, True, env.sensor_modes)
        env.sensors.update(env._state(), 0)
        self.bodies = [self._solid(c, r, 0.3) for c, r in zip(self.rooms.obst[0], self.rooms.obst_r[0]) if c[0] < 40]
        self.looks = ["obstacle"] * len(self.bodies)        # what each body is, for record.py
        if self.rooms.solid_target:
            self.bodies.append(self._solid(self.rooms.target[0], self.rooms.target_r[0], self.rooms.target_h[0]))
            self.looks.append("target")
            self.target_body = self.bodies[-1]
        hx, hy = self.rooms.half[0]
        for cx, cy, ex, ey in ((hx + .05, 0, .05, hy), (-hx - .05, 0, .05, hy), (0, hy + .05, hx, .05), (0, -hy - .05, hx, .05)):
            shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=[ex, ey, 0.15], physicsClientId=env.client)
            self.bodies.append(p.createMultiBody(0, shape, basePosition=[cx, cy, 0.15], physicsClientId=env.client))
            self.looks.append("wall")
        self.sonar = [3.0] * 3
        self.t, self.touched, self.fell = 0.0, 0.0, False
        self.hold = None
        self.obs = env._observe()
        self.start_cm = round(float(self.rooms.to_target()[1][0]) * 100)

    def _solid(self, centre, r, h):
        p, c = self.p, self.env.client
        shape = p.createCollisionShape(p.GEOM_CYLINDER, radius=float(r), height=float(h), physicsClientId=c)
        return p.createMultiBody(0, shape, basePosition=[float(centre[0]), float(centre[1]), float(h) / 2], physicsClientId=c)

    def _ahead(self):
        self._pose()
        return self.rooms.cast(np.radians([[-7.5, -3.75, 0.0, 3.75, 7.5]])).min()

    def _pose(self):
        s = self.env._state()
        com = s["rot"] @ self.env.com                       # the base is placed by its centre of mass
        self.rooms.pose[0] = (s["pos"][0] - com[0], s["pos"][1] - com[1], s["yaw"] + math.pi / 2)

    def walk(self, vx, wz):
        env, p = self.env, self.p
        for tick in range(TICKS):
            if wz == 0.0 and vx != 0.0:
                self.hold = env.sensors.imu_yaw() if self.hold is None else self.hold
            else:
                self.hold = None
            env.cmd = (vx, common.heading_hold(wz, self.hold, env.sensors.imu_yaw()) if self.hold is not None else wz)
            self.obs = env._observe()
            self.obs, _, done, _, _ = env.step(self.gait(self.obs))
            self.fell |= bool(done)
            self.t += common.DT
            if self.rooms.moving:
                self._pose()
                self.rooms.advance(common.DT)
                p.resetBasePositionAndOrientation(self.target_body, [*self.rooms.target[0], self.rooms.target_h[0] / 2],
                                                  [0, 0, 0, 1], physicsClientId=env.client)
            if any(p.getContactPoints(env.robot, b, physicsClientId=env.client) for b in self.bodies):
                self.touched += common.DT
            if self.watch and tick % 5 == 4:
                self._pose()
                self.watch(self)
        self._pose()
        self.sonar = [float(self.rooms.sonar()[0])] + self.sonar[:2]

    def sonar_m(self):
        return float(np.median(self.sonar))

    def ahead_cm(self):
        """The ultrasonic distance as the missions get it, None without the sensor."""
        return self.sonar_m() * 100 if self.sonar_ok else None

    def verdict(self, claimed):
        there, d = bool(self.rooms.there()[0]), self.rooms.to_target()[1]
        self.env.close()
        return {"success": bool(claimed and there), "false_arrival": bool(claimed and not there), "touched_s": round(self.touched, 2),
                "fell": self.fell, "seconds": round(self.t, 1), "start_cm": self.start_cm, "left_cm": round(float(d[0]) * 100)}


class Driver:
    """A policy at the wheel of a Walk: look(), then tell the tracker about the target, then drive()."""

    def __init__(self, w, policy):
        self.w, self.policy, self.k = w, policy, 0
        self.tracker, self.action = C.Tracker(1, COLUMNS), np.zeros((1, 2))
        self.imu_ok, self.floor_ok = np.array([w.imu_ok]), np.array([w.floor_ok])
        self.sonar_ok = np.array([w.sonar_ok])

    def look(self):
        """Read IMU, ultrasonic and floor; returns the floor columns if there are new ones."""
        self.gyro = np.array([self.w.env.sensors.imu[4]])
        self.sonar = np.array([self.w.sonar_m()])
        if self.k:
            self.tracker.moved(self.action, self.gyro, self.imu_ok)
        floor = self.w.rooms.floor() if self.k % C.FLOOR_EVERY == 0 else None
        if floor is not None:
            self.tracker.saw_floor(*floor)
        self.tracker.heard(self.sonar, self.sonar_ok)
        return floor if self.w.floor_ok else None

    def drive(self):
        cmd = self.policy(self.tracker.observe(self.sonar, self.sonar_ok, self.gyro, self.imu_ok, self.floor_ok))
        self.w.walk(float(cmd[0, 0]), float(cmd[0, 1]))
        ahead = min(1.0, self.sonar[0]) if self.w.sonar_ok else None
        self.action = np.array([[common.effective_vx(cmd[0, 0], ahead), cmd[0, 1]]])
        self.k += 1


def run_policy(policy, gait, seed, kind, watch=None, missing="none"):
    w = Walk(gait, seed, kind, watch, missing=missing)
    d = Driver(w, policy)
    while w.t < LIMIT_S and not w.fell:
        d.look()
        found = w.rooms.detect()
        d.tracker.saw(*found)
        if C.arrived(*found[:4], d.sonar, d.sonar_ok)[0]:
            return w.verdict(True)
        d.drive()
    return w.verdict(False)


class RuleBody:
    """The body under the mission rules: one short walk or turn at a time, behind the 15 cm interlock."""

    def __init__(self):
        self.next, self.outcomes, self.todo = 0, {}, {}

    @staticmethod
    def scale(speed):
        from services.body.walker import magnitude
        return magnitude(speed)

    def send(self, name, steps, speed):
        self.next += 1
        self.todo = {"id": self.next, "name": name, "left": 0.5 * steps, "wait": 0.2, "scale": self.scale(speed)}
        return self.next

    def take_outcome(self, cmd_id):
        return self.outcomes.pop(cmd_id, None)

    def stop(self, reason):
        self.todo = {}

    def command(self, ahead_cm):
        """(vx, wz) for the next 0.2 s."""
        from services.body.walker import ACTIONS
        todo = self.todo
        if not todo:
            return 0.0, 0.0
        if todo["name"] == "forward" and ahead_cm is not None and ahead_cm < 15.0:
            self.outcomes[todo["id"]] = ("rejected" if todo["wait"] > 0 else "stopped", "obstacle %.0f cm" % ahead_cm)
            self.todo = {}
            return 0.0, 0.0
        if todo["wait"] > 0:
            todo["wait"] -= C.DT
            return 0.0, 0.0
        todo["left"] -= C.DT
        if todo["left"] <= 1e-6:
            self.outcomes[todo["id"]] = ("done", "")
            self.todo = {}
        vx, wz = ACTIONS[todo["name"]]
        return vx * todo["scale"], wz * todo["scale"]


def run_rules(speed, gait, seed, kind, watch=None, missing="none"):
    from services.agent.missions import FollowMission, MissionRunner, MissionStatus, WorldSnapshot
    w = Walk(gait, seed, kind, watch, missing=missing)
    body = RuleBody()
    runner = MissionRunner(body.send, body.take_outcome, body.stop, speed=speed)

    def world(objects):
        return WorldSnapshot(now=w.t, body_busy=False, detections=tuple(objects), detections_at=w.t,
                             distance_cm=w.ahead_cm(), battery_percent=90.0)

    runner.start(FollowMission("cup", stay=False, duration_s=LIMIT_S), world([]), 0.0)
    while w.t < LIMIT_S and not w.fell:
        seen, bearing, dist, ok, height = w.rooms.detect()
        objects = [{"label": "cup", "score": 0.8, "box": [0.4, 0.0, 0.6, float(height[0])],
                    "bearing_deg": math.degrees(bearing[0]), "floor_cm": dist[0] * 100 if ok[0] else None}] if seen[0] else []
        runner.tick(world(objects), w.t)
        if not runner.active:
            return w.verdict(runner.last_result[1] is MissionStatus.DONE)
        w.walk(*body.command(w.ahead_cm()))
    return w.verdict(False)


def load_gait(path):
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    model = PPO.load(path, device="cpu")
    return lambda obs: model.predict(obs, deterministic=True)[0]


_loaded = {}


def run_job(task, run_rules, run_policy):
    name, controller, arg, gait_path, seed, kind, missing = task
    if gait_path not in _loaded:
        _loaded[gait_path] = load_gait(gait_path)
    run, who = (run_rules, arg) if controller == "rules" else (run_policy, C.Policy(arg))
    result = run(who, _loaded[gait_path], seed, kind, missing=missing)
    return dict(result, controller=name, kind=kind, seed=seed, missing=missing)


def job(task):
    return run_job(task, run_rules, run_policy)


def table(rows, kinds=KINDS):
    lines = ["%-14s %-8s %5s %8s %6s %7s %7s %5s %9s" % ("controller", "rooms", "n", "success", "clean", "touched", "wrong", "fell",
                                                    "median s")]
    for name in dict.fromkeys(r["controller"] for r in rows):
        for kind in tuple(kinds) + ("all",):
            r = [x for x in rows if x["controller"] == name and kind in (x["kind"], "all")]
            if not r:
                continue
            good = [x["seconds"] for x in r if x["success"]]
            lines.append("%-14s %-8s %5d %7.0f%% %5.0f%% %6.0f%% %6.0f%% %4.0f%% %9.1f" % (
                name, kind, len(r), 100 * np.mean([x["success"] for x in r]),
                100 * np.mean([x["success"] and x["touched_s"] == 0 for x in r]),
                100 * np.mean([x["touched_s"] > 0 for x in r]), 100 * np.mean([x["false_arrival"] for x in r]),
                100 * np.mean([x["fell"] for x in r]), np.median(good) if good else float("nan")))
    return "\n".join(lines)


def cli(doc, job, kinds, show, argv=None):
    """The command line of all evaluations: controllers x rooms x missing sensors, a table each."""
    ap = argparse.ArgumentParser(description=doc.splitlines()[0])
    ap.add_argument("--policy", nargs="*", default=[])
    ap.add_argument("--gait", required=True, help="gait_policy_ppo.zip")
    ap.add_argument("--rules-speed", type=int, nargs="*", default=[60])
    ap.add_argument("--rooms", type=int, default=60, help="per kind of room")
    ap.add_argument("--missing", nargs="*", choices=MISSING, default=["none"], help="sensors the robot lacks, one case each")
    ap.add_argument("--seed", type=int, default=100_000)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 6))
    ap.add_argument("--json")
    args = ap.parse_args(argv)
    who = [("rules %d" % s, "rules", s) for s in args.rules_speed]
    who += [(os.path.splitext(os.path.basename(f))[0], "policy", f) for f in args.policy]
    tasks = [(n, c, a, args.gait, args.seed + i, kind, m)
             for m in args.missing for i in range(args.rooms) for kind in kinds for n, c, a in who]
    with multiprocessing.get_context("spawn").Pool(args.jobs) as pool:
        rows = list(pool.imap_unordered(job, tasks, chunksize=2))
    rows.sort(key=lambda r: (r["controller"], r["kind"], r["seed"]))
    for m in args.missing:
        print("missing sensor: %s" % m)
        print(show([r for r in rows if r["missing"] == m], kinds))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=0)


def main(argv=None):
    cli(__doc__, job, KINDS, table, argv)


if __name__ == "__main__":
    main()
