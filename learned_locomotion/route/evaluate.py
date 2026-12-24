"""Route policy against the go_to_room mission, walked in PyBullet with the real gait policy.

    python -m learned_locomotion.route.evaluate --policy route.npz --gait gait_policy_ppo.zip --rooms 100

Both controllers get the same homes, robots, sensor and position errors (seeded),
and the same map: the mapper's Grid, drawn as it is without the new things, which
appear in it as the sensors see them, and explore.route once a second.

- "rules": GoToRoomMission under MissionRunner, the code the robot uses today,
  with the body's 15 cm interlock
- "policy": a new speed and turn rate every 0.2 s toward the route's way point

Both end when the route says "arrived" or "no_path". Success: arrived, and the
goal is really at most 60 cm away.
"""
import math

import numpy as np

from learned_locomotion.goto import contract as C
from learned_locomotion.goto.evaluate import Driver, RuleBody, Walk, cli, run_job, table
from learned_locomotion.route.world import KINDS, REPORT_EVERY, Homes

LIMIT_S = 300.0
NO_ECHO_M = 3.0


class Map:
    """The robot's map: the mapper's grid and planner, in cm, at the believed pose."""

    def __init__(self, rooms):
        from services.mapper import explore, logic
        self.explore, self.logic, self.rooms = explore, logic, rooms
        self.grid = grid = logic.Grid(5.0)
        hx, hy = rooms.half[0]
        known = rooms.mapped[0]
        centres, radii = rooms.obst[0][known], rooms.obst_r[0][known]
        for i in range(math.floor(-hx * 20) - 1, math.ceil(hx * 20) + 1):
            for j in range(math.floor(-hy * 20) - 1, math.ceil(hy * 20) + 1):
                x, y = (i + 0.5) * 0.05, (j + 0.5) * 0.05
                solid = abs(x) > hx or abs(y) > hy or (np.hypot(centres[:, 0] - x, centres[:, 1] - y) - radii).min() < 0.02
                grid.cells[(i, j)] = logic.LIMIT if solid else -logic.LIMIT

    def pose(self):
        x, y, yaw = self.rooms.believed()[0]
        return x * 100, y * 100, math.degrees(yaw) - 90.0           # the mapper's heading 0 is +y

    def feed(self, sonar_m, floor=None):
        """One ultrasonic reading (None: no sensor) and, if new, the floor columns, drawn as the mapper does."""
        x, y, heading = self.pose()
        if sonar_m is not None:
            cm = sonar_m * 100 if sonar_m < NO_ECHO_M else None
            self.grid.cone(x, y, heading, cm, 15.0, 200.0 if cm is not None else 100.0)
        if floor is not None:
            for bearing, d in zip(*(a[0] for a in floor)):
                self.grid.cone(x, y, heading + math.degrees(bearing), None if np.isnan(d) else d * 100, 2.5, 150.0)

    def route(self):
        goal = self.rooms.target[0] * 100
        return self.explore.route(self.grid.cells, 5.0, self.pose(), goal, arrive_cm=self.logic.ARRIVE_CM, reach_cm=200.0)


def run_policy(policy, gait, seed, kind, watch=None, missing="none"):
    w = Walk(gait, seed, kind, watch, Homes, missing)
    d, known = Driver(w, policy), Map(w.rooms)
    yes, no, zero = np.ones(1, bool), np.zeros(1, bool), np.zeros(1)
    while w.t < LIMIT_S and not w.fell:
        w.rooms.localize()
        known.feed(w.sonar[0] if w.sonar_ok else None, d.look())
        if d.k % REPORT_EVERY == 0:
            route = known.route()
            if route["status"] != "target":
                return w.verdict(route["status"] == "arrived")
            d.tracker.saw(yes, np.radians([route["bearing_deg"]]), np.array([route["distance_cm"] / 100]), yes, zero)
        else:
            d.tracker.saw(no, zero, zero, no, zero)
        d.drive()
    return w.verdict(False)


def run_rules(speed, gait, seed, kind, watch=None, missing="none"):
    from services.agent.missions import GoToRoomMission, MissionRunner, MissionStatus, WorldSnapshot
    w = Walk(gait, seed, kind, watch, Homes, missing)
    known, body = Map(w.rooms), RuleBody()
    runner = MissionRunner(body.send, body.take_outcome, body.stop, speed=speed, max_duration_s=LIMIT_S)
    step_cm = 100 * C.VX_GAIN * body.scale(speed) * 0.5             # the mapper learns it from the walks
    route, route_at, k = None, None, 0

    def world():
        return WorldSnapshot(now=w.t, body_busy=False, distance_cm=w.ahead_cm(), battery_percent=90.0,
                             route=route, route_at=route_at)

    runner.start(GoToRoomMission("goal"), world(), 0.0)
    while w.t < LIMIT_S and not w.fell:
        w.rooms.localize()
        known.feed(w.sonar[0] if w.sonar_ok else None, w.rooms.floor() if w.floor_ok and k % C.FLOOR_EVERY == 0 else None)
        if k % REPORT_EVERY == 0:
            route, route_at = dict(known.route(), step_cm=step_cm), w.t
        runner.tick(world(), w.t)
        if not runner.active:
            return w.verdict(runner.last_result[1] is MissionStatus.DONE)
        w.walk(*body.command(w.ahead_cm()))
        k += 1
    return w.verdict(False)


def job(task):
    return run_job(task, run_rules, run_policy)


if __name__ == "__main__":
    cli(__doc__, job, KINDS, table)
