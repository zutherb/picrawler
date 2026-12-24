"""Roam policy against the patrol mission, walked in PyBullet with the real gait policy.

    python -m learned_locomotion.roam.evaluate --policy roam.npz --gait gait_policy_ppo.zip --rooms 100

Two minutes of walking around:

- "rules": PatrolMission under MissionRunner, the code the robot uses today,
  but without its limit of 12 legs, which would end it early
- "policy": a new speed and turn rate every 0.2 s

"floor" is the visited area in square metres, cells of 25 cm.
"""
import numpy as np

from learned_locomotion.goto.evaluate import Driver, RuleBody, Walk, cli, run_job
from learned_locomotion.roam.world import CELL_M, KINDS, RoamRooms

LIMIT_S = 120.0


def result(w, gave_up=None):
    w.env.close()
    return {"floor_m2": round(float(w.rooms.visited.sum()) * CELL_M ** 2, 2), "touched_s": round(w.touched, 2), "fell": w.fell,
            "gave_up_s": gave_up, "seconds": round(w.t, 1)}


def run_policy(policy, gait, seed, kind, watch=None, missing="none"):
    w = Walk(gait, seed, kind, watch, RoamRooms, missing)
    d = Driver(w, policy)
    while w.t < LIMIT_S and not w.fell:
        d.look()
        d.tracker.saw(*w.rooms.detect())
        d.drive()
        w.rooms.visit()
    return result(w)


def run_rules(speed, gait, seed, kind, watch=None, missing="none"):
    from services.agent.missions import MissionRunner, PatrolMission, WorldSnapshot
    w = Walk(gait, seed, kind, watch, RoamRooms, missing)
    body, gave_up = RuleBody(), None
    runner = MissionRunner(body.send, body.take_outcome, body.stop, speed=speed, hard_max_steps=10_000)

    def world():
        return WorldSnapshot(now=w.t, body_busy=False, distance_cm=w.ahead_cm(), battery_percent=90.0)

    mission = PatrolMission(duration_s=LIMIT_S + 5, max_legs=10_000)
    mission.max_steps = 10_000
    runner.start(mission, world(), 0.0)
    while w.t < LIMIT_S and not w.fell:
        if runner.active:
            runner.tick(world(), w.t)
            if not runner.active:
                gave_up = round(w.t, 1)
        w.walk(*body.command(w.ahead_cm()))
        w.rooms.visit()
    return result(w, gave_up)


def table(rows, kinds=KINDS):
    lines = ["%-14s %-10s %5s %9s %8s %10s %8s %5s" % ("controller", "rooms", "n", "floor m2", "touched", "touched s", "gave up", "fell")]
    for name in dict.fromkeys(r["controller"] for r in rows):
        for kind in tuple(kinds) + ("all",):
            r = [x for x in rows if x["controller"] == name and kind in (x["kind"], "all")]
            if r:
                lines.append("%-14s %-10s %5d %9.1f %7.0f%% %10.1f %7.0f%% %4.0f%%" % (
                    name, kind, len(r), np.mean([x["floor_m2"] for x in r]), 100 * np.mean([x["touched_s"] > 0 for x in r]),
                    np.mean([x["touched_s"] for x in r]), 100 * np.mean([x["gave_up_s"] is not None for x in r]),
                    100 * np.mean([x["fell"] for x in r])))
    return "\n".join(lines)


def job(task):
    return run_job(task, run_rules, run_policy)


if __name__ == "__main__":
    cli(__doc__, job, KINDS, table)
