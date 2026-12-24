"""Follow policy against the follow mission ("folge mir"), walked in PyBullet with the real gait policy.

    python -m learned_locomotion.follow.evaluate --policy follow.npz --gait gait_policy_ppo.zip --rooms 100

Two minutes behind a person who walks and stops (world.py), the same person
for both controllers as long as the robot is not in their way:

- "rules": FollowMission(stay=True) under MissionRunner, the code the robot uses today
- "policy": a new speed and turn rate every 0.2 s

"with person" is the share of the time at most 1 m away and facing them within
45 degrees; a mission that gave up keeps standing until the two minutes are over.
"""
import math

import numpy as np

from learned_locomotion.follow.world import KINDS, PersonRooms
from learned_locomotion.goto.evaluate import Driver, RuleBody, Walk, cli, run_job

LIMIT_S = 120.0


class Score:

    def __init__(self, w):
        self.w, self.near, self.dist = w, [], []

    def add(self):
        self.near.append(bool(self.w.rooms.with_person()[0]))
        self.dist.append(float(self.w.rooms.to_target()[1][0]))

    def result(self, gave_up=None):
        w = self.w
        w.env.close()
        return {"with_person": round(float(np.mean(self.near)), 3), "median_cm": round(100 * float(np.median(self.dist))),
                "touched_s": round(w.touched, 2), "fell": w.fell, "gave_up_s": gave_up, "seconds": round(w.t, 1)}


def run_policy(policy, gait, seed, kind, watch=None, missing="none"):
    w = Walk(gait, seed, kind, watch, PersonRooms, missing)
    d, score = Driver(w, policy), Score(w)
    while w.t < LIMIT_S and not w.fell:
        d.look()
        d.tracker.saw(*w.rooms.detect())
        d.drive()
        score.add()
    return score.result()


def run_rules(speed, gait, seed, kind, watch=None, missing="none"):
    from services.agent.missions import FollowMission, MissionRunner, WorldSnapshot
    w = Walk(gait, seed, kind, watch, PersonRooms, missing)
    body, score, gave_up = RuleBody(), Score(w), None
    runner = MissionRunner(body.send, body.take_outcome, body.stop, speed=speed)

    def world(objects):
        return WorldSnapshot(now=w.t, body_busy=False, detections=tuple(objects), detections_at=w.t,
                             distance_cm=w.ahead_cm(), battery_percent=90.0)

    runner.start(FollowMission("person", stay=True, duration_s=LIMIT_S + 5), world([]), 0.0)
    while w.t < LIMIT_S and not w.fell:
        seen, bearing, dist, ok, height = w.rooms.detect()
        objects = [{"label": "person", "score": 0.8, "box": [0.4, 0.0, 0.6, float(height[0])],
                    "bearing_deg": math.degrees(bearing[0]), "floor_cm": dist[0] * 100 if ok[0] else None}] if seen[0] else []
        if runner.active:
            runner.tick(world(objects), w.t)
            if not runner.active:
                gave_up = round(w.t, 1)
        w.walk(*body.command(w.ahead_cm()))
        score.add()
    return score.result(gave_up)


def table(rows, kinds=KINDS):
    lines = ["%-14s %-8s %5s %12s %10s %8s %8s %5s" % ("controller", "rooms", "n", "with person", "median cm", "touched", "gave up", "fell")]
    for name in dict.fromkeys(r["controller"] for r in rows):
        for kind in tuple(kinds) + ("all",):
            r = [x for x in rows if x["controller"] == name and kind in (x["kind"], "all")]
            if r:
                lines.append("%-14s %-8s %5d %11.0f%% %10.0f %7.0f%% %7.0f%% %4.0f%%" % (
                    name, kind, len(r), 100 * np.mean([x["with_person"] for x in r]), np.median([x["median_cm"] for x in r]),
                    100 * np.mean([x["touched_s"] > 0 for x in r]), 100 * np.mean([x["gave_up_s"] is not None for x in r]),
                    100 * np.mean([x["fell"] for x in r])))
    return "\n".join(lines)


def job(task):
    return run_job(task, run_rules, run_policy)


if __name__ == "__main__":
    cli(__doc__, job, KINDS, table)
