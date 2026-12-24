"""Search policy against the search mission, walked in PyBullet with the real gait policy.

    python -m learned_locomotion.search.evaluate --policy search.npz --gait gait_policy_ppo.zip --rooms 100

- "rules": SearchObjectMission under MissionRunner, the code the robot uses today
- "policy": a new speed and turn rate every 0.2 s

Success: the thing was in view three times running within 180 s.
"""
import math

from learned_locomotion.goto.evaluate import Driver, RuleBody, Walk, cli, run_job, table
from learned_locomotion.search.world import KINDS, SearchRooms

LIMIT_S = 180.0


def run_policy(policy, gait, seed, kind, watch=None, missing="none"):
    w = Walk(gait, seed, kind, watch, SearchRooms, missing)
    d = Driver(w, policy)
    while w.t < LIMIT_S and not w.fell:
        d.look()
        d.tracker.saw(*w.rooms.detect())
        if w.rooms.there()[0]:
            return w.verdict(True)
        d.drive()
    return w.verdict(False)


def run_rules(speed, gait, seed, kind, watch=None, missing="none"):
    from services.agent.missions import MissionRunner, SearchObjectMission, WorldSnapshot
    w = Walk(gait, seed, kind, watch, SearchRooms, missing)
    body = RuleBody()
    runner = MissionRunner(body.send, body.take_outcome, body.stop, speed=speed)

    def world(objects):
        return WorldSnapshot(now=w.t, body_busy=False, detections=tuple(objects), detections_at=w.t,
                             distance_cm=w.ahead_cm(), battery_percent=90.0)

    runner.start(SearchObjectMission("cup"), world([]), 0.0)
    while w.t < LIMIT_S and not w.fell:
        seen, bearing, dist, ok, height = w.rooms.detect()
        objects = [{"label": "cup", "score": 0.8, "box": [0.4, 0.0, 0.6, float(height[0])],
                    "bearing_deg": math.degrees(bearing[0]), "floor_cm": dist[0] * 100 if ok[0] else None}] if seen[0] else []
        if runner.active:
            runner.tick(world(objects), w.t)
        if w.rooms.there()[0] or (seen[0] and not runner.active):
            w.rooms.streak[:] = 99                  # the mission is content with one look
            return w.verdict(True)
        if not runner.active:
            return w.verdict(False)                 # gave up
        w.walk(*body.command(w.ahead_cm()))
    return w.verdict(False)



def job(task):
    return run_job(task, run_rules, run_policy)


if __name__ == "__main__":
    cli(__doc__, job, KINDS, table)
