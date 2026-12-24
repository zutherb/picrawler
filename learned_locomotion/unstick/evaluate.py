"""Getting free against the patrol mission's way of avoiding things, walked in PyBullet with the real gait policy.

    python -m learned_locomotion.unstick.evaluate --policy unstick.npz --gait gait_policy_ppo.zip --rooms 100

- "rules": PatrolMission (turn away, walk on) under MissionRunner, the code the robot uses today
- "policy": a new speed and turn rate every 0.2 s

Success: half a metre away from there with a free way ahead within 60 s.
"""

from learned_locomotion.goto.evaluate import Driver, RuleBody, Walk, cli, run_job, table
from learned_locomotion.unstick.world import KINDS, StuckRooms

LIMIT_S = 60.0


def run_policy(policy, gait, seed, kind, watch=None, missing="none"):
    w = Walk(gait, seed, kind, watch, StuckRooms, missing)
    d = Driver(w, policy)
    while w.t < LIMIT_S and not w.fell:
        d.look()
        d.tracker.saw(*w.rooms.detect())
        if w.rooms.there()[0]:
            return w.verdict(True)
        d.drive()
    return w.verdict(False)


def run_rules(speed, gait, seed, kind, watch=None, missing="none"):
    from services.agent.missions import MissionRunner, PatrolMission, WorldSnapshot
    w = Walk(gait, seed, kind, watch, StuckRooms, missing)
    body = RuleBody()
    runner = MissionRunner(body.send, body.take_outcome, body.stop, speed=speed, max_retries=1000, hard_max_steps=10_000)
    mission = PatrolMission(duration_s=LIMIT_S + 5, max_legs=10_000)
    mission.max_steps = 10_000

    def world():
        return WorldSnapshot(now=w.t, body_busy=False, distance_cm=w.ahead_cm(), battery_percent=90.0)

    runner.start(mission, world(), 0.0)
    while w.t < LIMIT_S and not w.fell:
        if w.rooms.there()[0]:
            return w.verdict(True)
        if runner.active:
            runner.tick(world(), w.t)
        w.walk(*body.command(w.ahead_cm()))
    return w.verdict(False)



def job(task):
    return run_job(task, run_rules, run_policy)


if __name__ == "__main__":
    cli(__doc__, job, KINDS, table)
