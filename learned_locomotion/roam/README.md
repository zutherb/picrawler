# Roam policy: walk around without a goal or a map (patrol)

New floor is the reward. Contract, network and tools of [goto](../goto/README.md).
With the policy gait `services/agent/pilot.py` drives `patrol` with it.
Not yet tried on the robot.

```bash
python -m learned_locomotion.goto.train --task roam --timesteps 10000000 --seed 1 --out runs     # ~9 minutes, 2 cores
python -m learned_locomotion.roam.evaluate --policy learned_locomotion/policies/roam.npz --gait gait_policy_ppo.zip --seed 300000
python -m learned_locomotion.follow.record --task roam --policy learned_locomotion/policies/roam.npz --gait gait_policy_ppo.zip --rooms home:300012
```

## Result, 2026-12-24

Two minutes each in 180 rooms not used for training or selection. "Rules" is
`PatrolMission` under `MissionRunner`, without its limit of 12 legs; its
numbers are from the 300 rooms of the first evaluation.

| Rooms (60 each) | rules: floor visited, touched | policy: floor visited, touched |
|---|---|---|
| empty | 0.8 m2, 27 % | 3.2 m2, 0 % |
| furnished | 0.8 m2, 39 % | 2.9 m2, 15 % |
| two rooms and a door | 0.7 m2, 36 % | 2.3 m2, 5 % |
| all | 0.7 m2, 34 % | 2.8 m2, 7 % |

With one sensor missing, 75 rooms each: without IMU 2.2 m2, without floor
columns 2.9 m2 (17 % touched), without ultrasonic only 1.2 m2, because
forward is capped at 30 %. The patrol mission ends after 3 s without it.

- It remembers obstacles for 8 s and its own way for a minute. With a map, `explore_room` and the route policy are better.
