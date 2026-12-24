# Roam policy: walk around without a goal or a map (patrol)

New floor is the reward. Contract, network and tools of [goto](../goto/README.md).
Simulation only: **no service loads it.**

```bash
python -m learned_locomotion.goto.train --task roam --timesteps 10000000 --seed 0 --out runs     # ~9 minutes, 2 cores
python -m learned_locomotion.roam.evaluate --policy learned_locomotion/policies/roam.npz --gait gait_policy_ppo.zip --seed 300000
python -m learned_locomotion.follow.record --task roam --policy learned_locomotion/policies/roam.npz --gait gait_policy_ppo.zip --rooms home:300012
```

## Result, 2026-12-24

Two minutes each in 300 rooms not used for training or selection. "Rules" is
`PatrolMission` under `MissionRunner`, without its limit of 12 legs.

| Rooms (100 each) | rules: floor visited, touched | policy: floor visited, touched |
|---|---|---|
| empty | 0.8 m2, 27 % | 3.1 m2, 0 % |
| furnished | 0.8 m2, 39 % | 2.6 m2, 8 % |
| two rooms and a door | 0.7 m2, 36 % | 2.0 m2, 3 % |
| all | 0.7 m2, 34 % | 2.6 m2, 4 % |

With one sensor missing, 75 rooms each: without IMU 2.4 m2, without floor
columns 2.2 m2 (13 % touched), without ultrasonic only 0.9 m2, because
forward is capped at 30 %. The patrol mission ends after 3 s without it.

- It remembers obstacles for 8 s and no places, so it can walk in circles
  (home:300070). With a map, `explore_room` and the route policy are better.
