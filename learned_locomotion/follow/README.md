# Follow policy: stay with a person ("folge mir", milestone M6)

Keeps about 60 cm from a person who walks and stops, waits, starts again and
looks for them when they are out of view. Contract, network and tools of
[goto](../goto/README.md). Simulation only: **no service loads it.**

```bash
python -m learned_locomotion.goto.train --task follow --timesteps 10000000 --seed 1 --out runs     # ~7 minutes, 2 cores
python -m learned_locomotion.follow.evaluate --policy learned_locomotion/policies/follow.npz --gait gait_policy_ppo.zip --seed 300000
python -m learned_locomotion.follow.record --task follow --policy learned_locomotion/policies/follow.npz --gait gait_policy_ppo.zip --rooms hidden:300038
```

## Result, 2026-12-24

Two minutes each in 300 rooms not used for training or selection. "With the
person": at most 1 m away and facing them within 45 degrees, share of the time.
"Rules" is `FollowMission(stay=True)` under `MissionRunner`.

| Rooms (100 each) | rules: with person, touched, gave up | policy: with person, touched |
|---|---|---|
| person strolls (3-12 cm/s) | 60 %, 3 %, 10 % | 93 %, 14 % |
| walks fast (30-80 cm/s) between stops | 50 %, 3 %, 19 % | 80 %, 7 % |
| the same with furniture | 44 %, 8 %, 38 % | 77 %, 22 % |
| all | 52 %, 5 %, 22 % | 83 %, 14 % |

With one sensor missing, 75 rooms each: without IMU 84 % (rules 48 %), without
ultrasonic 66 % (38 %), without floor columns 84 % (51 %).

- **It touches something more often than the rules** (14 % against 5 %).
  Lower this before a first run on the robot.
- The robot walks 8 cm/s, a person ten times that: it catches up while they
  stand, and only in the same room.
- The person is one cylinder that never walks into the robot. No second
  person, no mix-ups, no legs.
