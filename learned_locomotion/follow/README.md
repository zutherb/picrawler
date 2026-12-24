# Follow policy: stay with a person ("folge mir", milestone M6)

Keeps about 60 cm from a person who walks and stops, waits, starts again and
looks for them when they are out of view. Contract, network and tools of
[goto](../goto/README.md). With the policy gait `services/agent/pilot.py` drives the mission "folge mir" with it.
Not yet tried on the robot.

```bash
python -m learned_locomotion.goto.train --task follow --timesteps 10000000 --seed 2 --out runs     # ~7 minutes, 2 cores
python -m learned_locomotion.follow.evaluate --policy learned_locomotion/policies/follow.npz --gait gait_policy_ppo.zip --seed 300000
python -m learned_locomotion.follow.record --task follow --policy learned_locomotion/policies/follow.npz --gait gait_policy_ppo.zip --rooms hidden:300038
```

## Result, 2026-12-24

Two minutes each in 240 rooms not used for training or selection. "With the
person": at most 1 m away and facing them within 45 degrees, share of the time.
"Rules" is `FollowMission(stay=True)` under `MissionRunner`.

| Rooms (60 each) | rules: with person, touched, gave up | policy: with person, touched |
|---|---|---|
| person strolls (3-12 cm/s) | 62 %, 2 %, 15 % | 91 %, 3 % |
| walks fast (30-80 cm/s) between stops | 47 %, 7 %, 27 % | 80 %, 3 % |
| the same with furniture | 41 %, 15 %, 38 % | 75 %, 8 % |
| out of view at first | 29 %, 10 %, 58 % | 72 %, 3 % |
| all | 45 %, 8 %, 35 % | 80 %, 5 % |

The policy before this one (31 inputs, no memory of its own way, less distance
to furniture) was as often with the person, but touched something in 16 %.

- The robot walks 8 cm/s, a person ten times that: it catches up while they
  stand, and only in the same room.
- The person is one cylinder that never walks into the robot. No second
  person, no mix-ups, no legs.
