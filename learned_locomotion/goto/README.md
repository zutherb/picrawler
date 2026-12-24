# Go-to policy: walk to an object and stop in front of it

The layer between "which object" (agent) and "how to walk" (gait policy):
every 0.2 s a small network turns the reports of the vision service, the
ultrasonic sensor and the IMU into a forward speed and a turn rate.
[route](../route/README.md), [follow](../follow/README.md) and [roam](../roam/README.md)
use the same contract, network and tools, so do [search](../search/README.md) and [unstick](../unstick/README.md).
With the policy gait `services/agent/pilot.py` runs them in the missions. **Not yet tried on the robot.**

| File | What it does |
|---|---|
| `contract.py` | observation (43, the first 31 for goto.npz and route.npz), action (2), short memory, "arrived", the network in plain numpy |
| `world.py` | random rooms and the simulated sensor reports, errors included; no pixels are rendered |
| `env.py` | fast training environment, 256 rooms at once, walking as measured by `calibrate.py` |
| `train.py` | PPO for this and the policies built on it, 64-64-2, writes the actor as npz |
| `evaluate.py` | PyBullet with the real gait policy, against `FollowMission` under `MissionRunner` |
| `record.py` | the same as videos, side by side |

```bash
python -m learned_locomotion.goto.train --timesteps 10000000 --seed 1 --out runs        # ~9 minutes, 2 cores
python -m learned_locomotion.goto.evaluate --policy learned_locomotion/policies/goto.npz --gait gait_policy_ppo.zip --seed 300000
```

## Result, 2026-12-24

300 rooms neither used for training nor for choosing among the three training
runs, target 1.6 m away (median), 120 s limit. Success: says it arrived, and
the target is at most 60 cm away within 30 degrees.

| Rooms (100 each) | rules: success, median time | policy: success, median time | policy touched something |
|---|---|---|---|
| target in front, way free | 98 %, 49 s | 100 %, 14 s | 0 % |
| target out of view at first | 66 %, 57 s | 99 %, 21 s | 5 % |
| obstacle on the straight line | 2 %, 72 s | 89 %, 29 s | 8 % |
| all | 55 %, 53 s | 96 %, 21 s | 4 % |

With one sensor missing, 75 rooms each:

| Missing | rules: success | policy: success | policy, obstacle on the line (25 rooms) |
|---|---|---|---|
| IMU | 56 % | 96 % | 88 % |
| ultrasonic | 7 % | 91 %, three times as slow (forward is capped) | 72 % |
| floor columns | 52 % | 80 % | 40 % |

Ultrasonic echoes are remembered like the floor columns (`Tracker.heard`).
Before that, the obstacle rows without floor columns were at 15 % at best
(20 rooms of the selection set).

What the numbers do not say:
- The rules have no detour at all, so the third row compares with "cannot".
- They stop to look before every step. A better rule set would be faster too.
- The sensor errors are assumptions, not measured on the robot. Obstacles
  are cylinders, nothing moves, the target is never confused with another
  object.
- The gait policy itself has not walked on the real robot yet.

## Tried and not kept

Training again with the trail of own positions (43 inputs) and more distance to
things touched less (1 % instead of 4 %) but arrived less often (93 % instead of
97 %, 180 rooms). The same for route (84 % instead of 98 %). Both keep the older policy.

## Before its first real walk

- the gait policy on its own, with the remote control, on a free floor
- then record what the sensors report and compare it with `world.py`
- the body's obstacle interlock, stop and watchdog stay in front of it
