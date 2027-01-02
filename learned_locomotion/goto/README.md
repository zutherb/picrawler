# Go-to policy: walk to an object and stop in front of it

The layer between "which object" (agent) and "how to walk" (gait policy):
every 0.2 s a small network turns the reports of the vision service, the
ultrasonic sensor and the IMU into a forward speed and a turn rate.
[route](../route/README.md), [follow](../follow/README.md) and [roam](../roam/README.md)
use the same contract, network and tools, so do [search](../search/README.md) and [unstick](../unstick/README.md).
With the policy gait `services/agent/pilot.py` runs them in the missions. First run on the robot: 2027-01-02, below.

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

## On the robot, 2027-01-02: 35 s backward

First "komm her": the robot walked backward nearly all the time (the gait's mean command was -0.83), saw the person for 8 of 35 s
and ended the mission because of the battery. The messages were not recorded. Fed by hand, `goto.npz` backs away in a circle
at full rate while nobody is in view and anything is reported nearer than about 85 cm, by the echo or by the depth columns;
with columns at 35 cm all around it does so even with the person in view. That is the likely cause, not a proven one.

Since then `come_here` in `pilot.py` turns once around on the spot while nobody is in view, gets no depth columns, steers
by `Pilot.steady` like `follow` and never walks backward except to get free. MuJoCo, 72 runs each (depth grid, without, wrong):

| | before: arrived, touched something | after |
|---|---|---|
| home with four rooms | 81 %, 10 % | 83 %, 17 % |
| random flats | 75 %, 4 % | 82 %, 4 % |

The differences are within chance; the simulation never showed the long walk backward.

Second run, the same afternoon, recorded: it still began by backing away, for 14 s. It had been sitting, standing up takes 5 s,
and neither echo nor IMU change meanwhile, so it believed it was stuck and the unstick policy took over. Likely part of the first
run too. Time spent standing up no longer counts (`STAND_UP_S`, `state/drive`), and a person lost is looked for on the spot,
toward the side they were seen last. Third and fourth run with that, from sitting, person ahead and behind: straight there in 19 s
and, after turning round, in 33 s. The other
policies with this contract (route, roam, search) may back away the same way.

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
