# Go-to policy: walk to an object and stop in front of it

The layer between "which object" (agent) and "how to walk" (gait policy):
every 0.2 s a small network turns the reports of the vision service, the
ultrasonic sensor and the IMU into a forward speed and a turn rate.
Simulation only so far: **not on the robot, not connected to the services.**

| File | What it does |
|---|---|
| `contract.py` | observation (30), action (2), short memory, "arrived", the network in plain numpy |
| `world.py` | random rooms and the simulated sensor reports, errors included; no pixels are rendered |
| `env.py` | fast training environment, 256 rooms at once, walking as measured by `calibrate.py` |
| `train.py` | PPO, 30-64-64-2, writes the actor as npz |
| `evaluate.py` | PyBullet with the real gait policy, against `FollowMission` under `MissionRunner` |
| `record.py` | the same as videos, side by side |

```bash
python -m learned_locomotion.goto.train --timesteps 10000000 --seed 2 --out runs        # ~7 minutes, 4 cores
python -m learned_locomotion.goto.evaluate --policy learned_locomotion/policies/goto.npz --gait gait_policy_ppo.zip --seed 300000
```

## Result, 2026-12-23

300 rooms neither used for training nor for choosing among the four training
runs, target 1.6 m away (median), 120 s limit. Success: says it arrived, and
the target is at most 60 cm away within 30 degrees.

| Rooms (100 each) | rules: success, median time | policy: success, median time | policy touched something |
|---|---|---|---|
| target in front, way free | 98 %, 49 s | 100 %, 15 s | 0 % |
| target out of view at first | 66 %, 57 s | 99 %, 20 s | 3 % |
| obstacle on the straight line | 2 %, 72 s | 93 %, 30 s | 15 % |
| all | 55 %, 53 s | 97 %, 20 s | 6 % |

An earlier set of 300 rooms: rules 54 %, rules at full speed 57 %, policy 95 %
with 3 % wrong arrivals. Those came from the echo of an obstacle beside the
line of sight; `arrived` ignores such echoes since, the network is the same.

What the numbers do not say:
- The rules have no detour at all, so the third row compares with "cannot".
- They stop to look before every step. A better rule set would be faster too.
- The sensor errors are assumptions, not measured on the robot. Obstacles
  are cylinders, nothing moves, the target is never confused with another
  object, all sensors work.
- The gait policy itself has not walked on the real robot yet.
- 15 % contact next to obstacles is too much for a first run without someone
  beside it.

## Before it can walk for real

- a command for speed and turn rate from the agent through the arbiter to the
  body; today only whole steps exist (`cmd/action`)
- the body's 15 cm interlock, stop and watchdog stay in front of it
- record what the sensors report on real walks and compare it with `world.py`
