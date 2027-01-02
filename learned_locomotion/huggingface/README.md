---
license: gpl-3.0
library_name: litert
pipeline_tag: reinforcement-learning
tags: [robotics, quadruped, locomotion, reinforcement-learning, ppo, sim-to-real, tflite, numpy, raspberry-pi, edge-ai]
---

# PiCrawler policies

Seven small networks that move a four-legged hobby robot (SunFounder PiCrawler,
12 servos, Raspberry Pi): one gait, and six policies above it that decide where
to walk. All were trained with PPO in simulation and run on the Pi's CPU.

**Status, 2027-01-02: nearly all numbers here are from simulation.**
On the real robot the gait (v9) walked 57 cm in 28 s on parquet, 2.0 cm/s, where the
simulation (MuJoCo) makes 4.2 cm/s with the same command: one run, read from a film, about
10 % accurate. `follow` was tried once, for 28 s: it kept the person in view but swung left
and right (see Limits). The other five have not been tried on the real robot. The robot
also has an unsolved fault: it sometimes switches off, with the classic gait too and even while sitting.

- Project (robot code, training, evaluation): https://github.com/zutherb/picrawler,
  the training lives in [`learned_locomotion`](https://github.com/zutherb/picrawler/tree/master/learned_locomotion)
- Voice commands of the same robot:
  [picrawler-functiongemma](https://huggingface.co/zutherb/picrawler-functiongemma),
  [picrawler-intent](https://huggingface.co/zutherb/picrawler-intent)

## Files

| File | Task | Network |
|---|---|---|
| `gait_policy_int8.tflite` | walk and turn at a commanded speed (v9), 50 Hz | 40 -> 12, int8 |
| `goto.npz` | walk to an object the camera sees | 31 -> 64 -> 64 -> 2 |
| `route.npz` | follow a map's way points to a room | 43 -> 64 -> 64 -> 2 |
| `follow.npz` | stay with a person | 43 -> 64 -> 64 -> 2 |
| `roam.npz` | walk around without a goal | 43 -> 64 -> 64 -> 2 |
| `search.npz` | find something out of view | 43 -> 64 -> 64 -> 2 |
| `unstick.npz` | get free when stuck | 43 -> 64 -> 64 -> 2 |

`learned_locomotion/` and `picrawler/` hold unchanged copies of the three project
files that define inputs and outputs. The `.npz` files are plain arrays, no pickled objects.

## Use

```bash
hf download zutherb/picrawler-policies --local-dir picrawler-policies && cd picrawler-policies
pip install numpy ai-edge-litert
python example.py
```

The example needs no robot. It walks the gait for one second and prints the servo
angles, then asks `goto` for a speed and turn rate towards an object it was told about.

**On a real robot:** lift it first so that the legs hang free. The gait fits this
robot's leg lengths, stance (60 mm) and lift (25 mm) only.

## How it works

**Gait.** A fixed trot (0.8 Hz) does the walking. The network adds up to 15 mm per
foot and axis, 50 times a second, from the command, IMU, camera motion, ultrasonic
distance and its last two actions. The sum goes through inverse kinematics to the servos.

**Above the gait.** Every 0.2 s a policy turns sensor reports (bearing and distance
of the target, free distance in 12 sectors, ultrasonic, turn rate) into a forward speed
and a turn rate. No pixels go in: an object detector has to run before it.

Every sensor has an "ok" flag and was missing at times in training, so the
policies also run without an IMU, ultrasonic sensor or camera, only worse.

## Results in simulation

Gait, flat ground, ultrasonic but no IMU. "Classic" is the robot's hand-written gait
(10 walks), v8 the previous network (14 walks), v9 is this one (60 walks):

| | classic | v8 | **v9** |
|---|---|---|---|
| speed, cm/s | 1.5 | 9.3 | 5.9 |
| turning, deg/s | 11 | 39 | 22 |
| servo power (modelled), W | 2.0 | 3.5 | 2.2 |
| fastest servo command, deg/s | 159 | 1223 | 205 |
| falls, flat / rough / door sills | 0 / 0 / 0 % | 7 % / - / - | 0 / 2 / 0 % |

v9 is slower than v8 on purpose: it was trained to move the servos gently. Whether
that makes them last longer is not known.

All policies together with gait v9, in random furnished flats in MuJoCo, 72 runs
each, with the robot's real software around them:

| Policy | done | touched something |
|---|---|---|
| `goto` | 85 % | 7 % |
| `search` | 76 % | 17 % |
| `search`, other rooms with a map | 86 % | 22 % |
| `route` (new, see below) | 73 % | 14 % |
| `unstick` | 94 % | 14 % |
| `follow` | 51 % | 51 % |
| `roam` | 2.2 m2 of new floor | 8 % |

`route` was trained again on 2027-01-02, for the speed of v9 and with the errors of the
camera's depth as measured on the robot. Its row is from 300 flats with those errors; the
network before it (tag `v1`) reached 67 % and touched something in 12 % of the same flats.
The other rows are older, with assumed errors. Those five were trained with an older, faster
gait; with v8 most were a little better (`goto` 93 %, `follow` 64 %).

## Limits

- **Edges:** the gait does not get over a 14 mm edge. The robot climbs with
  hand-written steps, not with a network.
- **`follow` is weak:** it loses the person or touches something in about half of the runs.
  It also turns at full rate until the person is past the middle, so it swings to and fro. The project
  therefore takes only its speed while the person is in view, and steers with a simple rule
  (`Pilot.steady` in `services/agent/pilot.py`).
- In the simulation things are cylinders, boxes and walls: no cables, no pets, no second person.
- These networks are not a safety system. On the robot a separate rule stops it
  in front of obstacles, and "stop" never waits for a network.

## License

GPL-3.0, like the project, which is a fork of SunFounder's PiCrawler library.
