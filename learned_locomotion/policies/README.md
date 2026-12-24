# Deployed gait policies

`gait_policy_int8.tflite` is what the body service runs when the gait is
"policy" (`services/body/walker.py`, switched in the web UI). It must match
the data contract in `learned_locomotion/common.py` (40 inputs, 12 outputs); the body
refuses a model with other shapes and stays classic.

Current model: v4, 2026-12-24. v3 trained on for 12 M steps on flat floor,
uneven ground (2-6 mm) and sills (4-12 mm), with slippery floors, weak servos
(low battery) and the weighed 680 g. 100 walks each (`evaluate_gait.py`), no falls:

| Ground | v3: way made, heading error | v4: way made, heading error |
|---|---|---|
| flat | 95 %, 24 deg | 99 %, 12 deg |
| uneven | 83 %, 23 deg | 97 %, 9 deg |
| sills | 81 %, 20 deg | 89 %, 13 deg |
| the three without sensors | 106 / 83 / 94 %, 10-11 deg | 95 / 85 / 88 %, 8-9 deg |

Training from scratch on the same floors (16 M steps) walked in curves (about
50 deg off) and was dropped. Not yet run on the robot.

Replace it with the `gait_policy_int8.tflite` of a newer training run and
note its numbers here.

The six policies above the gait turn sensor reports into speed and turn rate
(`learned_locomotion/goto/contract.py`). They also work with the IMU, the
ultrasonic or the floor columns missing, only worse; the numbers are in each
README. `services/agent/pilot.py` runs them while the gait is "policy".

| File | Task |
|---|---|
| `goto.npz` | [walk to an object](../goto/README.md) |
| `route.npz` | [follow the map's way points to a room](../route/README.md) |
| `follow.npz` | [stay with a person](../follow/README.md) |
| `roam.npz` | [walk around without a goal](../roam/README.md) |
| `search.npz` | [find something out of view](../search/README.md) |
| `unstick.npz` | [get free when stuck](../unstick/README.md) |
