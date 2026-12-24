# Deployed gait policies

`gait_policy_int8.tflite` is what the body service runs when the gait is
"policy" (`services/body/walker.py`, switched in the web UI). It must match
the data contract in `learned_locomotion/common.py` (40 inputs, 12 outputs); the body
refuses a model with other shapes and stays classic.

Current model: v3, 2026-12-22. PPO, 10 M steps, robot model from
`make_urdf.py` (~670 g), SF006 servo limits, sensors dropping out. In
simulation, with the heading hold: forward 7.8 cm/s of 8 (plain CPG 5.8),
backward 4.0 of 4 (CPG 2.2), turn 237 deg of 275 in 8 s (CPG 214), at most
3.6 deg tilt. Not yet run on the robot.

Replace it with the `gait_policy_int8.tflite` of a newer training run and
note its numbers here.

The four policies above the gait turn sensor reports into speed and turn rate
(`learned_locomotion/goto/contract.py`, 31 inputs). They also work with the
IMU, the ultrasonic or the floor columns missing, only worse; the numbers are
in each README. No service loads them yet.

| File | Task |
|---|---|
| `goto.npz` | [walk to an object](../goto/README.md) |
| `route.npz` | [follow the map's way points to a room](../route/README.md) |
| `follow.npz` | [stay with a person](../follow/README.md) |
| `roam.npz` | [walk around without a goal](../roam/README.md) |
