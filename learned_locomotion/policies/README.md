# Deployed gait policies

`gait_policy_int8.tflite` is what the body service runs when the gait is
"policy" (`services/body/walker.py`, switched in the web UI). It must match
the data contract in `learned_locomotion/common.py` (40 inputs, 12 outputs); the body
refuses a model with other shapes and stays classic.

Published (public, GPL-3.0): https://huggingface.co/zutherb/picrawler-policies, tag `v1` =
gait v9 and the six policies of 2026-12-24, tag `v2` = the same with the `route.npz` of 2027-01-02. `../huggingface/` holds its model card, a
standalone example and `collect.sh`, which gathers the files. The robot keeps using the
files here; after a new training run, update the card and upload again with a new tag.

Current model: v9, see the end. Before it v8 (2026-12-28) and v7 (2026-12-25). Before it v6, 2026-12-24, trained on servos that give way under load
(`sim_env.STIFFNESS_NM_RAD`), with the feet lifted 25 instead of 18 mm
(`common.LIFT_MM`: model and constant belong together) and servo power taken
off the reward (`--energy-cost 0.15`). 10 M steps from scratch, then 12 M more.
v4 had learned on servos as stiff as Bullet's and hardly moved on the robot
(0.3 cm/s). In the simulation with soft servos, 100 walks each for v6, 60 for
v4 (`evaluate_gait.py`):

| Ground | v4: falls, way made, heading error, servos | v6 |
|---|---|---|
| flat | 12 %, 63 %, 22 deg, 4.1 W | 0 %, 82 %, 18 deg, 2.8 W |
| uneven | 13 %, 55 %, 22 deg, 4.1 W | 1 %, 80 %, 18 deg, 2.9 W |
| sills | 12 %, 39 %, 26 deg, 4.2 W | 3 %, 76 %, 22 deg, 2.9 W |
| flat, without sensors | 0 %, 32 %, 34 deg, 3.6 W | 1 %, 62 %, 35 deg, 3.5 W |

The policies above the gait, unchanged, without the IMU, 48 rooms each (follow
64), success with v4 and v6: goto 75 and 98 %, route 79 and 94 %, search 83 and
83 %, unstick 58 and 88 %; follow keeps the person 61 and 75 % of the time but
falls in 14 and 17 % of the runs. Weak: turning on the spot (12 deg/s at
0.7 Nm/rad, v4 10).

First run on the robot (2026-12-25, parquet, gait only, no IMU), positions from
the camera pictures: two walks of 5 steps (2.8 s each) made 10 and 13 cm, 4 cm/s
(v4 0.3, classic 1.8), and turned 13 and 8 deg to the left. Turning on the
spot not measured yet.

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

## The bare step beats gait v6 (2026-12-25)

The user saw that gait v6 still does not move as well as the classic one. On
the same simulated robots (soft servos, 24 each) v6 lifts its feet by 2 mm
when turning on the spot and drags them for 78 % of their way; the classic
gait lifts 14 mm and drags 22 %. The network had learned to cancel the lift.
The same step with the network's output set to 0, 12 robots per case:

| | forward cm/s, flat / rough | turn deg/s, flat / rough | falls on rough floor, 5 commands |
|---|---|---|---|
| gait v6 | 6.8 / 4.8 | 21 / 17 | 12 of 60 |
| bare step, 20 mm | 8.2 / 6.3 | 29 / 27 | 0 of 60 |
| **bare step, 30 mm** (gait "trot") | 11.6 / 9.4 | 45 / 43 | 0 of 60 |
| bare step, 40 mm | 14.4 / 11.7 | 60 / 56 | 0 of 60 |

"trot" is this step, selectable next to "classic" and "policy".

## Gait v7 (2026-12-25)

Trained from scratch around the 30 mm step, starting with little noise, with a
cost for dragging feet (`DRAG_COST`), 10 million steps, energy cost 0.05, seed
202. Against the bare step, 12 robots per command and floor (6 commands):

| | bare step | gait v7 |
|---|---|---|
| forward, flat / rough / sills, cm/s | 10.4 / 9.4 / 6.1 | 10.3 / 10.0 / 8.0 |
| turn, flat, deg/s | 43 | 36-38 |
| servo power forward / turn, W | 4.6 / 4.0 | 3.3 / 3.2 |
| feet dragged, forward | 59 % | 38 % |
| falls | 0 of 216 | 0 of 216 |

Missions without IMU, v6 -> v7 (36 rooms, follow 48; small samples): goto 89 ->
92 %, search 72 -> 69 % (falls 17 -> 8 %), unstick 72 -> 89 %, follow with the
person 74 -> 81 % (falls 23 -> 8 %, but it touched something in 10 % of the runs, v6 never).
Strides of 40 mm fell on door sills. Not yet tried on the robot.

Weaker servos (2026-12-25): the simulation had used the SF006PRO's torque, the
robot has SF006FM (at least 0.13 Nm) and one EMAX ES08MA II (left front femur). Four
runs of 10 M steps with 0.12-0.35 Nm (on from v7, from scratch, weaker still,
more weight on power) brought nothing clearly better, so v7 stays. Falls on
flat ground, 60 walks each, no sensors, the ES08MA II in its place:

| Servo torque | bare step | v7 | the four runs |
|---|---|---|---|
| 0.13 Nm | 58 % | 45 % | 40-50 % |
| 0.16 Nm | 13 % | 3 % | 2-5 % |
| 0.22 Nm | 3 % | 0 % | 0 % |

## Gait v8 (2026-12-28)

On the robot v7's body hung low and looked worse than the classic gait. v8 stands
at 60 instead of 50 mm, lifts its feet 35 instead of 25 mm (`common.py`: v7 does not fit
these values any more) and pays for a sagging body (`SAG_COST`) and for creeping
sideways (`DRIFT_COST`). 8 million steps from scratch with the first cost, then 5
million with both (`--reset-std 0.2`), energy cost 0.05, sills up to 16 mm. Going on from v7
without exploring again changed nothing.

60 walks each, sensors as on the robot now (ultrasonic, no IMU):

| | v7 | v8 |
|---|---|---|
| body below the stance, forward / backward / turning, mm | 12.6 / 15.0 / 14.5 | 5.8 / 5.2 / 7.1 |
| more than 15 mm below, forward | 26 % | 5 % |
| way made, flat / rough / sills | 87 / 87 / 68 % | 87 / 83 / 67 % |
| falls, flat / rough / sills | 3 / 3 / 5 % | 0 / 2 / 0 % |
| servo power forward / turning, W | 3.1 / 3.0 | 3.3 / 3.8 |

Missions in random flats (`mujoco_policies.py --flats --ways robot`), done, v7 -> v8: goto 92 -> 92 %,
search 75 -> 75 %, search_home 93 -> 93 %, route 71 -> 71 %, unstick 92 -> 92 %, roam 2.3 -> 2.5 m2,
follow 64 -> 57 % (96 runs, within chance). The policies above the gait were not trained again.

A 14 mm edge is still too high for it: that is what the gait "climb" is for.

On the robot, 2026-12-29 (filmed, speed 60, no IMU, measured on the parquet, about 10 % uncertain): turning
works both ways and it no longer stops between steps since manual control sends one drive (`cmd/drive`).

| forward | classic | v8, single steps | v8, one drive |
|---|---|---|---|
| way | 7.7 cm in 3.6 s | 7.7 cm in 3.3 s | 17.9 cm in 2.9 s |
| standing still meanwhile | 65 % | 20 % | 0 % |
| turned to the right | 9 deg | 2 deg | 21 deg |

It also slides 9 cm to the right, and backward it hardly moves. In simulation it goes straight; a dead hip
or a knee 30 degrees off at the right rear leg gave 16-18 degrees to the right. That leg had never been calibrated then.

Later the same day, after the hip horn of the right rear leg was put back in place (it sat about 35-50 degrees off
in between) and the hip offset of the left rear leg was corrected, v8 walked forward three times for 3 s:
12, 14 and 14 cm by the ultrasonic sensor, about 10 degrees to the left over all three runs together (uneven,
+-3 degrees each) and 1-4 cm to the left in each. So the strong curve to the right is gone; it is also
shorter than the 17.9 cm above (measured differently, and the battery was low: down to 6.75 V).

## Gait v9 (2026-12-29)

Made for the servos and the battery. The user suspects that v8's jerky movement wore out servos that had walked
three years with the classic gait; that is not proven. v9 steps at 0.8 instead of 2 Hz with strides of
40 mm and 25 mm lift, the foot offsets are low-passed much more (`common.SMOOTH` 0.2 instead of 0.7) and the command
changes by at most 0.04 per control step (`common.ramp`): with v8 one false ultrasonic echo shortened the stride
at once, which made the highest speed peaks. Servo wear costs reward (`sim_env.WEAR_COST`: speed, acceleration, peaks).

8 million steps from scratch (`trot08`: `--energy-cost 0.10 --seed 9`, sag cost 1 from 8 mm on, command not ramped yet), then 6 million
with the ramp and `SAG_COST` 4 from 4 mm on (`--start-from ... --reset-std 0.15`). Simulation, sensors as on
the robot (ultrasonic, no IMU), flat ground forward unless noted. v8 without the ramp, 14 walks; classic at speed 60, 10 walks; v9 60 walks:

| | classic | v8 | v9 |
|---|---|---|---|
| speed, cm/s | 1.5 | 9.3 | 5.9 |
| turning, deg/s | 11 | 39 | 22 |
| servo power, W | 2.0 | 3.5 | 2.2 |
| energy per metre with 8 W (assumed) for the Pi, J | 654 | 124 | 171 |
| thigh / knee, mean deg/s | 21 / 19 | 178 / - | 49 / 49 |
| fastest servo command, deg/s | 159 | 1223 | 205 |
| servo acceleration, rms deg/s2 | 530 | 5900 | 860 |
| body below the stance, mm | 5.9 | - | 4.2 |
| falls, flat / rough / sills | 0 / 0 / 0 % | 7 % / - / - | 0 / 2 / 0 % |

The same step without the network (gait "trot") goes 6.8 cm/s, but takes 2.9 W, sags 10 mm and falls in 5 / 5 / 8 %.
Tried and not taken: lifting one leg after the other (0.5-0.8 Hz, three feet always down) needs the least power (1.7 W) and sags 2 mm,
but goes 4.2 cm/s, 2.6 backward and turns 13 deg/s; trots at 1.0 and 1.2 Hz need more power.

One "step" of cmd/action is now half a gait cycle (0.62 s, about 4 cm), so that it stays as long as a classic one.

Missions in random flats (`mujoco_policies.py --flats --ways robot`, 72 runs each), v8 -> v9:

| | done | touched things |
|---|---|---|
| goto | 93 -> 85 % (14 -> 24 s) | 1 -> 7 % |
| search | 82 -> 76 % | 6 -> 17 % |
| search_home | 92 -> 86 % | 4 -> 22 % |
| route | 78 -> 76 % (34 -> 46 s) | 8 -> 12 % |
| unstick | 93 -> 94 % | 12 -> 14 % |
| follow | 64 -> 51 % | 43 -> 51 % |
| roam | 2.8 -> 2.2 m2 | 15 -> 8 % |

In MuJoCo v9 is slower than in PyBullet: 5.0 cm/s, 16 deg/s. First unstick fell to 28 % and route to 38 %: at half speed backward
the feet only dragged (now `services/body/drive.py` `BACKWARD`), and the map counted on 6.9 cm/s (now 5.0, `DRIVE_CM_S`, `VX_GAIN`; to be
measured on the robot). The policies above the gait were not trained again; that is the next step if v9 stays.

On the robot, 2026-12-30: walked about 4.5 minutes, nothing measured. Then the front right leg gave way
(thigh servo, channel 10). The robot also switches off at times, with the classic gait and while sitting
too; the cause is open.
