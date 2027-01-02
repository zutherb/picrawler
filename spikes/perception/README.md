# How wrong are the robot's eyes?

The simulator of the policies above the gait (`learned_locomotion/goto/world.py`) invents the errors of the
person detection, the camera's depth grid and the ultrasonic sensor. Here they are measured: things at known places,
10 s each, robot standing still (standing, because the distances rest on the camera's height while standing).

1. Copy `record.py` to the robot's home. Robot on the floor, charger plugged in, `picrawler gait classic`,
   `picrawler drive`, `1` (stand), `q`.
2. In `/opt/picrawler/src`: `sudo env PYTHONPATH=. /opt/picrawler/venv/bin/python ~/record.py --out ~/perception.jsonl`
   and follow it. 7 scenes, about 5 minutes; 1 m of free floor is enough. It only listens; no pictures are kept.
3. `python3 analyse.py perception.jsonl` prints the errors next to the assumed ones.

## Result, 2027-01-02 (classic stance, box 14.5 cm wide)

The camera looks about 6 degrees further up than `tilt_deg` said (-1, now -7). That one number explains nearly everything:

| | true | reported | with -7 (calculated) |
|---|---|---|---|
| box | 30 cm | 21 | 29 |
| box | 50 cm | 26 | 38 |
| box | 70 cm | 34 | 58 |
| piece of furniture, by the echo | 86 cm | 43 | 88 |
| person | 100 cm | 46 | 100 |
| person, earlier run | 100 / 200 cm | 49 / 57 | 118 / 177 |

- Person: found in every picture, bearing within 4 degrees.
- Ultrasonic sensor: 0.6 to 1.2 cm too near at 30 to 70 cm, noise about 1 cm, 1 to 4 % wrong readings. It misses a box 25 cm
  beside the middle at 50 cm.
- The depth grid's distances are straight ahead. The map and the policies took them for the distance along the column's
  bearing, 30 % too near at 45 degrees: now converted in `services/common/depth_check.py`.

In the earlier run the IMU reported the nose 7, then 3.5 degrees up, in this one 1: the camera's error was about the same. Not
explained yet; before the camera is corrected with the IMU, compare the two with the rear feet on something 1 cm high.

## Measured again with -7 on the robot, 2027-01-02

| | true | reported before | reported now |
|---|---|---|---|
| box | 30 cm | 21 | 28 |
| box | 50 cm | 26 | 45 to 48 |
| box | 70 cm | 34 | 62 to 65 |
| box, 25 cm to the left / right | 50 cm | 27 / 43 | 49 / 42 |
| person | 100 cm | 46 | 89 |
| furniture ahead, by the echo | 101 cm | 43 (86) | 105 |

What the simulator gets wrong, compared with this:

- Depth columns on a thing: 2 to 16 % too near and the same in every picture (noise 1 to 4 %), never lost. Assumed: 8 %
  new noise in every picture, no bias, 5 % lost.
- Depth columns beside it: in some scenes 40 to 50 cm where the next scene shows 65 to 110. Assumed: never.
- The real person was found in all 33 pictures at 100 cm. Assumed: 2 to 20 % missed.

Scenes without a person contain some "person" detections at the right edge (-31 to -48 degrees). They come in runs of
several pictures, mostly in the first or last seconds of a scene: most likely the one who measured, walking away from the robot
or back. Not counted as an error. The first two points are in the simulator now (`ColumnErrors` in
`learned_locomotion/goto/world.py`).
