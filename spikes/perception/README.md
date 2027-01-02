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

In the earlier run the IMU reported the nose 7, then 3.5 degrees up, in this one 1: the camera's error was the same, so it is not
the stance. Next: measure again with the new value, then put the errors into the simulator.
