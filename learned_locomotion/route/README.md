# Route policy: along the map's way points to a room

Walks the way points of `map/route` through doors and around things the map
does not know, with the contract, network and tools of [goto](../goto/README.md).
With the policy gait `services/agent/pilot.py` drives `go_to_room` with it.
Not yet tried on the robot.

```bash
python -m learned_locomotion.goto.train --task route --timesteps 15000000 --seed 1 --out runs     # ~22 minutes, 2 cores
python -m learned_locomotion.route.evaluate --policy learned_locomotion/policies/route.npz --gait gait_policy_ppo.zip --seed 300000
python -m learned_locomotion.route.record --policy learned_locomotion/policies/route.npz --gait gait_policy_ppo.zip --rooms new:300005
```

The evaluation runs the mapper's real grid and `explore.route`, for both sides,
at a position that drifts. "Rules" is `GoToRoomMission` under `MissionRunner`.

## Trained again, 2027-01-02

Went on from the policy below for 8 M steps (seed 1, flats in 70 % of the rooms), at the speed of gait v9 and with
the depth columns' errors as measured on the robot (`ColumnErrors` in `goto/world.py`). Chosen from six on
60 flats, then tested in MuJoCo on 300 others (`mujoco_policies --flats --tasks route --only 60 .. 359`):

| | before | now |
|---|---|---|
| arrived | 67 % | 73 % (+7 +- 2.5) |
| touched something | 12 % | 14 % (+2 +- 2) |

On the 60 flats for choosing the old one had reached 55 % with the measured errors instead of 77 % with the assumed
ones; on 300 it is 67 %. Further training did not help by itself: the other five scored lower than the old one (38 to 50 %).

## Result, 2026-12-24

300 homes not used for training or selection. Success: the route says
"arrived" and the goal is really at most 60 cm away.

| Homes (100 each) | rules: success, touched, median time | policy: success, touched, median time |
|---|---|---|
| goal in the same room | 100 %, 7 %, 37 s | 100 %, 0 %, 15 s |
| through a door | 88 %, 52 %, 65 s | 98 %, 15 %, 33 s |
| door and something new in the way | 82 %, 78 %, 82 s | 94 %, 30 %, 50 s |
| all | 90 %, 46 %, 60 s | 97 %, 15 %, 30 s |

With one sensor missing, 75 homes each (success, touched):

| Missing | rules | policy |
|---|---|---|
| IMU | 85 %, 40 % | 95 %, 11 % |
| ultrasonic | 75 %, 20 % | 89 %, 8 % |
| floor columns | 83 %, 37 % | 95 %, 23 % |

- Training with missing sensors costs something when all work: a first version
  with IMU and floor columns always there reached 98 %, 8 % touched, on the same homes.
- Without an IMU the heading error is an assumption (12 % of each turn, pulled
  back by the map within 20 s). The real mapper makes no map without an IMU.
- 6 of the 8 failures are a few centimetres beyond the 60 cm. The other two are
  not: when the way is blocked, `explore.route` reports "arrived" at the nearest
  reachable cell, even behind a wall (home new:300013). Here that is allowed up
  to 2 m from the goal, on the robot up to the room's radius.
