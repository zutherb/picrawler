# Search policy: find something out of view

Behind the robot, behind furniture or in the other room: walk until the camera
has it in three pictures running. It never sees a map; it knows where it was
in the last minute. Contract, network and tools of [goto](../goto/README.md).
With the policy gait `services/agent/pilot.py` drives `search_object` with it.
Not yet tried on the robot.

```bash
python -m learned_locomotion.goto.train --task search --timesteps 14000000 --seed 3 --out runs     # ~25 minutes, 2 cores
python -m learned_locomotion.search.evaluate --policy learned_locomotion/policies/search.npz --gait gait_policy_ppo.zip --seed 300000
python -m learned_locomotion.follow.record --task search --policy learned_locomotion/policies/search.npz --gait gait_policy_ppo.zip --rooms hidden:300001
```

## Result, 2026-12-24

180 rooms used neither for training nor for choosing among three runs, 180 s,
walked with gait v4. "Rules" is `SearchObjectMission`.

| The thing is (60 rooms each) | rules: found, median time | policy: found, median time |
|---|---|---|
| in the same room, not in view | 100 %, 12 s | 100 %, 5 s |
| behind the door | 48 %, 8 s | 88 %, 8 s |
| behind the door and not to be seen from the start by turning | 0 % | 77 %, 31 s |

It touched nothing. With one sensor missing (25 rooms per row), the last row:
without IMU 80 %, without floor columns 84 %, without ultrasonic 56 % (slow,
forward is capped).

- Two rooms and one door. A whole flat is not in here.
- The camera never takes one thing for another.
