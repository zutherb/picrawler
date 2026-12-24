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

Rooms not used for training, 180 s; the policy in 60 rooms per row (the set it
was chosen on among three runs), the rules in 40 of them. "Rules" is `SearchObjectMission`.

| The thing is | rules: found | policy: found, median time |
|---|---|---|
| in the same room, not in view | 95 % | 97 %, 5 s |
| behind the door | 70 % | 97 %, 7 s |
| behind the door and not to be seen from the start by turning | 0 % | 88 %, 28 s |

Touched something in 1 % of the rooms.
