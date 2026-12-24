# Search policy: find something out of view

Behind the robot, behind furniture or in the other room: walk until the camera
has it in three pictures running. It never sees a map; it knows where it was
in the last minute. Contract, network and tools of [goto](../goto/README.md).
With the policy gait `services/agent/pilot.py` drives `search_object` with it.
Not yet tried on the robot.

```bash
python -m learned_locomotion.goto.train --task search --timesteps 14000000 --seed 2 --out runs     # ~25 minutes, 2 cores
python -m learned_locomotion.search.evaluate --policy learned_locomotion/policies/search.npz --gait gait_policy_ppo.zip --seed 300000
python -m learned_locomotion.follow.record --task search --policy learned_locomotion/policies/search.npz --gait gait_policy_ppo.zip --rooms hidden:300001
```

## First result, 2026-12-24

40 rooms each, not used for training, 180 s. "Rules" is `SearchObjectMission`.
This policy was trained before the third kind of room existed; a new one is in training.

| The thing is | rules: found | policy: found |
|---|---|---|
| in the same room, not in view | 95 % | 100 % |
| behind the door | 70 % | 88 % |
| behind the door and not to be seen from the start by turning | 0 % | 65 % |
