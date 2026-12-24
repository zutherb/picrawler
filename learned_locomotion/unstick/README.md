# Unstick policy: get free again

Wedged in a corner, between furniture, or at something low that no sensor
sees: walk half a metre away to where the way ahead is free. The "target" of
the contract is the place where it got stuck, carried along by dead reckoning.
Contract, network and tools of [goto](../goto/README.md).

`services/agent/pilot.py` hands the wheel to it when a driven mission wants to
move for 4 s and neither the echo nor the IMU noticed anything, for at most
40 s, then the mission goes on. Not yet tried on the robot.

```bash
python -m learned_locomotion.goto.train --task unstick --timesteps 5000000 --seed 1 --out runs     # ~7 minutes, 2 cores
python -m learned_locomotion.unstick.evaluate --policy learned_locomotion/policies/unstick.npz --gait gait_policy_ppo.zip --seed 300000
python -m learned_locomotion.follow.record --task unstick --policy learned_locomotion/policies/unstick.npz --gait gait_policy_ppo.zip --rooms hidden:300001
```

## Result, 2026-12-24

300 rooms not used for training, 60 s. "Rules" is `PatrolMission`, today's
only way of turning away from things.

| Stuck (100 each) | rules: free, touched | policy: free, touched, median time |
|---|---|---|
| in a corner | 0 %, 57 % | 99 %, 7 %, 9 s |
| between furniture | 32 %, 82 % | 100 %, 13 %, 9 s |
| at something no sensor sees | 4 %, 100 % | 100 %, 6 %, 9 s |

With the IMU, the ultrasonic or the floor columns missing: 100 % each (75 rooms).

- Things are cylinders and walls. A cable around a leg or a robot lying on
  its belly is not in here.
- Noticing that it is stuck is a rule in `pilot.py`, tested with simulated
  messages only.
