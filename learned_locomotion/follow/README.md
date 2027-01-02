# Follow policy: stay with a person ("folge mir", milestone M6)

Keeps about 60 cm from a person who walks and stops, waits, starts again and
looks for them when they are out of view. Contract, network and tools of
[goto](../goto/README.md). With the policy gait `services/agent/pilot.py` drives the mission "folge mir" with it.
First run on the robot: 2027-01-02, below.

```bash
python -m learned_locomotion.goto.train --task follow --timesteps 10000000 --seed 2 --out runs     # ~7 minutes, 2 cores
python -m learned_locomotion.follow.evaluate --policy learned_locomotion/policies/follow.npz --gait gait_policy_ppo.zip --seed 300000
python -m learned_locomotion.follow.record --task follow --policy learned_locomotion/policies/follow.npz --gait gait_policy_ppo.zip --rooms hidden:300038
```

## On the robot, 2027-01-02, and steering without the policy

"Folge mir" on parquet, gait v9, the person walking away slowly; after 28 s the robot lost its supply. The person was
found in 53 of 54 pictures. But the heading swung to and fro, 24 changes of direction a minute: the policy turned at
full rate until the person was past the middle. Replaying the recorded messages through `pilot.py` gives the same
commands (correlation 0.96), and MuJoCo had shown the same all along, only nobody had measured it (`turns_min` in
`mujoco_policies.py` does now). Also measured and now simulated: two detections a second instead of seven while the
pose network runs, gaps up to 2 s, and 1.6 degrees of rocking in the distance from the box's lower edge (60 to 290 cm
for a person at about 1 m).

So while the person is in view, `Pilot.steady` sets the turn: toward the person, the softer the nearer to the middle,
pushed off furniture by the depth columns. The policy still sets the speed, and turns when nobody is in view. In
MuJoCo, 240 random flats, the same ones for both:

| | policy turns | `Pilot.steady` |
|---|---|---|
| with the person | 51 % of the time | 57 % (+5 +- 1) |
| changes of direction a minute (120 flats) | 18 | 5 |
| runs touching furniture | 49 % | 55 % (+7 +- 3) |
| runs touching the person (120 flats) | 0 % | 3 % |

Not yet tried on the robot. The swinging had moved the ultrasonic echo over the furniture at the sides; that is
probably why it touched less. Training again with the measured errors (six policies) was no clear gain.

## Around a corner, 2027-01-02

74 s with `steady` and gait v10: the person went round a corner, the robot searched to the wrong side and had them in view again after
19 s. Then it stood for half a minute with the person in view at 0.8 to 1.3 m: something 44 cm ahead gave the echo that
`steady` took for the person. Now, when the camera sees them clearly behind the echo for 2 s, the route policy walks there
(`go_around` in `pilot.py`). In MuJoCo (96 runs) this changed nothing that stands out from chance: 71 % of the runs good instead of 70,
furniture touched in 56 % instead of 47. Not yet tried on the robot.

## Result, 2026-12-24

Two minutes each in 240 rooms not used for training or selection. "With the
person": at most 1 m away and facing them within 45 degrees, share of the time.
"Rules" is `FollowMission(stay=True)` under `MissionRunner`.

| Rooms (60 each) | rules: with person, touched, gave up | policy: with person, touched |
|---|---|---|
| person strolls (3-12 cm/s) | 62 %, 2 %, 15 % | 91 %, 3 % |
| walks fast (30-80 cm/s) between stops | 47 %, 7 %, 27 % | 80 %, 3 % |
| the same with furniture | 41 %, 15 %, 38 % | 75 %, 8 % |
| out of view at first | 29 %, 10 %, 58 % | 72 %, 3 % |
| all | 45 %, 8 %, 35 % | 80 %, 5 % |

The policy before this one (31 inputs, no memory of its own way, less distance
to furniture) was as often with the person, but touched something in 16 %.

- The robot walks 8 cm/s, a person ten times that: it catches up while they
  stand, and only in the same room.
- The person is one cylinder that never walks into the robot. No second
  person, no mix-ups, no legs.
