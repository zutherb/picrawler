# learned_locomotion: walking policies trained in simulation

The gait policy is described here, the policies above it in
[goto](goto/README.md) (walk to an object), [route](route/README.md) (to a room),
[follow](follow/README.md) (a person), [roam](roam/README.md) (no goal), [search](search/README.md) (something out of view)
and [unstick](unstick/README.md) (get free). `services/body/walker.py` runs the gait
policy on the CPU. The Coral Edge TPU is optional: only the standalone loop
(`run_picrawler_dual_tpu.py`, `vision_proprioception_tpu0.py`) uses it.

Published (public, GPL-3.0): https://huggingface.co/zutherb/picrawler-policies, see
[policies](policies/README.md).

A residual gait policy for the PiCrawler. A CPG trot (0.8 Hz) does the walking.
On top of it, a small MLP adds up to ±15 mm per foot axis, based on the
command, visual proprioception and the last two actions. The policy is trained
with PPO in PyBullet, exported as a full-int8 TFLite model and run at 50 Hz on
the robot.

```
camera 30 fps ──> vision_proprioception_tpu0.py ──┐ [roll, pitch, yaw rate, obstacle], [vx, wz]
                  flow 64x48 + SSD on pci:0        │
                                                   v
run_picrawler_dual_tpu.py, 50 Hz: observation (40) ─> int8 policy on pci:1 ─> 12 offsets
                                  CPG trot + offsets ─> SunFounder IK ─> Picrawler.do_step()
```

| File | Runs on | What it does |
|---|---|---|
| `common.py` | everywhere | Data contract: observation layout, CPG, body→leg frames, quantization |
| `make_urdf.py` | desktop | Writes `picrawler.urdf`: legs from `picrawler/kinematics.py` (C 33, A 48, B 78 mm), torso parts as boxes with estimated masses (~670 g), SF006 servo limits |
| `record_videos.py` | desktop | Side-by-side MP4s of policy and plain CPG per scenario, sensor failures included, plus metrics.json |
| `mujoco_sim.py` | desktop | The crawler in a MuJoCo window, driven with the keyboard: learned gait, plain trot or the classic code; `--check` prints speeds without a window. Not used for training |
| `mujoco_power.py` | desktop | Electric power of the servos on the floor and in the air; the real servos take more (friction of the gears is missing) |
| `supply.py` | desktop | Current of all servos together, short peaks included: what makes the Pi's supply dip. Used by `sim_env.py` (`--peak-cost`, `--supply-ohm`) |
| `mujoco_peaks.py` | desktop | Highest current from standing up to walking and sitting down, with the robot's own executor and walker |
| `mujoco_home.py` | desktop | The crawler explores a furnished 4-room flat in MuJoCo with the real services; writes walk and map |
| `mujoco_policies.py` | desktop | All policies in that flat, or with `--flats` in random ones, through the real agent, arbiter and body; also without depth grid and with a wrong one |
| `describe_networks.py` | desktop | Size of the networks in `policies/` as Markdown, German and English |
| `sim_env.py` | desktop | `PiCrawlerVisionEnv`: 50 Hz, 4 substeps, domain randomization, vision delay |
| `evaluate_gait.py` | desktop | Compares gait policies on flat, rough and sill floors: falls, way, heading, modelled servo power |
| `train_and_export_int8.py` | desktop | PPO → Keras → int8 TFLite → `edgetpu_compiler` |
| `vision_proprioception_tpu0.py` | Pi | `VisionStateTracker`: optical flow, floor edge, SSD on TPU 0, target following |
| `run_picrawler_dual_tpu.py` | Pi | 50 Hz loop, policy on TPU 1, guards, sits down on exit |
| `occupancy_mapper_2d.py` | Pi | 2D log-odds grid from leg odometry + flow, floor edge + ultrasonic |
| `demo_kitchen.py` | desktop | Kitchen demo: records camera, detections and the rolling map; MP4 + replay for the web mock |

## On the robot

The body service runs the policy itself: with the gait set to "policy" in
the web UI (Live, Status panel; retained `config/gait`), forward, backward
and the turns come from `services/body/walker.py`: CPG plus the int8 policy
from `policies/` on the CPU at 50 Hz, IMU and ultrasonic as available, a
heading hold on the IMU yaw for straight walks. Stop, priorities, watchdog
and the obstacle interlock stay those of the MotionExecutor. The dual-Coral
scripts below (`run_picrawler_dual_tpu.py`, `vision_proprioception_tpu0.py`)
predate that and bypass MQTT; they are kept for reference.

## Data contract

Observation `(1, 40)` float32. It is quantized to int8 with one scale, so
every value stays in [-1, 1]. Every sensor may be missing (not fitted,
offline, stale): its values are then 0 and its ok flag is 0. The policy is
trained with each sensor fine, missing or dropping out for 1-8 s, so one
model covers every subset, no sensors at all included.

| Index | Content |
|---|---|
| 0:2 | `sin(phase)`, `cos(phase)`, 0.8 Hz |
| 2:4 | `vx_cmd`, `wz_cmd` in [-1, 1] (1 = 0.064 m/s, 0.38 rad/s), after the obstacle slow-down and `common.ramp` (0 to full in half a second) |
| 4:6 | IMU roll, pitch / 0.5 rad (right side down, nose up positive) |
| 6:9 | IMU gyro x, y, z / 4 rad/s (body axes: x right, y forward, z up) |
| 9 | IMU ok |
| 10:13 | camera `vis_roll`, `vis_pitch` (rad, high-passed, τ 0.5 s), `flow_yaw` (rad/s) |
| 13 | camera ok |
| 14 | ultrasonic free distance / 1 m |
| 15 | ultrasonic ok; without it forward commands are capped at 0.3 |
| 16:28 | last action a(t-1) |
| 28:40 | action a(t-2) |

Action `(1, 12)` in [-1, 1]. It holds (dx, dy, dz) per leg in the body frame
(x right, y forward, z up), scaled by 15 mm and low-passed (`common.smooth`). The offsets are added to the stance
`[[60,60,-60], [-60,60,-60], [-60,-60,-60], [60,-60,-60]]` (leg order RF, LF,
LR, RR) plus the CPG. Each leg's signs are then flipped into its SunFounder leg
frame. Below 15 cm to an obstacle no forward command gets through, in simulation
and on the robot alike.

## Train and export (desktop)

```bash
pip install -r learned_locomotion/requirements-train.txt
python -m learned_locomotion.train_and_export_int8 --timesteps 2000000 --envs 8
# -> learned_locomotion/models/gait_policy_ppo.zip, gait_policy_int8.tflite, representative_obs.npy
```

The script checks the Keras copy against PyTorch (difference must be below
1e-4). It also checks the int8 model against float, with the error reported in
mm.

`edgetpu_compiler` exists only for x86-64 Linux. If it is installed, the script
calls it. Otherwise it prints the command, for example to run in a Debian
container:

```bash
edgetpu_compiler -s -o learned_locomotion/models learned_locomotion/models/gait_policy_int8.tflite
# -> gait_policy_int8_edgetpu.tflite; the log must say every operation maps to the Edge TPU
```

On macOS, pybullet 3.2.7 does not build with current Xcode (a zlib `fdopen`
macro). Remove the `#define fdopen(fd, mode) NULL` line in
`examples/ThirdPartyLibs/zlib/zutil.h` of the sdist, then `pip install .`.

## Run on the robot

```bash
pip install -r learned_locomotion/requirements-robot.txt
sudo systemctl stop picrawler.target           # body, vision and sensors hold servos, camera and TPU
python -m learned_locomotion.vision_proprioception_tpu0 --model ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite \
    --labels coco_labels.txt                   # check signs: tilt right -> roll +, nose up -> pitch +
python -m learned_locomotion.run_picrawler_dual_tpu --model ssd_...edgetpu.tflite --labels coco_labels.txt
python -m learned_locomotion.run_picrawler_dual_tpu --no-camera --cmd 0.5 0 --seconds 10    # bench test, robot lifted
```

The robot walks towards `--target` (default `sports ball`). Without a target it
trots in place. `--cmd VX WZ` gives a fixed command instead.

Ctrl-C or SIGTERM returns the feet to the stance and sits down. The loop prints
its rate, invoke and servo times and overruns every 5 s. Off the robot,
`--dry-run` uses the fake `robot_hat` from `tests/`.

## 2D map while walking

```bash
python -m learned_locomotion.run_picrawler_dual_tpu --map --ultrasonic --model ... --labels ... --map-save /tmp/map.png
ssh -L 8090:127.0.0.1:8090 pi@picrawler     # then open http://localhost:8090/map.mjpg
```

`OccupancyMapper2D` keeps a 200 × 200 grid with 2 cm cells (4 × 4 m), with the
start pose in the middle facing up.

- **Pose.** Each control step it rigidly fits the stance feet of two steps,
  using the commanded CPG plus the policy offsets. The motion of those feet
  is the body's motion reversed. Slip factors scale the result: 0.8 for
  translation and 0.9 for rotation, both measured in simulation; calibrate
  them on the real floor. The heading is blended 70/30 with `flow_yaw`.
- **Scan.** Each camera frame becomes a fan of 31 rays across the field of
  view. The floor-edge bands of the camera reach 1 m. Rays within ±7.5° also
  use the ultrasonic distance, up to 1.5 m. Each ray applies -0.4 log-odds
  to the free cells (Bresenham) and +0.85 at the hit, clamped to ±4.
- **Tilt gate.** Frames with |roll| or |pitch| above 0.12 rad are skipped.
- **Output.** `get_probability_map()` returns an RGB image: free light,
  walls dark, path blue, footprint teal, heading orange.

The pose is dead reckoning: the map drifts with it. In simulation that came
to about 3 cm per metre walked.

## Kitchen demo

```bash
python -m learned_locomotion.demo_kitchen      # -> learned_locomotion/models/kitchen_demo.mp4 and kitchen_demo.zip (about 1 min)
python -m services.web --config web.toml --fake --demo learned_locomotion/models/kitchen_demo.zip
```

The crawler walks a simulated kitchen with the trained policy. The MP4 puts
three views side by side:

- the camera, with the floor edge and the detector's boxes;
- the rolling map, with camera rays in teal, ultrasonic rays in orange and
  detected objects in yellow;
- the real kitchen from above.

The web mock replays the recording in the real UI, in a loop. The Remote page
shows the video with boxes and builds the Surroundings map live. The Live page
shows the boxes too.

The simulated sensors behave like the robot's:

- The ultrasonic sensor sits 5 cm up and passes over the bowl.
- The detector only knows COCO classes, so the bin stays unnamed.
- Object distances come from the bottom edge of each box (`locate`).

## Things to know

- **Only one TPU on our board.** The HatDrive passes a single PCIe lane, so
  only `pci:0` shows up (see `spikes/coral`). Run the policy with
  `--policy-device cpu --policy learned_locomotion/models/gait_policy_int8.tflite`. With
  7k parameters it takes about 0.1 ms on the CPU. Sharing `pci:0` with the SSD
  would swap models in and out of the TPU's memory on every call.
- **No safety net from the MQTT stack.** This loop bypasses arbiter, body
  interlock, heartbeat and `cmd/stop`. Its own guards:
  - the obstacle slow-down;
  - a stop on more than 0.45 rad of tilt held for 0.2 s;
  - zero command when vision is stale for more than 0.5 s;
  - it refuses to start while the services run.
- **Servo timing.** `do_step(speed=100)` makes one interpolation step in
  robot_hat, about 10 ms of the 20 ms budget. Watch the `servo` and `overruns`
  numbers.
- **Calibrate before trusting the vision features.**
  - The defaults for field of view, height and tilt are estimates for 4:3.
  - Roll and pitch come from frame-to-frame motion, so they are relative.
    The simulator high-passes the true angles the same way.
- **Torque.** The URDF uses 1.8 N·m and 8.5 rad/s per joint as specified.
  Hobby servos of this size deliver roughly 0.2 N·m. If the policy relies on
  strength the robot does not have, lower `effort` in the URDF and retrain.

## All policies in a 4-room flat, 2026-12-28

`mujoco_policies.py`: MuJoCo, with the real agent, arbiter, body and mapper. The flat was not used for
training or for any choice. "Before" had only the echo; "now" has the depth grid as long as the echo
confirms it (`services/common/depth_check.py`), and search goes through the rooms of the map.

| | before: ok, runs touching things | now | now, depth grid deliberately wrong |
|---|---|---|---|
| goto (24) | 92 %, 12 % | 92 %, 0 % | 96 %, 12 % |
| follow (12 / 24) | 100 %, 75 % | 100 %, 92 % | 100 %, 83 % |
| search without a map (24) | 46 %, 58 % | 50 %, 8 % | 67 %, 54 % |
| search in another room, with a map (16) | - | 81 %, 25 % | 81 %, 81 % |
| roam (12) | 2.7 m2, 92 % | 2.5 m2, 25 % | 2.5 m2, 100 % |
| route (12) | 75 %, 100 % | 67 %, 33 % | 67 %, 92 % |
| unstick (24) | 83 %, 21 % | 92 %, 8 % | 92 %, 8 % |

With 12-24 runs, differences below about 25 points may be chance.

Retraining in random flats (`goto/train.py --flats`, from scratch and with `--start` from the old
policies, 38 runs) gave nothing that was better in 60 other flats, so `policies/` is unchanged. What
helped was around the policies. Follow gets no depth columns: with them it stayed with the person less
often (35 % instead of 57 % of 120 walks through random flats).
