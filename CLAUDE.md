# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Motion-only fork of the SunFounder PiCrawler library: inverse/forward kinematics, gait generation and servo control for the 4-legged robot on Raspberry Pi. Voice/LLM, audio, camera and sensor code was intentionally removed from the `picrawler` package — do not re-add it there. Sensors, MQTT and anything with networking live in `services/` (one process each). Target design: `docs/target-architecture.md`. Write all project files (docs, comments, messages) in English. Version 3.0.0.

## Build / install / test

```bash
sudo pip3 install . --break-system-packages            # on the Pi
python3 -m unittest discover -s tests -t .             # anywhere, no hardware
pip install -r tests/requirements.txt && ruff check .  # without these packages many tests skip; CI (.github/workflows/tests.yml) allows no skips
```

Runtime dependency `robot_hat` (2.5.x, installed from source) is only needed for a Robot HAT (`picrawler/board.py` loads it lazily); a Fusion HAT+ needs only its kernel driver (DKMS, sysfs). Examples additionally need `readchar` (`pip install .[examples]`).

## Architecture

```
picrawler/
  __init__.py     # exports kinematics, MoveList, __version__; Picrawler lazily (PEP 562)
  kinematics.py   # pure functions: coord2polar, polar2coord, leg_servo_angles, limit_angle
  gaits.py        # MoveList(dict): gaits as @property, frames of 4 [x, y, z] leg tips
  board.py        # servo board: detect() Robot HAT (I2C 0x14) or Fusion HAT+ (0x17, sysfs driver), ServoBank = robot_hat.Robot's servo_move/offsets on either
  picrawler.py    # Picrawler (servos from board.open_servos, or injected): do_step, do_action, iter_action, set_angle, calibration
  executor.py     # MotionExecutor: sole owner of the crawler, priorities GOAL<REFLEX<SAFETY
services/         # python -m services.<name> --config x.toml [--fake]; needs Python 3.11 (tomllib)
  common/         # config, paho wrapper (Bus), schema validation
  body/           # BodyAdapter: MQTT <-> executor, watchdog; walker.py = policy gait (RL policy on the CPU for forward/backward/turns, retained config/gait switches: auto = policy plus climbing steps by hand, classic = fallback, IMU heading hold); crooked.py = no walking while a leg gives way (IMU)
                  # another robot = another adapter inside the same service, never services of its own: `board = "microduck"` in the config picks body/microduck/ (robot.py, motion.py: actions as generators for the MotionExecutor; shadow.py = a simulated duck copies the crawler, listening only), sensor_ultrasonic/microduck.py + distance.py, sensor_imu/microduck.py (runs twice: trunk = sensor/imu, head = sensor/imu-head) instead of body/crawler.py, sonar.py, bno08x.py; common/microduck.py = JSON-RPC to robotd/tofd; docs/microduck.md, tests/fake_duck.py; speech (Vosk) runs on the duck too, microphone "alsa:default" through arecord
  arbiter/        # Arbiter: rules, heartbeat, Manual > Scan (scan.py, local map) > AgentGoals > GestureGoals (gestures.py: right/left arm up, wave) > Wander
  sensor_ultrasonic/, sensor_gamepad/, sensor_imu/ (BNO085, attitude.py = pure quaternion math + compass diagnosis, System tab, BumpDetector), sensor_current/ (INA226 in the battery's plus wire, shunt_mohm = printed on the resistor), sensor_hat/ (HAT buttons + status LED, logic.py; Robot HAT GPIOs or Fusion HAT+ sysfs)
  vision/         # camera, MJPEG on 127.0.0.1:8081, Edge TPU detector; geometry.py + floor.py (floor edge for the map), corrected by the IMU's lean (config body_roll_deg/body_pitch_deg = the stance tilt_deg was measured in); depth.py (MiDaS on the TPU -> 8x8 ToF-like grid, sensor/vision/depth, plus a 32x32 point cloud on sensor/vision/points); change.py wakes the resting networks when something moves; privacy.py blurs faces before encoding, fail-closed; pose.py = MoveNet keypoints on the Coral, ViTPose small (hailo.HailoPose, heatmaps, 3:4 crop) on a Hailo (in mode detect while a person is seen, or mode pose)
                  # inference.make_detector: .hef models run on a Hailo-10H (hailo.py, HailoRT 5.3.0 from source: docs/hailo-10h.md), others on the Coral; with a Hailo, picrawler-llm (hailo-ollama, Qwen3-1.7B, localhost:8000) shares the card (VDevice group SHARED)
  web/            # aiohttp UI: login, SSE, object log, admin (+ hardware.py check), state.py features = what this robot has, pages hide the rest (data-needs), recorder.py (stream -> ffmpeg -> MP4 + box, pose and map track, Videos tab), metrics.py (in-memory history for the System tab), utterances.py (speech archive: listen, label, ZIP export; Speech tab); static/ has no inline JS (CSP); --fake --demo replays learned_locomotion/demo_kitchen.py
  cli/            # `picrawler` command on the Pi (SSH): status, logs, drive, chat, test (hwtest.py: servo/ultrasonic wiring check after a board swap, sudo; powertest.py: watts of the Hailo/Coral from the INA226, vision on/off in turn), battery-log (batterylog.py: CSV for battery tests), memory (memory.py: RAM per service from the cgroups); logic.py is pure, MQTT user "cli"
  mcp/            # MCP server (Streamable HTTP, aiohttp): agent tools for Claude Code in the LAN; protocol.py (no networking, scopes), auth.py (SHA-256 bearer tokens), app.py (TLS, origin, lockout)
  llm/            # own Ollama-style server for Qwen3-VL-2B on the Hailo (small talk + camera picture, one model kept loaded, nothing swapped); replaces hailo-ollama with picrawler_llm_vision (default on); its picture side in the agent is see.py: questions about the picture, second look of a search, search for things the detector does not know; only while standing
  sensor_speech/  # mic(s) + VAD + whisper-server client; mics.py = several microphones, one VAD window, per-utterance pick by Vosk confidence/SNR (Speech tab compares them against labels); wake.py = wake word "Roboter" (openWakeWord's ONNX pipeline on onnxruntime, Vosk confirms; model from spikes/wakeword, not in git, copied by Ansible); agent/ (World, tools, brains, functiongemma.py = fast command brain, intent.py = linear intent classifier + rules for the Pi 4 without FunctionGemma (model intent.npz, trained in spikes/intent), info.py = calculate/current_time/weather (Open-Meteo, [location]; spoken replies from tables, not the model), missions.py = pure mission state machines + MissionRunner guardrails, ticked at 5 Hz; pilot.py = with the policy gait the policies of learned_locomotion drive come_here, follow, search_object, patrol, go_to_room (agent/drive -> cmd/drive), unstick when nothing moves, rules otherwise; chat.py = ChatBrain, small talk on the Hailo's Qwen3 after FunctionGemma hands on, sentences streamed as partial agent/reply; body_language.py = pure pose events: point, beckon, fall, posture, mirror); voice/ (Piper)
  display/        # OLED: sysinfo.py reads /proc+/sys, render.py draws a 128x64 1-bit image (testable, Pillow); screens.py = other modes, modes.py = which screen (mode button, voice, power countdown)
  mapper/         # live map while moving (map/world): IMU yaw + steps dead reckoning, corrected by wall echoes, floor flow (vision/flow.py) and scan fitting; idle without IMU; quiet step calibration from standing echoes; store.py keeps step/map/places on the NVMe (only while mounted); places.py recognizes a saved map from camera views (vision/place.py), wifi.py vetoes by Wi-Fi fingerprint; explore.py plans frontier exploration (map/frontier) for the agent's explore_room mission, the explored room is kept as map/room with voxels from the depth point cloud (3D view and .obj download in web/static/room3d.js; map.js = the one 2D/3D map widget of Live and Remote); recognized objects become obstacles and named landmarks; named rooms (map/rooms), go_to_room routes (map/route, explore.route), explore_home; walks that did not move and IMU jolts are "blocked" (map/blocked); explore.segment splits the home at doorways; places.LoopCloser takes out drift when back at an earlier place
  power/          # hold the HAT's RST button: cmd/stop sit, then systemctl poweroff (logic.py, own user + polkit rule)
hardware/         # compute_board/ = own main board (CM5, Hailo, NVMe, servos, charger, IMU, socket for a ToF sensor above the camera), generated by Python for KiCad, simulated, not built
deploy/ansible/   # Pi provisioning; roles/hardware detects board/RAM/Coral/NVMe first (pcie, coral, storage and the big models are auto: a Pi 4 gets fewer features); unit names/configs must match services/; TLS certs from a local CA kept on the control machine (credentials/ca/, tasks/ca.yml); optional tailscale role (tailscale serve for services/mcp)
                  # microduck.yml + roles/microduck: our services on a Microduck (no Python or apt there: pinned micromamba set, DynamicUser units, everything below /var/lib/robot/picrawler); reuses the picrawler role's config templates
deploy/reconstruct/ # standalone MCP server for a GPU machine: reconstruct_3d (MapAnything, only its Apache variant, 2-8 JPEGs -> .ply) and photo sets (photo_sets.py upload/jobs, photogrammetry.py COLMAP poses + own plane sweep -> GLB); no robot code, an MCP client pairs it with services/mcp's capture_frame
apps/ios/         # SwiftUI app with the web UI's pages (XcodeGen), only talks to services/web's HTTP API; a feature added to static/ is missing there until ported; UITests run against `services.web --fake`
tests/            # unittest; tests/fake_board.py stands in for the servo board; aiohttp/numpy tests skip if missing
examples/         # motion demos, must run on the robot with sudo
learned_locomotion/ # sim-to-real RL gait: PyBullet env, PPO -> int8 TFLite; services/body runs it on the CPU, the standalone 50 Hz loop (CPU or Coral) bypasses MQTT
                  # goto/ (to an object), route/ (map way points), follow/ (a person), roam/ (patrol), search/ (find something out of view), unstick/ (get free) = policies above the gait (sensor reports -> speed and turn; goto/ has the shared contract, training, evaluation), trained with sensors missing at times; run by services/agent/pilot.py, not yet tried on the robot
spikes/battery/   # voltage of the robot's battery while sitting, walking in the air and before cuts (CSV), read by hardware/compute_board/simulate_power.py
spikes/compass/   # the field of the robot's own magnets (IMU setting mag_offset_ut), from turning it by hand
spikes/coral/     # Coral TPU environment check + benchmark (spike M-V0)
spikes/accel/     # Coral against Hailo-10H on the same frames with the vision classes; runs from the SD card (~/bench on the robot)
spikes/gpu/       # LiteRT on the Pi 5 GPU (spike M-V1): Dawn falls back to llvmpipe, GPU unusable
spikes/agent/     # Gemma/tool calls/whisper/Piper measured on the Pi (spike M-A1b), robot does not move
spikes/depth/     # MiDaS depth on the Coral/CPU as a ToF stand-in (M-V2): floor-fitted cm, 8x8 grid; Pi results pending
spikes/vlm/       # Qwen2-VL-2B on the Hailo-10H: free scene descriptions, measured alone and next to the services
spikes/functiongemma/ # FunctionGemma 270M fine-tuned on our tools (Mac), converted to .litertlm, benched on the Pi
spikes/microduck/   # sim.sh: Pollen's robotd + MuJoCo duck on a Mac/Linux computer, the shadow mode in its window (--web: mirror.py, no copying: a duck with its own agent and vision gets the crawler's inputs and camera stream), and voice control of it (voice.py: our services with a local broker); vm/ = the duck's own system in a VM with webcam and a simulated NPU (vm.sh, --remote: networks on another computer; --stage, stage.py: a room with a second duck instead of the webcam; away.sh: all of it on another Mac, here only camera, microphone and cockpit.py = duck + web UI in one window)
spikes/intent/      # intent classifier for the Pi 4: data from the FunctionGemma generators, scikit-learn, evaluated against KeywordBrain
spikes/voiceclone/  # Piper voice of one real speaker from their talks (Whisper, Resemblyzer, DeepFilterNet), test audio for the ASR only, never published
```

- **Servo-order pitfall:** `coord2polar()` returns `[alpha, beta, gamma]` (femur, knee, hip) but each leg's servos are wired `[beta, alpha, gamma]`. `polar2coord()`, `limit_angle()` and `set_angle()` take servo order. Use `leg_servo_angles()`.
- `MoveList.__getitem__` resolves `"turn left"` → `turn_left` via `getattr` (never `eval`); names starting with `_` are rejected.
- `@check_stand` prepends `stand` frames when not standing; `@normal_action(mode)` swaps legs based on `stand_position`, which `Picrawler.do_action` toggles for walking/turning gaits.
- Gait properties have side effects on `MoveList` state (`z_current`, `ready_state`); don't evaluate them just to check existence.
- `Picrawler.step_list` holds `stand`/`sit` frames snapshotted once in `__init__`.
- Leg order everywhere: right front, left front, left rear, right rear. Units: mm and degrees.
- Only the `MotionExecutor` worker thread may call the `Picrawler`; it checks for abort between frames.
- Service logic (`BodyAdapter`, `Arbiter`) is transport-agnostic: `on_message(suffix, payload, retain)`, `tick()`, injected `publish(suffix, payload, qos, retain)` and clocks. Keep paho inside `services/common/mqtt.py` so tests need no broker.
- `cmd/stop` must never be rejected. GOAL commands need a recent `cmd/heartbeat`.
- Agent tools return English text for the model; spoken fixed replies come from a language table. German command words in `KeywordBrain` are data, keep them.
- Broker ACLs live in `services/common/topics.py`; regenerate `deploy/ansible/roles/mosquitto/vars/main.yml` with `python -m services.common.topics > …`. `tests/test_topics.py` checks every service's publish/subscribe calls against it.
- `learned_locomotion/common.py` is the policy's data contract (40-dim observation with IMU, camera, ultrasonic and an ok flag each, CPG, body->leg frames); sim and robot loop must both go through it.
- Only the arbiter writes `cmd/action`. The agent sends `agent/goal`; the body has its own obstacle interlock.
- Speech language (de/en) is switched at run time by the retained `config/language` (web UI, Live > agent panel); agent (FunctionGemma per language, replies), speech sensor (Vosk model + grammar) and voice (Piper) follow it. Ansible `picrawler_speech_language` is only the preset they start with; `picrawler_languages` holds each language's models.

## Visual style (logo, colours, icons)

Before touching any colour, logo, icon or the mascot, read `docs/STYLE_GUIDE.md`. Short version:
- Mascot eyes are always three filled circles (white eye, dark pupil 55-60 % of the radius, small highlight top left), never a hollow ring.
- Palette: amber `#FFB020`/`#FFC555` on dark `#14161D`/`#0D0F14`; amber as text on light backgrounds uses `--accent-text` (`#9A5B00`); status ok = green, warn = orange, bad = red, never amber.
- The same brand lives in SVG, CSS, JS, Swift, JSON and PNG files (list in the guide, section 4). Change all of them in one commit; PNGs (`icon-1024.png`, `robot.png`) have no build step and must be re-rendered by hand. `docs/logo.svg` is a copy of `services/web/static/logo.svg`.

## Calibration data

Servo offsets are stored at `~/.config/.picrawler.config` (robot_hat's file format, line `picrawler_servo_offset_list = [...]`), read/written by `board.OffsetStore`; both boards map -90..90 deg to 500..2500 us, so offsets carry over a board swap.

## Servo board

`board = "auto"` (every service config, Ansible `picrawler_board`) detects the board at service start: HAT EEPROM, Fusion driver sysfs, then I2C 0x17/0x14. No board found (usually no battery): the body exits with the reason and systemd retries. Wiring of both boards (our ultrasonic is on D1/D0, not SunFounder's D2/D3): `docs/wiring.md`, keep it in step with `services/cli/hwtest.py`. On a Fusion HAT+ never touch Robot HAT pins: GPIO26 is its power-off detect, GPIO20 its I2S audio. D0-D3 are GPIO 17/4/27/22 on both boards.
