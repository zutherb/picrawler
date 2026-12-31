# Target architecture: sensor-driven body over MQTT

Status: draft · As of: 2026-11-12 · Branch: `master`

Walk-through as a blog post: [PiCrawler: Physical AI on the Raspberry Pi – Architecture of an Autonomous Robot](https://bernd-zuther.de/en/blog/2026/12/21/picrawler-physical-ai-raspberry-pi-architecture-autonomous-robot/).

## 1. Goal

Sensors running on the same Pi or on other devices (e.g. ESP32),
including a camera with a Coral Edge TPU for image recognition,
should be able to influence the PiCrawler's behaviour without being coupled
to the servo control. New sensors and external controllers
(Node-RED, Home Assistant, LLM) should be connectable without having to
change the motion core.

### Principles

1. **Sensors report facts, not commands.** A sensor publishes
   "distance = 12 cm", not "stop".
2. **One place decides.** The arbiter turns sensor facts into commands
   according to priorities.
3. **A single process talks to the servos.** Only the `MotionExecutor`
   calls `Picrawler`.
4. **The core stays free of MQTT.** `picrawler/` has no dependency on
   MQTT and remains testable without hardware.
5. **When in doubt, stop.** If a connection drops, an invalid message
   arrives or a timeout expires, the body goes into a safe state.

### Non-goals

- Control loops above 20 Hz over MQTT (e.g. balancing with an IMU). Such
  control loops run locally in the executor.
- Individual gait frames as a real-time stream over the network.
- Global navigation (path planning to distant goals), persistent or
  server-/cloud-side maps (SLAM) and multiple robots (evaluate ROS 2 for
  that later). In scope is **local, robot-centric occupancy mapping** on
  the Pi: the arbiter's scan map (section 6a) and the 2D log-odds grid in
  `learned_locomotion/occupancy_mapper_2d.py`.

## 2. Components

```
 Sensors / inputs               Arbiter                   Body service (Pi)
┌────────────────────┐ sensor/* ┌──────────────┐  cmd/*  ┌──────────────────────────┐
│ ultrasonic         │ ───────► │ Rules        │ ──────► │ services.body (adapter)  │
│ gamepad            │          │ Manual       │         │   validation, watchdog   │
│ vision + Coral     │          │ Wander       │ ◄────── │   battery (ADC A4)       │
│ web remote         │          │ Heartbeat    │ state/* │ picrawler.executor       │
└────────────────────┘          └──────────────┘         │   MotionExecutor thread  │
                                                         │ picrawler.Picrawler      │
 USB mic ─► sensor_speech ─► agent ─ agent/goal ─► arbiter     (cmd/stop goes
            (whisper.cpp)    (Gemma)                            straight to the body)
                               └─► agent/reply ─► voice (Piper)

 web ─ map/scan ─► arbiter (Scan: turn + measure) ─ map/local ─► web (Surroundings map)

 Observers: web (UI, admin, MQTT debug, OLED mirror) · display (OLED, works without MQTT)
 Clients:   browser, iPhone/iPad app (same HTTP API), found via avahi or the robot's hotspot
```

All services run on the Pi and talk through the local Mosquitto broker
(per-role users and ACLs, section 4). Sensors on other devices (e.g. ESP32)
connect to the same broker with the `sensor` role.

| Component | Location | Responsibility | Must not |
|---|---|---|---|
| `picrawler` (core) | this repo | Kinematics, gaits, servos | import MQTT, start threads |
| `picrawler.executor` | this repo | Execute commands one after another, interruptible between frames | network access |
| `services.body` | own process | MQTT ↔ executor, validation, watchdog, status, battery protection, obstacle interlock | drive servos bypassing the executor |
| `services.arbiter` | own process | Sensor facts and requests → commands by priority, heartbeat; behaviours Manual (gamepad, web remote) > Scan > agent goals > Wander | pass through `cmd/*` from sensors |
| `services.sensor_ultrasonic` | own process | Publish distances | publish under `cmd/*` |
| `services.sensor_gamepad` | own process | Read any evdev controller, publish normalized inputs (section 8.8) | publish under `cmd/*` |
| Other sensor nodes | anywhere | Publish measurements | publish under `cmd/*` |
| `services.vision` | Pi with camera + Coral | Camera, MJPEG stream (127.0.0.1 only), inference on the TPU, publish detections (section 7) | decide behaviour, send commands |
| `services.web` | own process | Login, live page, stream proxy, object log, remote, emergency stop, admin, MQTT debug, OLED mirror (section 8) | drive servos or camera directly |
| `services.sensor_speech` | own process | Microphone, VAD, whisper.cpp client, publish transcripts (section 8a) | send commands |
| `services.agent` | own process | Wake word, stop fast path, language model with tools; asks the arbiter for movement (`agent/goal`), may stop (`cmd/stop`) (section 8a) | send `cmd/action` |
| `services.mcp` | own process | The agent's tools for MCP clients in the LAN (HTTPS, bearer tokens, scopes); movement as `agent/goal` like the agent | send `cmd/action` |
| `services.voice` | own process | Speak replies with Piper | — |
| `services.display` | own process | OLED status from `/proc` and `/sys`, battery from MQTT, publish `display/frame` (section 12) | depend on MQTT for its basic picture |
| `netwatch` | Ansible `network` role | Wi-Fi hotspot fallback, state in `/run/picrawler/network.json` (section 12) | — |
| iOS app | `apps/ios` | Remote control via the web service's HTTP API (section 12) | talk MQTT or reach the servos another way |

Package structure:

```
picrawler/
  kinematics.py
  gaits.py
  picrawler.py        # Picrawler, iter_action()
  executor.py         # MotionExecutor
services/             # one process per service: python -m services.<name> --config …
  common/             # config.py, mqtt.py (paho wrapper), schema.py (payload validation), metrics.py,
                      # topics.py (broker ACL, single source)
  body/               # adapter.py (BodyAdapter), battery.py, __main__.py
  arbiter/            # arbiter.py (rules, Manual, Scan, AgentGoals, Wander), scan.py (local map), __main__.py
  sensor_ultrasonic/  # __main__.py
  sensor_gamepad/     # gamepad.py (normalization), __main__.py (evdev), section 8.8
  vision/             # camera + Coral, see section 7
    camera.py         # picamera2: main stream + lores stream; test card for --fake
    geometry.py       # pixel -> floor distance and bearing (camera height, tilt, FOV)
    floor.py          # free floor ahead per image band (numpy)
    stream.py         # MJPEG over HTTP, 127.0.0.1 only
    inference.py      # Edge TPU detector (pycoral / tflite_runtime / ai_edge_litert)
    pose.py           # body keypoints (MoveNet), while a person is seen
    imprint.py        # objects shown to the robot, found again (Hailo)
    __main__.py
  web/                # web interface, see section 8
    app.py            # aiohttp: routes, login, SSE, stream proxy
    auth.py           # scrypt, sessions, rate limit; hashpw.py prints a hash
    state.py          # MQTT messages → status snapshot, log, SSE pushes
    monitor.py        # recent MQTT traffic for the debug page
    sightings.py      # detections → sightings (object log)
    store.py          # SQLite
    bluetooth.py      # bluetoothctl
    system.py         # units/journal/power via systemctl + polkit, system info
    hardware.py       # hardware check for the admin page
    demo.py           # --fake --demo: replays a recording from learned_locomotion/demo_kitchen.py
    static/           # HTML, CSS, JS, without CDN or inline scripts (CSP)
  sensor_speech/      # audio.py (mic + VAD), asr.py (whisper-server client)
  agent/              # agent.py, brains.py (remote, LiteRT-LM, keywords), tools.py, world.py
  voice/              # Piper TTS
  display/            # sysinfo.py, render.py (128x64 1-bit), splash.py, assets/
apps/
  ios/                # SwiftUI app, XcodeGen project.yml
learned_locomotion/   # sim-to-real RL gait (services/body runs it on the CPU), standalone Coral loop and 2D occupancy mapper (bypass MQTT, see learned_locomotion/README.md)
spikes/coral/         # spike M-V0: Coral environment check and benchmark
spikes/gpu/           # spike M-V1: LiteRT on the Pi 5 GPU (result: falls back to llvmpipe)
spikes/agent/         # spike M-A1b: Gemma, tool calls, whisper, Piper measured on the Pi
deploy/ansible/       # roles: base, network, mosquitto, storage, picrawler
examples/             # motion-only demos (need the real robot)
docs/                 # this document, logo
tests/
```

## 3. Core extensions

### 3.1 `Picrawler.iter_action(name, steps=1)`

Generator that yields the frames of an action one by one. The logic for the
alternating leg pairs (`stand_position`) is carried forward exactly as
in `do_action`. `do_action` is switched over to it internally and keeps its
behaviour:

```python
def do_action(self, motion_name, step=1, speed=50):
    for frame in self.iter_action(motion_name, step):
        self.do_step(frame, speed=speed)
```

Unknown names raise `KeyError` instead of printing something. `do_action`
catches this and, for compatibility, still prints "No such action".

### 3.2 `MotionExecutor`

```python
class Priority(IntEnum):
    GOAL = 0      # remote control, missions, LLM
    REFLEX = 1    # sensor reactions, e.g. evasion
    SAFETY = 2    # stop, watchdog, emergency stop

@dataclass(frozen=True)
class Command:
    kind: Literal["action", "frame", "stop", "sit"]
    name: str | None = None
    steps: int = 1
    speed: int = 50
    frame: list[list[float]] | None = None
    priority: Priority = Priority.GOAL
    id: str | None = None

class MotionExecutor:
    def __init__(self, crawler, on_state=None): ...
    def start(self) -> None: ...
    def submit(self, cmd: Command) -> bool: ...   # False = rejected
    def stop(self, priority=Priority.SAFETY) -> None: ...
    def shutdown(self, sit=True, fold=False) -> None: ...
    @property
    def state(self) -> ExecutorState: ...
```

Rules:

- Exactly one worker thread owns `crawler`. No other code calls it.
- Between two frames it checks whether to abort. The
  reaction time is therefore at most the duration of one frame (depends on
  `speed`, measure on the device).
- A command with **higher** priority aborts the running one and clears all
  waiting commands with lower priority.
- A command with **equal** priority is appended to the end. The queue
  has a fixed upper limit (default 8), beyond that it is rejected (`submit` → False).
- A command with **lower** priority is rejected while the lockout period
  after a higher-priority command is running (default 1 s). This way
  "forward" cannot immediately cancel a stop that was just triggered.
- Errors in the worker do not end the thread. They are reported as state `error`,
  followed by a stop.

States:

```
idle ──submit──► running ──done──► idle
  ▲                 │
  │            preempt/stop
  │                 ▼
  └──────────── stopping ──► idle
            error ──► (stop) ──► idle
```

`on_state(ExecutorState)` is called on every transition and provides
`status`, `command_id`, `name`, `priority`, `queue_len` and `error`.

## 4. MQTT interface

Prefix: `crawler/<robot_id>/` (default `robot_id = 1`). All payloads are
JSON in UTF-8 and contain `ts` (Unix time in seconds, float).

### 4.1 Topics

| Topic | Direction | QoS | Retain |
|---|---|---|---|
| `sensor/<sensor>/<measurement>` | Sensor → Arbiter | 0 | no |
| `sensor/<sensor>/status` | Sensor → | 1 | yes (LWT `offline`) |
| `cmd/action` | Arbiter → Body (the only writer) | 1 | **never** |
| `cmd/frame` | Arbiter → Body | 1 | **never** |
| `cmd/stop` | Arbiter, UI, agent → Body | 1 | **never** |
| `cmd/heartbeat` | Arbiter → Body | 0 | no |
| `state/motion` | Body → | 1 | yes |
| `state/legs` | Body → | 0 | yes |
| `status` | Body → | 1 | yes (LWT `offline`) |
| `event/rejected` | Body → | 1 | no |
| `event/watchdog` | Body → | 1 | no |
| `arbiter/status` | Arbiter → | 1 | yes (LWT `offline`) |
| `event/stop` | Body → | 1 | no (`{"reason", "sit"}`, for the object log) |
| `state/battery` | Body → | 1 | yes (`{"present", "voltage", "percent", "level"}`, every 5 s) |
| `event/battery` | Body → | 1 | no (level changes) |
| `sensor/gamepad/state` | gamepad → | 0 | no (`{"x", "y", "rx", "ry", "dpad", "buttons"}`, sticks in −1..1, D-pad −1/0/1, up is negative; x/y = left stick, or the D-pad while the stick is centered) |
| `sensor/gamepad/status` | gamepad → | 1 | yes (LWT `offline`, plus `connected`, `name`) |
| `web/status` | web → | 1 | yes (LWT `offline`) |
| `display/frame` | display → web | 0 | yes (`{"w", "h", "data"}`, 1-bit pixels base64, only when the picture changes) |
| `remote/state` | web → arbiter | 0 | no (`{"x", "y", "speed"?, "action"?, "user"}`, while a remote control is held) |
| `agent/mission` | agent → web | 1 | no (`{"event": "started", "mission", "label"}`, `{"event": "leg", "mission", "room"}` when the mapper shall show the way to a room (null: no longer), or `{"event": "ended", "mission", "status", "reason", "steps", "seconds"}`, for the event log) |
| `voice/say` | MCP → voice | 1 | no (`{"text"}`, at most 300 characters; dropped while two texts wait) |
| `mcp/status` | MCP → arbiter | 1 | yes (LWT `offline`, plus `busy`, `client`) |
| `mcp/event` | MCP → web | 1 | no (`{"kind": "call", "client", "tool", "args", "result", "error"}`, `{"kind": "denied", …, "scope"}` or `{"kind": "lockout", "address"}`, for the event log) |
| `agent/goal` | agent → arbiter | 1 | no (`{"id", "name", "steps", "speed"}`; started as `cmd/action` with the same id) |
| `agent/drive` | agent → arbiter | 0 | no (`{"id", "vx", "wz", "ts"}`, −1..1 of full speed and turn rate, every 0.2 s with one id per drive; for the policies above the gait) |
| `cmd/drive` | arbiter → body | 0 | no (the same, also from manual control while the gait is `policy` or `trot`, every 0.1 s; needs one of these gaits. Ends with `"end": true` or 0.5 s after the last update; after any stop that id is refused) |
| `state/drive` | body → mapper | 0 | no (`{"id", "vx", "wz"}`: the speed really walked, slower near an obstacle; the mapper counts the way with it) |
| `arbiter/rejected` | arbiter → agent | 1 | no (`{"id", "reason"}`: manual control active, scan in progress, body busy) |
| `map/scan` | web → arbiter | 1 | no (`{"id", "user"}`: look around, section 6a) |
| `map/local` | arbiter → web | 1 | yes (scan progress and result, section 6a) |

Who may publish and subscribe what is defined once in
`services/common/topics.py`. The Mosquitto role reads the generated
`deploy/ansible/roles/mosquitto/vars/main.yml`; `tests/test_topics.py`
fails if that file is stale or if a service publishes or subscribes outside
its role (found by reading the code).

The body only accepts GOAL commands if a `cmd/heartbeat` arrived in the last
second. Otherwise the watchdog would abort them immediately anyway.
REFLEX commands and `cmd/stop` do not need a heartbeat.

The body service ignores retained messages on `cmd/*` (`msg.retain == True`)
and reports them via `event/rejected`.

### 4.2 Payloads

`cmd/action`
```json
{"id": "b1f3…", "name": "forward", "steps": 2, "speed": 70, "priority": "goal", "ts": 1762900000.1}
```

`cmd/frame`
```json
{"id": "…", "frame": [[45,45,-50],[45,0,-50],[45,0,-50],[45,45,-50]], "speed": 60, "priority": "goal", "ts": …}
```

`cmd/stop`
```json
{"id": "…", "sit": false, "reason": "obstacle", "ts": …}
```

`state/motion`
```json
{"status": "running", "command_id": "b1f3…", "name": "forward", "priority": "goal", "queue_len": 0, "ts": …}
```

`sensor/ultrasonic/distance`
```json
{"cm": 12.4, "ts": …}
```

### 4.3 Validation (`schema.py`)

Messages that violate one of the following rules are discarded and reported
with a reason via `event/rejected`. Nothing is executed in that case.

- `name` ∈ fixed configured list (default `schema.DEFAULT_ACTIONS`: every gait
  that agent, MCP, remotes and gamepad offer).
- `steps` ∈ 1–10, `speed` ∈ 1–100.
- `frame`: exactly 4 × 3 numbers, each coordinate in the range x 0–120,
  y −120–150, z −100–130 mm (configurable).
- `priority` ∈ {`goal`, `reflex`}. `safety` exists only internally or via `cmd/stop`.
- `ts` may be at most 2 s old (protection against stale messages).
  Prerequisite: the clocks are synchronized via NTP.
- `id` must not have occurred in the last 60 s (protection against
  duplicate delivery with QoS 1).

## 5. Safety

| Case | Reaction |
|---|---|
| Connection to the broker lost | `stop(SAFETY)`, sit down after 5 s without connection |
| `cmd/heartbeat` missing for longer than 1 s while a GOAL movement is running | `stop(SAFETY)` |
| Retained command received | ignore and report |
| Invalid message | ignore and report, movement continues. Exception `cmd/stop`: always executed, even with a stale `ts` or broken content |
| Exception in the executor | report `error`, then stop |
| Process end (SIGINT/SIGTERM) | `shutdown(sit=True, fold=True)` (sits down, then draws the legs in to the calibration pose, about 4 s), `status` = `offline` |
| Start | `status` = `online`, state `idle`, **no** automatic movement |
| Obstacle ahead (body interlock) | below `[interlock] min_cm` (default 15 cm, median of 3 fresh readings) a running `forward` is stopped (`event/stop`, reason "body interlock") and new ones are refused. After that a reading up to 60 cm does not clear the way (detour echo at an angle); a farther one, a turn or a step back does. Works without the arbiter; stale or missing readings block nothing |

Broker:

- Username and password mandatory, TLS recommended as soon as devices other than
  localhost are involved.
- ACLs (`services/common/topics.py`): sensor users may only write
  `sensor/<own sensor>/#`. Only the arbiter may write `cmd/action` and
  `cmd/heartbeat`; UI and agent may additionally write `cmd/stop`.
  Only the body service may write `state/#`, `status` and `event/#`.

## 6. Arbiter

Rules are defined declaratively in the configuration and evaluated by
priority. First rule:

```toml
[[rule]]
name = "obstacle_stop"
when = "sensor/ultrasonic/distance"
condition = "cm < 15"
then = { kind = "stop", reason = "obstacle" }
priority = "safety"
cooldown_s = 1.0
```

Measurements are debounced, e.g. by a median over the last 3 values,
so that a single outlier does not trigger a stop. If a sensor is `offline`,
its rules are considered "unknown", and GOAL commands that depend on it
are rejected.

Behaviours, in order of precedence (each keeps at most one command in
flight and only sends while the body is idle):

1. **Manual**: gamepad and web remote (dead man after 1 s).
2. **Scan**: look around on request (section 6a).
3. **Agent goals**: `agent/goal` from the agent, started as `cmd/action`
   with the agent's id. Refused on `arbiter/rejected` while Manual or a
   scan is active, or if the body was not free within 5 s. A drive
   (`agent/drive`, a speed and turn rate every 0.2 s) has the same rank. Near
   an obstacle the body takes away its forward speed only, so the policy can
   turn away; rules with `drive forward` in `when_motion` (cliff, nose down,
   bump) stop it. The missions come_here, follow, search_object, patrol and
   go_to_room drive this way while the gait is `policy`
   (`services/agent/pilot.py`); with the classic gait, or without the policy
   files, they walk by their step rules.
   Besides the echo the policies get the depth grid (`sensor/vision/depth`),
   but only while the ultrasonic sensor confirms it
   (`services/common/depth_check.py`): both must have agreed straight ahead at
   least 3 times in the last 8 comparisons and in the last 30 s. Without an ultrasonic
   sensor, or when they contradict each other, the depth is not used. The
   mapper checks the same way before it draws depth columns or points; only a
   floor that ends (`drop`, the cliff stop) counts without the echo, which
   cannot see it. Compared
   is `columns_unanchored`, the camera alone, before the echo corrects its scale. To the
   sides the grid is only trusted by inference: the echo looks ahead only.
   search_object goes through the rooms of `map/rooms`, the nearest first,
   when the map is usable; follow walks to the place where a person went out
   of view and turns to the side they went to.
4. **Wander** (optional demo): pauses while anything above is active or the
   agent is busy.

## 6a. Local map (look around)

A robot-centric 2D map from the ultrasonic sensor and the camera, without
new hardware. On `map/scan` (button "Scan" on the Live and Remote pages,
web and iOS) the arbiter's Scan behaviour turns on the spot (`[scan] turns` = 16
headings). After each turn it waits `settle_s` for the body to stand
still, then collects:

| Source | What | Strength | Blind spot |
|---|---|---|---|
| ultrasonic | median of 3 readings, a 15° cone | true distance, sees things above the floor (table edges) | thin objects, wide cone, slanted surfaces |
| camera floor edge (`sensor/vision/floor`) | per image band (24 over ~54°): where the floor ends | sharp, wide, sees chair and table legs | things not touching the floor; patterned or wall-colored floors |
| camera objects (`sensor/vision/detections`) | label, bearing, distance from the box's bottom edge | names things ("chair") | objects whose foot is cut off get the ultrasonic distance only near the center |

It waits for a camera frame taken after settling only if the vision
service sent floor data in the last 5 s, so the scan also works with
the ultrasonic sensor alone. No echo within 2 s while the sensor is alive
counts as free.

`services/arbiter/scan.py` turns everything into an occupancy grid
(5 cm cells, 1.5 m radius): free up to an echo or floor edge, occupied
there, unknown elsewhere; occupied wins. Objects are merged per label and
direction. The arbiter publishes the map, retained, on `map/local` after
every stop:

```json
{"status": "scanning|done|aborted|refused", "message": null, "progress": [5, 16],
 "samples": [{"heading_deg": 0, "cm": 82.0}, …], "floor": [{"heading_deg": 26.7, "cm": 61.0}, …],
 "objects": [{"label": "chair", "heading_deg": 325.3, "cm": 62.0, "score": 0.81}],
 "grid": ["??..#", …], "cell_cm": 5, "radius_cm": 150,
 "nearest": [325.3, 61.0], "clearest_deg": 180, "user": "admin", "ts": …}
```

Headings are degrees counter-clockwise from where the crawler faced at the
start. Manual control, a rejected turn or a lost body/ultrasonic sensor
aborts the scan. Limits and calibration:

- `turn_deg` (default 22.5) is an estimate: count the "turn left" steps
  for one full turn on your floor and set `turn_deg = 360 / steps`.
- Camera mounting (`[geometry]` in vision.toml, Ansible
  `picrawler_camera_*`): height and tilt are estimates. Put tape on the
  floor 30 cm and 60 cm in front of the standing crawler and adjust
  `tilt_deg` until `sensor/vision/floor` reports those distances straight
  ahead (MQTT debug page). The nearest visible floor is about 20 cm away;
  closer obstacles only the ultrasonic sensor sees.
- The map is only valid where it was made. Legged steps slip, so there is
  no position to merge scans into a room map. That needs a pose source
  (AprilTags with the camera, or a 2D lidar plus IMU); see section 13.

## 7. Vision service (camera + Coral TPU)

### 7.1 Responsibilities

- Is the **only process** that owns the camera and the Coral TPU.
- Uses `picamera2` to capture two streams simultaneously: a **main stream**
  for the video (e.g. 1280×720) and a **lores stream** at the
  model's input size (e.g. 300×300 or 320×320) for the TPU.
- Delivers the video as **MJPEG over HTTP**, only on `127.0.0.1`. Login,
  drawn boxes and everything for the browser are handled by the web-service
  (section 8).
- Publishes detections as **facts** under `sensor/vision/*`. What the
  robot does in response is decided by the arbiter (section 6).

### 7.2 Pipeline

```
picamera2 ─┬─ main  ─► MJPEG encoder ─► HTTP /stream.mjpg
           └─ lores ─► [newest frame] ─► TPU ─► post-processing ─► MQTT
```

- Stream and inference run in **separate threads**. If inference is
  slow or fails, the stream keeps running.
- Inference always fetches only the **newest** frame. There is no
  queue in which old frames pile up, hence no growing
  latency.
- Detections are published at a rate limited to at most 10 Hz. The crawler
  cannot react faster with its step cycles anyway.

### 7.3 Models (compiled for the Edge TPU, INT8)

| Mode | Model (starting point) | Result |
|---|---|---|
| `detect` | SSD MobileNet v2 or EfficientDet-Lite0 (COCO) | Boxes + classes (person, cat, sports ball, …) |
| `pose` | MoveNet Thunder on a cut-out around the person | 17 body keypoints of one person |
| `off` | – | stream only (face blurring still uses the TPU) |

One mode is always active. Switching reloads the model (measure duration on the
device). The start mode is set in `vision.toml`; switching is done via
`vision/mode`.

### 7.4 Topics

| Topic | Direction | QoS | Retain | Payload |
|---|---|---|---|---|
| `sensor/vision/detections` | vision → | 0 | no | `{"frame_ts": …, "objects": [{"label": "person", "score": 0.87, "box": [x0, y0, x1, y1], "bearing_deg": 12.3, "floor_cm": 85.0}]}` (box normalized to 0–1; bearing positive to the left; floor_cm from the box's bottom edge, null if cut off) |
| `sensor/vision/floor` | vision → | 0 | no | `{"frame_ts": …, "max_cm": 150, "near_cm": 20.7, "bands": [{"bearing_deg": 25.6, "cm": 61.0 or null}, …]}` (2 Hz, in every mode; null = floor free to max_cm; section 6a) |
| `sensor/vision/points` | vision → | 0 | no | `{"frame_ts": …, "max_cm": 150, "points": [[bearing_deg, cm, height_cm], …]}` (1 Hz with the depth model: per 8 x 8 pixel block of the depth map the median forward distance and height above the floor of what stands there, floor left out; the mapper's 3D voxels) |
| `sensor/vision/pose` | vision → | 0 | no | `{"frame_ts": …, "score": 0.7, "keypoints": [[x, y, score], …]}` (17 points, COCO order; in mode `detect` only while a person is or just was among the objects, in mode `pose` always) |
| `sensor/vision/status` | vision → | 1 | yes (LWT `offline`) | `{"status": "online", "tpu": true, "mode": "detect", "fps": 18.2, "inference_ms": 9.5, "face_ms": 5.3, "tpu_busy": 61.5, "inferences_hz": 29.0, "blur_faces": true, "faces": 1, "pose_ms": 5.8}` (`labels`: what a detector for at most 10 things knows, e.g. a duck's `["person", "duck"]`, else null; the agent then refuses to search for others; `pose_ms`: null while no poses are looked for; `tpu_busy`: share of the last status period spent in inference, objects + faces, in %; the Edge TPU has no utilization counter) |
| `sensor/vision/imprint` | vision → | 1 | yes | `{"objects": [{"name": "hammer", "views": 10}], "learning": null, "progress": null, "error": null, "available": true}` |
| `vision/imprint` | UI → vision | 1 | never | `{"id": "…", "action": "learn" or "forget", "name": "hammer", "ts": …}` |
| `vision/mode` | Arbiter/UI → vision | 1 | never | `{"id": "…", "mode": "pose", "ts": …}` |
| `vision/privacy` | UI → vision | 1 | never | `{"id": "…", "blur_faces": false, "user": "anna", "ts": …}` (web: switching off is admin only; a restart goes back to `[privacy] blur_faces` in `vision.toml`) |

Face blurring covers the faces the face model finds, the head from the
keypoints of the pose network, and the head end of every "person" the object
detector finds (top of the box, as tall as the box is wide; `[privacy]
blur_people`). With a single person whose face or keypoints are found, only
the head is blurred; that head end would be most of somebody close to the
camera. The face model misses faces that are
very close, tilted or cut off by the frame edge; the person detector still
finds those. Cells grow with the box (at most 8 across), so a face filling
the frame is not recognizable either.

Learned objects (show a thing, name it, learn) are operated on the admin page
(section 8.4). TinyCLIP turns ten views into vectors, stored in
`/var/lib/picrawler/vision/imprint.json` (no pictures). Next to the other
networks one cut-out per frame is compared; a hit joins
`sensor/vision/detections` with `"learned": true`, so boxes, the object log and
the agent's search ("such den Hammer") use it. The mapper leaves these hits
out, their boxes are too coarse for obstacles.

### 7.5 Behaviour in the arbiter

New rules, all with priority `goal` unless stated otherwise:

- **Follow me** (`detect`, label `person`, highest score):
  - Box centre more than 0.15 away from the image centre → `turn left` or
    `turn right`
  - otherwise, as long as the box height is < 0.5 → `forward`
  - otherwise → stay put
  - Person not seen for more than 2 s → `stop`
  - New command only once `state/motion` reports `idle` again. This way
    the queue is not flooded with commands.
- **Gestures** (`detect` or `pose`, `services/arbiter/gestures.py`): the
  person's own right wrist held still above the head for 0.6 s → `stand`, the
  left one → `sit`, both at once → nothing; a raised hand changing its sideways
  direction twice within 1.5 s → `wave`. In mode `detect` the vision service
  runs the pose network by itself while the object detector sees a person
  (`[pose] auto`, up to 3 s after the last one), on the person cut out of the frame: the one
  followed so far, else the largest. Meanwhile the pose gets every frame, objects
  run about 4 and faces about 6 times a second. Lengths count in shoulder widths, at
  least 3 frames each, and the hand has to come down before the next gesture.
  Only looked for while the body is idle and neither gamepad, scan, agent nor
  MCP is in charge (the robot's own steps would look like waving). Each one
  found is also published as `arbiter/gesture` for the object log. With the body
  service off they are found as well, with `"action": null` and a `reason`.
- **Search** (learned objects): turn slowly until the learned object is detected,
  then approach as in "Follow me".
- The ultrasonic stop (`safety`) always overrides all vision rules.
- `sensor/vision/status` is `offline` or `tpu: false` → all
  vision rules are considered "unknown" and trigger nothing.

### 7.6 Constraints

- **Software risk:** The official `pycoral` only supports up to
  Python 3.9, Raspberry Pi OS Bookworm has 3.11. Which path is taken is
  decided by spike M-V0 (section 11, `spikes/coral/`):
  1. Community build (e.g. `pycoral-pi5`)
  2. `tflite-runtime` or LiteRT with the Edge TPU delegate (`libedgetpu`),
     possibly with a separate Python via `uv`
  3. Inference in a container with an older Debian. The camera stays
     outside, and the frames are handed over locally (additional service).
- **Without TPU:** The service still starts, delivers the stream and reports
  `tpu: false`. No inference on the CPU as a silent fallback, so that the CPU
  stays free for motion and stream.
- **Power:** `libedgetpu` with standard clock instead of maximum clock. Measure consumption
  and voltage drops under load on the battery (servos + TPU +
  camera + stream simultaneously).
- **Privacy:** no recording by default, stream only on the LAN with
  login, no identification of persons.

### 7.7 Implementation status

- Implemented: modes `detect` and `off`, MJPEG stream on `127.0.0.1:8081`
  (`/stream.mjpg`, `/snapshot.jpg`), status every 2 s, detections limited
  to `max_rate_hz`. Default model: the Coral test model SSD MobileNet v2
  (COCO, 300×300), downloaded by Ansible.
- `pose` runs MoveNet instead of the object detector. Face
  blurring goes on, with the head from the keypoints in place of the person
  boxes: MoveNet only sees one person, so with several people a face the face
  model misses can stay visible, as in mode `off`. The depth grid goes on too,
  the arbiter's cliff stop needs it. Without a model (Hailo-10H) the mode is
  refused with an `error` and the old one stays.
- Learned objects (`imprint.py`) are no mode: they run next to objects and
  poses in `detect`. They need the Hailo; the Coral has no such model yet.
- The TPU route is not fixed yet (spike M-V0); `inference.py` tries
  pycoral, tflite_runtime and ai_edge_litert with the `libedgetpu` delegate.
  If none loads, the service streams and reports `tpu: false`.
- picamera2's `RGB888` is B, G, R in memory; the lores frame is flipped to
  RGB before inference.

## 8. Web interface (web-service)

Separate service `services/web/`, decoupled from the vision-service. Reason: the
vision-service should only own the camera and TPU, and admin functions such as
Bluetooth need different permissions than the camera. If the interface crashes,
stream generation and detection keep running, and vice versa.

### 8.1 Structure

```
Browser ──HTTPS─► web-service :443 ──┬─ /stream.mjpg ──► vision-service 127.0.0.1:8081 (Proxy)
   ▲                                 ├─ MQTT (user ui): sensor/#, state/#, status, event/#
   └──── Server-Sent Events ─────────┤                cmd/stop, remote/state, map/scan, vision/mode
                                     └─ bluetoothctl   ──► Bluetooth controller
```

- The vision-service now listens only on `127.0.0.1`. From outside, the
  stream is reachable exclusively via the web-service (with login).
- Live data (log, status, Bluetooth scan) goes to the browser via **Server-Sent Events**.
  This is simpler than WebSockets and sufficient, because
  commands from the browser arrive as normal POST requests.
- Technology: `aiohttp` (one package for HTTP, SSE and the stream proxy, also available as
  `python3-aiohttp` via apt), BlueZ via `bluetoothctl` (no extra Python
  dependency; arguments are passed as lists, MAC addresses validated), frontend as
  static HTML/CSS/JS **without a build step and without CDN**. The page must
  work without internet.

### 8.2 Pages

| Page | Role | Content |
|---|---|---|
| **Live** | viewer | Video, drawn boxes (toggleable), status bar (vision online/TPU/FPS/inference time, body status, gamepad connected), **emergency stop button** (always visible), live log of the latest events |
| **Log** | viewer | Object log with filter (label, time range, minimum score), CSV export |
| **Admin** | admin | Bluetooth (gamepads, speaker), vision mode, services, system |
| **System** | admin | Metrics of the last hour as tiles and line charts: CPU, load, temperatures (CPU, TPU), TPU busy (time in inference per second), memory, disks, network, Wi-Fi signal, battery, vision fps/inference, under-voltage (`vcgencmd get_throttled`) and kernel I2C timeouts (Robot HAT not answering). A sample every 5 s (`[metrics]` in web.toml), kept in memory only, pushed as SSE event `metrics` |
| **Videos** | admin | Recordings of the camera stream (MP4, faces blurred as in the stream), player, download, delete. The detections during a recording are kept next to it (`<id>.boxes.jsonl`, one line per change: video time `t` in s and the objects) and drawn over the video when played (toggleable); they can be rendered into the video later. Body keypoints and gestures are kept in `<id>.poses.jsonl` (lines with `keypoints` or with `gesture` and `action`, each with `t`) and drawn as a skeleton with the gesture as a caption, on the Live page too (toggleable). The map of the surroundings (`map/local`) is kept the same way (`<id>.map.jsonl`: the map shown at the start at `t` 0, then at most one map per `map_interval_s`, default 1 s) and shown next to the player in sync with the video (toggleable) |
| **Remote** | admin | Remote control: video with the driving tunnel (toggleable: the room the walking robot needs straight ahead, ending at the first thing in it that the echo or the depth grid reports; from `camera` in `sensor/vision/status`), virtual joystick (mouse/touch), WASD/arrow keys, a gamepad on the viewing computer (browser Gamepad API), action buttons, speed slider, big STOP. Sends stick facts on `remote/state` while a control is held |
| **MQTT** | admin | Debug view: topic tree of everything under `crawler/<id>/` (counts, retained marker, live flash) on the left, messages of the selected topic or subtree on the right (time with ms, QoS, size, JSON formatted), filter, pause, clear. Read-only, no publishing |

The browser draws the boxes onto a canvas over the video, using the data
from `sensor/vision/detections`. This keeps the stream unchanged, and no
second, edited video stream has to be encoded on the Pi. Recordings follow the
same idea: the MP4 is the stream as it was, the boxes are a separate track.

### 8.3 Object log

Detections arrive at up to 10 Hz. Writing one entry per frame
would be unreadable. The web-service therefore aggregates them into **sightings**:

- **Start:** A label is detected in 3 consecutive frames with
  score ≥ `min_score` (default 0.5).
- **End:** The label has not been detected for 2 s.
- Several objects with the same label count as one sighting; the count
  is recorded as `max_count`. There is no tracking of individual
  objects.
- Entries: `start`, `end`, `label`, `max_score`, `max_count`, `mode`
  (`detect`). Gestures from `pose` appear as separate entries
  (`gesture: wave`), as do body events (`event/rejected`, stops
  caused by the ultrasonic sensor).
- Storage in SQLite under `/var/lib/picrawler/web/log.db` (code default
  of `[log] path`; Ansible deploys the same path, see 8.6), retention
  by default 7 days or at most 10 000 entries.
- **No storing of images** (in line with 7.6 Privacy). There are no
  thumbnails either; a sighting is text only.

The aggregation lives in the web-service and not in the vision-service, because
the arbiter needs the raw per-frame data.

### 8.4 Admin functions

**Bluetooth** (gamepads and the speaker for the voice)
- Start/stop scan (runs at most 30 s), show found devices
  live, sort gamepads to the top based on the device class.
- Pair → trust (`Trusted`, so that the controller later reconnects
  by itself) → connect. For pairing, the web-service registers
  a BlueZ agent with `NoInputNoOutput`. This is sufficient for common gamepads
  (Xbox, PlayStation, 8BitDo).
- List of paired devices with status (connected, battery if reported),
  disconnect, remove.
- This includes a separate **gamepad-service** (`services/sensor_gamepad/`)
  that reads the connected controller via `evdev` and publishes under
  `sensor/gamepad/*`. Button mapping and priority: section 8.8.
- **Gamepad input** panel: live stick values and names of pressed buttons,
  to adapt the mapping to any controller.

**Vision**: switch mode (`detect`/`pose`/`off`) via
`vision/mode`; learned objects via `vision/imprint` (hold an object in front of the camera, assign a name,
learn, delete learned classes).

**Services**: status of all `picrawler-*` units, restart of individual services,
latest log lines from the journal.

**System**: CPU usage, load, memory, disk, CPU temperature, throttling
(`vcgencmd get_throttled`), memory per service (systemd `MemoryCurrent`),
refreshed every 2 s; shutdown and reboot (with confirmation dialog).
Shutdown makes the crawler sit down and draw its legs in first. The battery is shown in the
header of every page and as a tile on the live page.

**Metrics history**: no Prometheus on the Pi (RAM and SD card writes for a
single robot). The admin page reads `/proc` directly. For history over days,
install `node_exporter` on the Pi (~15 MB RAM) and run Prometheus/Grafana on
another machine that scrapes it.

### 8.5 Security

- **Login** with session cookie (`HttpOnly`, `SameSite=Strict`). Passwords
  as scrypt hash in `web.toml`, set via Ansible Vault.
- **Two roles:** `viewer` (video, log, emergency stop) and `admin` (additionally
  everything from 8.4). The emergency stop is available to every logged-in person.
- All modifying requests only via POST with CSRF token.
- LAN only. HTTPS optional with own certificate. Without HTTPS,
  password and cookie travel in plain text over the Wi-Fi. This is
  acceptable on your own network, but must be explicitly confirmed in the configuration (like
  `mosquitto_allow_plaintext_remote`).
- **Least privilege:** The service runs as its own user
  `picrawler-web` and gets only what it needs:
  - Group `bluetooth`, so that it may control BlueZ via D-Bus.
  - A **polkit rule** that allows exactly restart/status of the
    `picrawler-*` units as well as shutdown/reboot of the system.
    No `sudo`, no shell commands with input from the browser.
  - MQTT user `ui`: reads everything under the robot's prefix (for the MQTT
    debug page), writes only `cmd/stop`, `remote/state`, `map/scan`,
    `vision/mode`, `agent/ask` and its own status (`web/status`); see
    `services/common/topics.py`.
- Failed logins are rate-limited (e.g. 5 attempts per minute
  per IP).
- The login itself has a CSRF token (double submit: cookie
  `picrawler_login_csrf` from the login page plus a form field; the iOS app
  fetches the page first) and only accepts
  `application/x-www-form-urlencoded`: multipart is refused with 415 before
  aiohttp parses it (pre-auth multipart DoS, CVE-2026-111066 and
  CVE-2026-34516). aiohttp is pinned in the venv (`picrawler_pip_packages`),
  not taken from Debian's older `python3-aiohttp`. Every login outcome goes
  to the event log.

### 8.6 Configuration (`web.toml`)

```toml
[http]
listen = "0.0.0.0:443"
redirect_listen = "0.0.0.0:80"  # plain HTTP: 308 to HTTPS only (needs cert/key)
allow_plaintext = true          # confirm explicitly when running without HTTPS
vision_stream = "http://127.0.0.1:8081/stream.mjpg"

[users.admin]
role = "admin"
password_hash = "scrypt$…"      # from Ansible Vault

[log]
path = "/var/lib/picrawler/web/log.db"   # code default; dir owned by picrawler-web
min_score = 0.5
start_frames = 3
end_after_s = 2.0
retention_days = 7
max_entries = 10000
```

The log database lives in `/var/lib/picrawler/web/` on every install: it
is the code default and Ansible creates that directory (owner
`picrawler-web`, mode 0750) and writes the same path into `web.toml`.
Ansible deployments before this change wrote
`/var/lib/picrawler-web/log.db` (the web user's home); that old file is no
longer read and can be deleted, its entries expire after
`retention_days` anyway. `/var/lib/picrawler-web` stays the web user's
home.

### 8.7 Tests

- Aggregation into sightings: start after 3 frames, end after 2 s,
  short dropouts extend the sighting, `max_count`/`max_score`.
- Permissions: viewer cannot reach any admin route, POST without CSRF token is
  rejected, emergency stop works for viewer.
- Bluetooth with a fake BlueZ object: scan, pairing, pairing errors
  are shown instead of swallowed.
- Development on a Mac without a Pi: `python -m services.web --fake` delivers a
  test image instead of the stream and generates random detections.

### 8.8 Manual control (gamepad)

Decided: the gamepad takes **precedence over autonomy**, but stays below the
safety layer.

- `services.sensor_gamepad` picks up any device with two stick axes and
  joystick/gamepad buttons (deliberately loose, generic Bluetooth pads often
  report `BTN_TRIGGER`/`BTN_THUMB` instead of `BTN_SOUTH`). `device_name`
  narrows it down. It publishes facts only.
- The web remote page (section 8.2) is a second source on `remote/state`
  with the same stick convention plus an optional one-shot `action` and a
  `speed`. The freshest source drives. A source silent for 1 s counts as
  centered, so a closed browser tab stops the crawler after the current
  step (dead man).
- The arbiter's `Manual` behaviour turns them into goal commands, one at a
  time while the body is idle: stick up/down → `forward`/`backward`,
  left/right → `turn left`/`turn right` (threshold 0.5); with the gaits `auto`,
  `policy` and `trot` the stick is one `cmd/drive` whose speed and turn rate follow the
  push (dead zone 0.15), a diagonal is a curve; button edges →
  actions from `[manual] buttons`, `stop_button` → `cmd/stop`.
- While the pad was used within `hold_s` (3 s), `Wander` pauses.
- The obstacle stop keeps working. It has `when_motion = ["forward"]`, so it
  only fires while walking forward: in front of a wall the crawler can still
  turn or back away instead of being locked out by repeated stops.
- Tested pads: none on the device yet. SteelSeries Nimbus is the target; if
  its button names differ, read them on the admin page and set
  `picrawler_manual_buttons`.

## 8a. Voice and agent

Offline voice control and a language-model agent. Everything runs on the Pi;
an optional stronger model on a machine in the home network is used when it
is reachable. No internet.

```
USB mic ─► sensor_speech ─(sensor/speech/text)─► agent ─(agent/goal)─► arbiter ─(cmd/action)─► body
                                                  │ └──(cmd/stop, directly)─────────────────► body
           VAD + whisper.cpp                      │  Gemma 4 E2B (LiteRT-LM)
                                                  │  tools: walk, turn, do_action,
web UI ──────────(agent/ask)──────────────────────┤         stop, look, distance, search
                                                  └─(agent/reply)─► voice (Piper) ─► speaker
```

| Service | Job |
|---|---|
| `whisper` | whisper.cpp `whisper-server` on 127.0.0.1:8082, German, model loaded once |
| `sensor_speech` | USB microphone (PyAudio), energy VAD with adaptive noise floor, sends each utterance to whisper, publishes the text. Mutes itself while `voice/speaking` |
| `agent` | wake word filter, stop fast path, one request at a time, brains in order: `[remote]` (OpenAI-compatible, e.g. llama-server/Ollama on a Mac), `[litert]` (Gemma 4 E2B), keyword parser |
| `voice` | Piper TTS, plays replies with `aplay`: on the Bluetooth speaker (`[voice] bluetooth_speaker`, BlueALSA as A2DP source) while it is connected, else on the Robot HAT speaker (switches on its amplifier) |

Decisions:

- **Model:** Gemma 4 E2B via LiteRT-LM on the CPU (~1.4 GB RAM, ~9 tok/s
  decode, ~99 tok/s prefill per the Raspberry Pi benchmark). Native tool
  calling; LiteRT-LM runs the Python tool functions itself. Qwen 3.5 2B is
  the alternative (slower, tool calling not documented for LiteRT).
- **Speech-to-text: whisper.cpp**, not Gemma's audio input. Gemma 4 E2B
  accepts audio, but no Pi benchmark or LiteRT-LM audio documentation for
  the Pi was found; Google's own Pi demo uses a separate ASR.
- **Wake word in the transcript** ("Crawler, …") instead of a wake-word
  model: no extra model, whisper only runs when the VAD hears speech.
  Plain room talk is transcribed but neither acted on nor logged.
- **Stop never waits for the model:** "stopp", "halt" etc. trigger
  `cmd/stop` directly and drop queued requests.
- **Tools do the loops, the model decides:** `search` turns step by step
  until the label is detected; `walk forward` refuses below 20 cm. Movement
  goes to the arbiter as `agent/goal`, so manual control, the obstacle stop,
  the body's interlock and lockout stay in charge; while the agent is busy,
  wander pauses. A refused goal comes back on `arbiter/rejected` and the
  tool tells the model why.
- **CPU budget:** agent and whisper run with `Nice=10`, the agent with
  `CPUQuota=300%`, leaving a core for body, vision and the stream. Active
  cooling is required.
- **Language:** the model answers in the language of the request; fixed
  replies come from a table (`[agent] language = "de"`).

Topics: `sensor/speech/text` `{"text", "language", "duration_s", "asr_s"}`,
`sensor/speech/level` (1 Hz, dBFS: `{"rms_db", "peak_db", "noise_db",
"threshold_db", "speaking", "muted"}`, for the System tab and to tell a hung
microphone from silence), `sensor/speech/status`, `agent/ask` `{"text", "user"}` (web UI, admin),
`agent/reply` `{"text", "request", "source", "brain", "seconds"}`,
`agent/status` (retained, `busy`, `mission`), `agent/mission` (mission
start and end, for the event log), `voice/speaking` `{"speaking"}`,
`voice/status`.

Measured on the Pi (2026-12-05, `spikes/agent/`, no fan, 85-92 °C,
throttled): Gemma 4 E2B needs a median of **21 s per request** (time to
first token ~14 s, because every request re-processes the ~560-token prompt
of system text and tool schemas at ~38 tok/s; decode ~4 tok/s; 1.5 GB RSS).
Tool calls: 15 of 17 commands right; "schau nach oben/links" picks the
`look` tool instead of `do_action` (name clash), and after a successful
`search` the model sometimes walks on unasked. Vision keeps 15 fps while
the model runs and costs the model at most ~10 %; `CPUQuota=300%` costs
nothing measurable. Piper needs 0.6-2.4 s per reply. whisper "base"
needs 2.6-3.4 s per command at 24 % word errors (42 % with noise at
-30 dB); "small" has 16-18 % but needs 13-16 s, so base stays. End to end
that is about 26-28 s. The real agent service over MQTT
(body stopped, nothing moved) answers in 11-19 s, but the **first request
after start took 77 s** (lazy initialisation; a warm-up request at start
would hide it); the stop fast path replies and sends `cmd/stop` within
milliseconds. The KeywordBrain fallback gets 12 of 17 commands right but
turns "Wie weit ist das nächste Hindernis vor dir?" into `walk forward`
(`\bvor\b` matches before the distance pattern). Cloning a conversation that
already holds the prompt (`--reuse-prefix`) brings the median to 13.9 s,
with every second request at 5-8 s. FunctionGemma 270M is 4-5x faster
(first token ~3 s, 19 tok/s, 0.7 GB) but without a fine-tune on our tools
gets only 4 of 17 commands right. Fine-tuned on ~4000 synthetic German
commands (`spikes/functiongemma/`, 25 min on an M3) it gets 17 of 17 on the
Pi at 4.0 s per command including the German reply, but chats poorly and
has only been tested with the bench sentences; a candidate for a fast
command brain in front of Gemma 4. Still open: whisper's `--audio-ctx`, the
OpenAI-compatible brain (no server configured) and the tests that need
movement ("such die Katze" until found, "stopp" within one frame). Fit a
fan before tuning anything else.

## 9. Configuration (`body.toml`)

```toml
robot_id = "1"

[mqtt]
host = "localhost"
port = 1883
username = "body"
password_file = "/etc/picrawler/mqtt/body.pass"
tls = false

[executor]
queue_max = 8
lockout_s = 1.0

[watchdog]
heartbeat_timeout_s = 1.0
sit_after_disconnect_s = 5.0

[battery]
low_v = 7.0          # 2S Li-ion: warn below this
critical_v = 6.6     # sit down and refuse motion below this
hold_s = 20.0        # a level must hold this long before it changes
# channel = "A4"     # robot_hat ADC channel of the voltage divider

[limits]
steps_max = 10
actions = ["stand", "sit", "fold", "forward", "backward", "turn left", "turn right", "wave", "push up", "dance",
           "look left", "look right", "look up", "look down", "nod", "shake head", "excited"]
```

## 10. Tests

- **Executor** (without hardware, with `tests/fake_board.py`): order,
  abort by higher priority between frames, upper limit of the
  queue, lockout period, errors in the worker, `shutdown` sits down.
- **Schema**: all rejection reasons from 4.3.
- **Adapter**: with a fake MQTT client: ignore retained commands,
  heartbeat timeout, connection loss, dedupe.
- **Integration** (optional, local Mosquitto): message to
  `sensor/ultrasonic/distance` with `cm = 5` → stop within one
  frame duration.
- **On the device**: the reaction time of a stop at `speed` 40/70/100, from
  publishing `cmd/stop` to `state/motion` idle (2026-12-24, classic gait
  forward): median 233/183/61 ms, longest 567/289/65 ms (4, 4 and 3 stops).
  That is at most one frame (604/307 ms at 40/70; the servos' limit at 100).

## 11. Milestones

As of 2026-12-25. ✅ = accepted, seen working on the robot where the acceptance
asks for it. 🔧 = built and covered by tests, the acceptance on the robot is
(partly) open. ⏸ = on hold. ⬜ = not started.

| # | Content | Acceptance | Status |
|---|---|---|---|
| M1 | `iter_action`, `MotionExecutor` | Existing tests green, executor tests green, `do_action` behaves unchanged | ✅ |
| M2 | `services.body`: adapter + schema + watchdog | Adapter tests green, body service starts without movement, stop via MQTT works on the device | ✅ Done (2026-12-25): stops from the web UI, the CLI and the HAT button arrived (2026-12-18), reaction time measured (2026-12-24, section 10), and on a restart while sitting the legs stayed still, the body starts in the pose it ended in (services/body/pose.py). Not looked at: a restart from the mirrored sitting pose, after an odd number of steps |
| M3 | `services.arbiter` + `services.sensor_ultrasonic`, optional `[wander]` | Robot walks forward and stops in front of an obstacle (< 15 cm) | ✅ Done (2026-12-24, classic gait, speed 60): three runs at a cardboard box, stopped by itself at 12.5, 14 and 13 cm |
| M4 | Further sensors / external control | New sensor connected without changes to `picrawler/` | ✅ Gamepad, IMU, HAT buttons and speech were added without touching it |
| M-V0 | Spike Coral software (independent of M1–M3, can start immediately) | SSD MobileNet v2 runs on the TPU on the target Pi, measured inference time and chosen installation path are recorded here | ✅ About 6 ms per frame alone, 21 ms in turn with faces, pose and depth (changing networks costs about 15 ms). Installed by the Ansible roles `pcie` and `coral`: gasket driver, `libedgetpu` 16.0tf2.19.1, `ai_edge_litert`. Benchmark: `spikes/accel/` |
| M-V1 | Spike LiteRT on the Pi 5 GPU (`spikes/gpu/`) | Decided whether models move to the GPU | ✅ Answered: with Mesa 26.2.7 Dawn rejects V3DV (no `*ArrayDynamicIndexing`) and falls back to llvmpipe on the CPU, 25-35x slower than XNNPACK. Nothing is moved to the GPU |
| M-V2 | Depth from the camera as a ToF stand-in (`spikes/depth/`) | Depth grid on the robot without slowing the detection below the gestures' needs | 🔧 Runs on the TPU, 53 ms, about twice a second. Measured 2026-12-24: 27 cm for a box at 80 cm (ultrasonic: 78.6 cm), not usable there; the echo anchor is dropped when both differ by more than half. Open: fix the scale, measure again |
| M5 | vision-service: stream + `detect` + status | Stream in the browser with login, detections under `sensor/vision/detections`, stream keeps running when the TPU is unplugged | 🔧 In daily use: 15 frames/s, 6-7 detections/s, faces blurred. Open: the stream without the TPU |
| M6 | Follow me | Crawler follows a person, stops after 2 s of loss and at an obstacle | 🔧 Built as the agent's mission `follow` ("folge mir"). A learned policy for it exists in simulation (`learned_locomotion/follow`). Open: never tried on the robot, needs M3 |
| M7 | `pose` gestures + imprinting | Raise right arm → stand up, left arm → sit down, wave → wave, learned object is found | 🔧 All three gestures were recognized on the robot (48 on 2026-12-19). Open: the better pose network of the same day with a person in front of it; learned objects are built (2026-12-23) and wait for a try with real things |
| M-W1 | web-service: login, live page, object log, emergency stop (can be developed independently of M5 with `--fake`) | Sighting tests green, stream and log in the browser, emergency stop stops the crawler, viewer cannot access admin pages | ✅ Done (accepted 2026-12-25). In daily use: login, stream, log. Roles checked on the robot on 2026-12-19 (installed code, separate test instance): a viewer gets none of the admin pages and calls, without login nothing opens. Emergency stop pressed three times during a search (2026-12-24): the robot stood each time, but the mission walked on after two of them, fixed in the agent. Repeated with the fix on 2026-12-25, legs hanging free: the search mission (policy gait) and a row of turns started by the language model (classic gait) both ended at the stop, no leg moved again until the next command |
| M-W2 | Admin: Bluetooth, vision mode, services, system + gamepad-service | Controller can be paired via the page and reconnects by itself after reboot, crawler controllable via gamepad, ultrasonic stop also takes effect then | ✅ Done (accepted 2026-12-23) |
| M-A1 | Voice and agent: sensor_speech, whisper, agent (Gemma 4 E2B), voice | "Crawler, such die Katze" turns until a cat is detected and answers by voice; "stopp" stops within one frame; latency and tool-call accuracy recorded here | 🔧 Answers questions and turns on command on the robot; 1.1-1.5 s for a simple command, about 5 s with a movement (FunctionGemma instead of Gemma 4, 49/50 on new sentences). Open: searching for the cat, "stopp" while walking |
| M-A2 | Wake word "Roboter" (`services/sensor_speech/wake.py`) | Heard from 2-3 m, no false wakes in an hour of room sound | 🔧 43 of 50 calls on the held-out test, 30 of 50 under servo noise; 3 wakes in 65 min of room sound. Retraining with 14 labelled calls did not help, more calls are needed (`spikes/wakeword/`) |
| M-A3 | Missions and MCP server: patrol, explore, go to a room; robot tools for an MCP client | A mission ends by itself and on "stopp"; an MCP client drives within its scope | ✅ Done (accepted 2026-12-23) |
| M-N1 | Map while moving (`services/mapper`), rooms, routes | A saved room is recognized again, the robot finds the way back | 🔧 Built with tests. Blocked: the IMU does not answer on I2C on the robot (2026-12-19), the mapper waits for it |
| M-H1 | Fusion HAT+ next to the Robot HAT, smaller Pis with fewer features | Same code and Ansible playbook on both boards and on a Pi 4 | 🔧 The robot runs on the Fusion HAT+. Open: the full stack on a Pi 4 |
| M-H2 | Hailo-10H in place of the Coral (`docs/hailo-10h.md`) | Objects, faces, pose and depth at least as fast as on the Coral | 🔧 Runs on the robot with HailoRT 5.5.0, next to a language model: objects 30 ms, faces 28 ms, pose 20 ms, depth on. Open: compare the depth's distances with a tape measure |

Next, in this order: the acceptance runs of M7, M-A1 and M6 on the robot,
IMU on I2C (M-N1).

## 12. Hardware (decided)

- **Raspberry Pi 5, 8 GB.** No H.264 hardware encoder, hence MJPEG for
  the stream (section 7).
- **Pineboards HatDrive! AI**: M.2 NVMe (2230/2242) plus an M.2 E-key
  slot for the Coral, behind an ASMedia PCIe Gen 2 switch on the Pi's
  single lane.
  - **Coral Dual Edge TPU** in the E-key slot. Each of its two TPUs needs
    its own PCIe lane; the HatDrive passes one, so expect **one usable TPU**
    (`/dev/apex_0`). One is plenty here (~10 ms per frame at ≤ 10 Hz).
    Using both would need the Hat AI! Dual (no NVMe).
  - Coral setup: 4K-page kernel, `dtparam=pciex1`, gasket driver, udev rule
    (group `apex`, the user `picrawler` is in it). See `spikes/coral/`.
  - **Not booting from the NVMe** behind the switch: the system stays on the
    SD card. (Bootloaders from 2024-10-21 on are said to boot behind some PCIe
    switches, see `hardware/compute_board/README.md`; not tried here.) The `storage` Ansible role moves everything that writes or is
    large to the NVMe: `/opt/picrawler` (code, venv, whisper.cpp, Piper),
    `/var/lib/picrawler` (models, calibration, agent cache, and the web
    object log in `/var/lib/picrawler/web/log.db`),
    `/var/lib/picrawler-web` (home of the web user), the journal, Mosquitto data,
    the apt cache and the swap file; `/tmp` goes to RAM. The SD card keeps
    `/`, `/boot`, `/etc`, `/usr`. Robot units have `RequiresMountsFor`, so
    without the NVMe they do not start instead of writing to the SD card.
  - Next step if power cuts become a problem: read-only root on the SD card
    (overlay), now possible because nothing robot-related writes there.
- **Original PiCrawler camera module** via the Pi 5 adapter cable
  (22-pin to 15-pin), accessed via libcamera/`picamera2`.
- **Battery**: two Li-ion cells in series (2S, 6.0-8.4 V) on the Robot HAT,
  measured on ADC A4 through a 20k/10k divider (V = A4/4095 x 3.3 x 3;
  `get_battery_voltage()` is avoided, it is broken in some robot_hat
  versions). The **body service** reads it every 5 s while holding the same
  lock the executor holds for servo frames, because both talk to the HAT's
  microcontroller over I2C and must not interleave. It publishes
  `state/battery` (median of the last readings, charge from a 2S Li-ion
  curve). Levels change only after holding 20 s, so the sag while walking
  does not count: `low` below 7.0 V (warning), `critical` below 6.6 V (sit
  down, refuse motion commands except stop). Charge percentages are rough;
  check the voltage against a multimeter once.
- **OLED status display**: AZDelivery 0.96" 128x64, SSD1306, I2C address
  0x3C, on the Robot HAT's I2C bus (no conflict with the HAT at 0x14).
  `services.display` reads `/proc` and `/sys` only (no MQTT, so it also helps
  when everything else is down): header with Wi-Fi bars, the full IP
  alternating every 3 s with the CPU temperature (kept on screen from 75 °C,
  marked HOT) and a Bluetooth icon (crossed out = off/no adapter, plain = on,
  inverted = device connected; from `/sys/class/bluetooth` and rfkill);
  below, bars for CPU (all cores), RAM, SD card and NVMe (when mounted).
  With MQTT (user `display`, reads only `state/battery`) a battery bar comes
  first; a critical battery keeps "BATTERY LOW" on screen. When the NVMe
  is mounted, SD card and NVMe share the last row as two half bars.
  Thresholds (`picrawler_display_thresholds`, default CPU 80/95 %, RAM
  80/92 %, storage 80/95 %, battery 20/5 % or the body's low/critical
  level, temperature 70/80 °C) show as icons because the display has no
  colors: no icon = ok, outlined warning triangle = warning, triangle
  flashing filled/outlined = critical; the temperature is inverted from the
  warning level and flashes when critical.
- **Boot and shutdown splash**: the robot from the project artwork
  (1 bit, white shell lit, amber parts dithered, 50 px high, centered) with
  a blinking state icon below it, ↻ while booting and ⏻ while shutting
  down. A standard-library-only script on the SD card
  (`/usr/local/lib/picrawler/oled-splash.py`) writes pre-rendered frames
  (icon on / off, rendered by Ansible with `services.display.splash`)
  straight to `/dev/i2c-1`:
  - `picrawler-splash.service` starts right after the i2c-dev module loads
    (`DefaultDependencies=no`, before `sysinit.target`), long before the
    NVMe and the robot services, and blinks until the display service
    starts (`Conflicts=`) or for 3 minutes at most.
  - `picrawler-splash-shutdown.service` starts at halt/poweroff/reboot once
    the display service has stopped and blinks until systemd terminates it
    at the very end. On a power-off the display then goes dark (the Pi 5
    keeps feeding it); on a reboot the logo stays visible throughout.
  - A missing display never fails the boot. Bootloader and the first kernel
    seconds cannot be shown without a kernel framebuffer driver; not done.
- **Wi-Fi hotspot fallback** (`network` role): at home the Pi joins the
  known Wi-Fi. If none is connected 45 s after boot (later: 20 s after
  losing it), `picrawler-netwatch` brings up the NetworkManager profile
  `picrawler-hotspot`: SSID `PiCrawler-<robot_id>`, WPA2 with
  `vault_hotspot_psk`, 2.4 GHz channel 6, shared IPv4 with DHCP, the Pi at
  **10.42.0.1** (web UI `https://10.42.0.1`). While nobody is
  connected, every 10 minutes it takes the hotspot down and lets
  NetworkManager try the known networks for 40 s; with a phone connected it
  never switches. State in `/run/picrawler/network.json`: the OLED shows a
  radio-mast icon and the hotspot IP, the admin page a Network tile.
  Robustness against the Pi's brcmfmac chip: Wi-Fi power saving is off
  (NetworkManager drop-in, plus `iw` at netwatch start and after every
  reset); "connected" only counts if the default gateway answers a ping
  (silent for 60 s = lost); a lost connection first gets a radio reset, a
  second failure in the same spell reloads the driver (`modprobe -r
  brcmfmac`). The journal is kept across reboots (`Storage=persistent`,
  200 MB) so an outage can be traced afterwards.
  Bluetooth PAN was considered and rejected: ~1-2 Mbit/s is too little for
  the video stream.
- **iPhone/iPad app** (`apps/ios`, SwiftUI): remote control in the look of
  the web Remote page, same HTTP API (login, CSRF, `/api/remote`,
  `/api/stop`, SSE, MJPEG). Finds the robot via Bonjour (`_picrawler._tcp`,
  announced by avahi) or joins its hotspot (`NEHotspotConfiguration`);
  accepts certificates from the robot's local CA once that is installed,
  else pins the certificate on first use.
- Open: whether the HatDrive! AI and the Robot HAT fit together
  mechanically, and the extra power draw of the NVMe on battery.
- **Tailscale** (`tailscale` role, off by default via `tailscale_enabled`):
  joins a tailnet with an auth key (`vault_tailscale_authkey`) and, when
  `tailscale_serve_enabled` (default on), runs `tailscale serve` to
  terminate TLS for `services/mcp` on its tailnet MagicDNS name, proxying
  to the loopback port (`picrawler_mcp_listen: "127.0.0.1:8090"`, then the
  MCP server speaks plain HTTP; tailnet port 8090, because the web UI has
  443) - satisfies `check_listen`'s loopback-or-TLS rule without the local CA, and gives an MCP client (e.g. Claude Code) stable
  reachability from outside the home LAN without port forwarding. The separate
  3D reconstruction server (`deploy/reconstruct/`) benefits the same way if
  it also joins the tailnet, though its own TLS is not enforced in code.
  **Two manual, one-time steps outside Ansible's reach, do these in the
  Tailscale admin console before (or right after) the first run:**
  1. **HTTPS Certificates** must be turned on for the tailnet (Settings ->
     HTTPS Certificates) before `tailscale serve --https` can issue a
     cert; without it the role's `tailscale serve` task fails with
     "Serve is not enabled on your tailnet" and a one-time confirmation
     link that must be opened in a browser.
  2. `tailscale serve` itself needs an "operator" set for the non-root
     user that will manage it afterwards, run once as root:
     `tailscale set --operator=<user>` - otherwise even that user gets
     "Access denied: serve config denied" and is told to use `sudo`.
  Both were hit and resolved this way while verifying the reconstruction server's
  reachability over Tailscale Serve (`deploy/reconstruct/README.md`); expect
  the same two prompts the first time this role runs against the robot.

## 13. Open questions

- How long does a frame actually take at typical `speed`? This determines
  whether the reaction time of a stop is sufficient.
- Should Home Assistant or similar be connected in addition to the own web interface (section 8)?
- Does the SteelSeries Nimbus pair with BlueZ and show up in evdev? If not,
  any other Bluetooth pad works with the same code (section 8.8).
- How long does a model switch (`detect` ↔ `pose`) take on the TPU?
- How many degrees does one "turn left" step turn on a real floor
  (`[scan] turn_deg`)? Camera height and tilt for the floor edge?
- Does the floor edge hold up on the real floors (color/texture), or is
  a monocular depth model (MiDaS small, Depth Anything V2 small) needed?
- Room map: AprilTags with the existing camera for the pose, or a 2D
  lidar (e.g. LD06) plus IMU (e.g. BNO085)? Either feeds a `mapper` service
  without changes to body or arbiter.
- Do the HatDrive! AI and the Robot HAT fit together mechanically, and how
  much does the NVMe add to the power draw on battery (section 12)?
