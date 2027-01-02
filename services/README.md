# Services

Each service is its own process, started with
`python -m services.<name> --config <file>.toml`. On the Pi, systemd does
this (units from `deploy/ansible`). Background: `docs/target-architecture.md`
and the blog post [PiCrawler: Physical AI on the Raspberry Pi – Architecture of an Autonomous Robot](https://bernd-zuther.de/en/blog/2026/12/21/picrawler-physical-ai-raspberry-pi-architecture-autonomous-robot/).

Blog posts on single services:

- `services.body` and the broker ACL: [Part 2: A Wire to the Outside World – MQTT, Broker ACL, and the Body Service](https://bernd-zuther.de/en/blog/2026/12/23/picrawler-part2-mqtt-broker-acl-body-service/)
- `services.arbiter`: [Part 3: Who Decides? The Arbiter, Its Rules, and the Priority Chain](https://bernd-zuther.de/en/blog/2026/12/24/picrawler-part3-arbiter-rules-priority-chain/)
- `services.agent`: [Part 4: From a Spoken Command to agent/goal – the Agent Service](https://bernd-zuther.de/en/blog/2026/12/26/picrawler-part4-agent-service-voice-control/)
- the offline language model of `services.agent`: [LiteRT-LM and Gemma 4 E2B: How a Language Model Runs Offline on a Raspberry Pi](https://bernd-zuther.de/en/blog/2026/12/27/litert-lm-gemma-4-e2b-language-model-raspberry-pi/)
- `services.vision` and `services.mapper`: [Part 5: What the Robot Sees – the Vision Service, the Edge Accelerator, and the Local Map](https://bernd-zuther.de/en/blog/2026/12/28/picrawler-part-5-vision-edge-accelerator-local-map/)
- `services.web`: [Part 6: Command Center – System Tab, Recordings, and Bluetooth Audio](https://bernd-zuther.de/en/blog/2026/12/29/picrawler-part-6-command-center-system-tab-recordings-bluetooth/)
- the security of `services.web` and the Pi: [Part 7: A Real Pentest of the Command Center](https://bernd-zuther.de/en/blog/2026/12/30/picrawler-part-7-pentest-of-the-command-center/)
- `services.sensor_speech` and the command model of `services.agent`: [Part 8: Two New Ears and a Faster Brain – Vosk, Whisper, and a Fine-Tuned FunctionGemma](https://bernd-zuther.de/en/blog/2026/12/31/picrawler-part-8-vosk-whisper-functiongemma/)

| Service | Job | MQTT user |
|---|---|---|
| `services.body` | the only process with access to the servos: validates commands, `MotionExecutor`, watchdog, obstacle interlock; learns from resting voltages how fast the battery drains standing and walking and publishes the minutes left in `state/battery` (`drain_pct_min`, `minutes_left`; kept in `/var/lib/picrawler/body/battery.json` on the NVMe; shown as Runtime on the live page, missions stop below `min_battery_minutes` of walking) | `body` |
| `services.arbiter` | sensor readings and requests → commands: rules, heartbeat, gamepad/remote, look-around scan (local map), agent goals, optional "wander". Safety rules from the config: obstacle stop, tipped over, nose dipping while walking forward (`picrawler_nose_down_deg`), the floor ending ahead in the camera's depth grid (`cliff_stop`, `picrawler_cliff_stop_cm`; a guess from the image, no cliff sensor) | `arbiter` |
| `services.sensor_ultrasonic` | measures and publishes the distance | `sensor-ultrasonic` |
| `services.sensor_imu` | BNO085 9-DOF IMU: roll, pitch, yaw, tilt, gyro, acceleration, `bump_ms2` (a jolt against walking forward beyond the gait's shaking; the arbiter's `bump_stop` stops on it, `picrawler_bump_stop_ms2`) (off by default) | `sensor-imu` |
| `services.sensor_current` | INA226 module in the battery's plus wire: current (mean and peak), voltage, watts, mAh used and charged (`sensor/current/reading`, 5 Hz); looks for the module itself. System tab, `picrawler current`, `picrawler status`, columns `pack_a`, `pack_a_max`, `pack_w`, `pack_v`, `out_mah`, `in_mah` of the battery log. Wiring: `docs/wiring.md` | `sensor-current` |
| `services.sensor_hat` | the board's buttons as facts (press, release, long press; Robot HAT: USR and RST, Fusion HAT+: USR), its LED as status light (off by default) | `sensor-hat` |
| `services.sensor_gamepad` | reads any Bluetooth/USB gamepad via evdev, publishes both sticks, D-pad and buttons (raw HID for pads whose D-pad evdev misses, e.g. the Nimbus) | `sensor-gamepad` |
| `services.vision` | camera, MJPEG stream on 127.0.0.1:8081 with faces blurred before encoding (also the head end of "person" detections, for faces the face model misses; blanked if face detection fails), object detection on the Coral (with bearing and floor distance), free floor ahead for the local map; with `[depth]` an 8 × 8 depth grid (`sensor/vision/depth`): scale from the floor, anchored to the ultrasonic echo when it fits (`echo_anchor`), floor pixels that do not fit left out (a step down must not bend the plane), and `drop`/`drop_cm` where the floor ends | `sensor-vision` |
| `services.web` | login, live video with boxes and a face-blur switch (off: admins only), video recording to MP4 with a Videos tab (admins only; detections, body pose and gestures are kept next to the video and drawn over it), System tab (last hour of CPU, temperatures, TPU busy, memory, network, battery voltage and current, vision, microphone level, under-voltage and Robot HAT I2C timeouts; in memory only), Speech tab (admins only: play archived utterances, correct the transcript or mark noise, export labelled WAVs as ZIP with manifest.jsonl), object log, emergency stop, agent input, admin (Bluetooth, vision mode, services, metrics), MQTT debug page | `ui` |
| `services.sensor_speech` | USB microphone (plus the Fusion HAT+'s, `[sensor] microphones`: every one is transcribed, per utterance the most confident wins, `mics.py`; retained `config/microphone` forces one, or with `off` releases the microphone for other recording tools: Speech page, "Release microphone"), voice activity detection, Vosk (word list of the command model) or whisper.cpp → text; wake word "Roboter" heard on its own (`wake.py`: openWakeWord model from `spikes/wakeword` via onnxruntime, confirmed by Vosk; `sensor/speech/wake` at once, the utterance gets `"wake": true`; `[sensor] wake_model`, empty = off); level once a second, restarts when the microphone delivers nothing (`stall_s`), optional WAV + JSON archive of utterances (`record_dir`) | `sensor-speech` |
| `services.agent` | offline language model (Gemma 4 E2B via LiteRT-LM) with robot tools; asks the arbiter for movement; keyword parser as fallback | `agent` |
| `services.llm` | one language model on the Hailo-10H for small talk and camera pictures (Qwen3-VL-2B, Ollama-style `/api/chat` on localhost:8000), loaded once and kept; the agent's `see.py` asks it to add to what the object detector recognized ("was siehst du?": the detector leads, the model only guesses along), for a second look at an unsure find and for things the detector does not know. Replaces hailo-ollama with `picrawler_llm_vision` (on by default; its answers are not measured on the robot yet) | none |
| `services.mcp` | MCP server for Claude Code & co. in the LAN: the agent's robot tools over HTTPS with bearer tokens; movement goes through the arbiter like the agent's (off by default) | `mcp` |
| `services.voice` | speaks the agent's replies with Piper, on a Bluetooth speaker (BlueALSA) while connected, else the Robot HAT speaker | `voice` |
| `services.display` | 128x64 I2C OLED with modes switched by a short press of the HAT's RST button: status (Wi-Fi, IP/temperature, Bluetooth, bars for battery, CPU, RAM, SD, NVMe), network (QR code to the web UI), voice (last heard and answered), temperatures, off; the robot with a microphone while the agent listens or thinks; the power-off countdown | `display` (battery, agent, speech, buttons, power state) |
| `services.mapper` | live map while the crawler moves (`map/world`): heading from the IMU (drift learned while standing), distance from the walking steps, corrected by echoes toward a wall, the camera's floor motion and fitting look-around scans to the map (echoes, floor edges and the depth grid's obstacles up to 1.2 m); ultrasonic, floor edge and camera depth drawn into a fading grid; waits while there is no IMU. Learns the step length unnoticed from standing echoes before and after straight walks (`picrawler calibrate` or "kalibrieren" does such walks on request), keeps it, the map and camera places in `/var/lib/picrawler/mapper/state.json` on the NVMe (never written while the NVMe mount is missing) and continues the saved map after a restart once the camera recognizes a place (Wi-Fi fingerprint as veto). A walk the legs made but the echo and the floor flow say hardly moved counts as held back (a cable, a chair leg the ultrasonic misses): an obstacle goes in front and `map/blocked` tells. Stair edges from the depth grid and jolts the IMU feels while walking forward are drawn as obstacles. Back at a place the camera saw earlier on the way (3 m or more walked since), the pose is set back to it: the drift is gone (shown as "known place" fixes on the remote page). Rooms: "erkunde die Küche" explores and names it, "das ist die Küche" names the room it stands in, "erkunde die Wohnung" explores everything reachable (`home_bound_cm`) and splits the floor at doorways into rooms ("Raum 1", … until named there), "geh in die Küche" walks there over known floor (`map/route`), "welche Räume kennst du" lists them; `map/rooms` (retained) has the rooms and the current one, usable after a restart once a place was recognized. Recognized objects that stay put (chair, sofa, table …) are drawn as obstacles at their floor distance and kept as named landmarks. While the agent's `explore_room` mission runs ("erkunde den Raum") the grid does not fade and `map/frontier` names the nearest reachable edge of the unknown; the result is kept as `map/room` (Room map on the remote page). Meanwhile the camera's depth point cloud (`sensor/vision/points`, 32 × 32 points per frame from the same depth map as the 8 × 8 grid, once a second, `picrawler_vision_depth_points_rate_hz`) is collected as 5 × 5 × 5 cm voxels, kept when seen at least 3 times: the Room map's **3D** button shows them as a simple model of the room (drag to turn), **.obj** downloads it. The camera only sees about 30 cm high at 1.5 m, so the model shows the lower part of the room | `mapper` |
| `services.power` | hold the HAT's RST button 3 s: stop and sit down, then power the Pi off (its own user, the only one besides the web UI that polkit lets power off) | `power` |
| `services.cli` | `picrawler` on the Pi for SSH sessions: status (services, hardware, battery, network, microphone), logs, restart, stop, single actions, keyboard driving, chat with the agent, live MQTT, `current` (what the battery delivers), `memory` (RAM per service from systemd cgroups: current, peak, anon, file), `battery-log` (CSV of raw pack voltage, the HAT's power_supply values, Pi 5 PMIC draw, motion and gait; `--poweroff-below` ends an idle discharge test before the cells run flat; `picrawler-battery-log.service` runs it all the time, one file per day in `/var/lib/picrawler/battery`); run by the login user | `cli` |
| `services.common` | config, MQTT connection, message validation, broker ACL (`topics.py`) | – |

The logic of each service lives in a class without networking
(`BodyAdapter`, `Arbiter`); `__main__.py` only connects it to MQTT. That is
why all tests run without a broker and without hardware:
`python3 -m unittest discover -s tests -t .`

## First test on the Pi (by hand)

Prerequisite: Ansible has run once (`picrawler_services_start: false`).

```bash
sudo -u picrawler -s
cd /opt/picrawler/src
V=/opt/picrawler/venv/bin/python

# 1. Body alone: the servos move to the start position, then no movement
$V -m services.body --config /etc/picrawler/body.toml

# 2. In a second terminal: arbiter and sensor
$V -m services.arbiter --config /etc/picrawler/arbiter.toml
$V -m services.sensor_ultrasonic --config /etc/picrawler/sensor-ultrasonic.toml
```

Watch the traffic (password from `/etc/picrawler/mqtt/arbiter.pass`):

```bash
mosquitto_sub -h 127.0.0.1 -u arbiter -P "$(cat /etc/picrawler/mqtt/arbiter.pass)" -t 'crawler/#' -v
```

Hold a hand in front of the sensor: `cmd/stop` with `"reason": "obstacle"`
appears.

To try wandering: set `enabled = true` under `[wander]` in
`/etc/picrawler/arbiter.toml` and restart the arbiter (permanently via the
Ansible variable `picrawler_wander_enabled`). The crawler walks forward,
turns away below `clear_cm` and stops below 15 cm. **The first time, keep
your hand on the emergency stop:** `Ctrl+C` in the body terminal makes it
sit down.

If everything works, set `picrawler_services_start: true` in Ansible.

## Web UI

On the Pi: `https://<pi>/` (port 443; `http://<pi>/` on port 80 only
redirects there, nothing is served over plain HTTP). The unit may bind
these two ports via `CAP_NET_BIND_SERVICE` and gets no other privilege.
Install the robot's CA once per device (see "Certificates" below), then
there is no browser warning.
Away from home the Pi opens its own Wi-Fi `PiCrawler-1` (password from the
vault); connect your phone and open `https://10.42.0.1`. The OLED shows
the address.
Users come from `picrawler_web_users` in Ansible; create a password hash with

```bash
python3 -m services.web.hashpw
```

The log page also keeps an event log (same database, 7 days): stops,
refusals by body and arbiter, battery warnings, gestures, sentences with the
wake word as they were understood, agent requests with their answer, mission ends (status, reason, steps, duration), MCP tool calls
and lockouts, services going on- or offline, takeovers by gamepad or web
remote (with the user) and power-off by button. Filter by label. Room
talk, camera frames and raw MQTT traffic are not stored.

Roles: `viewer` sees video and log and may press STOP, `admin` additionally
gets the admin page. `Esc` on any page also sends a stop.

Remote control: the "Remote" page (admin) has a joystick, WASD/arrow keys,
action buttons and a speed slider, and also takes a gamepad plugged into
the computer you browse from. It only moves while you hold a control. With the
gaits `auto`, `policy` and `trot` the push counts: a little is a small correction, a
diagonal is a curve, a turn key gets stronger while held. `classic` and `climb`
only know whole steps in four directions.

### Walking gaits

`auto` is meant for every day, once its learned gait (v10, first walks on 2027-01-02) has proved itself on the robot;
until then `classic` is the default. `classic` (SunFounder's frames) is the fallback: the
body takes it by itself when the network does not load. `auto` walks and turns with
the learned gait. In front of a door sill the ultrasonic hears an obstacle and it
all but stops; whoever keeps pushing the stick straight on for a second (nearer than
24 cm, `[manual] climb_below_cm`) gets the classic
steps that lift the feet over it, 14 more after the sensor stopped hearing the sill, then the
learned gait goes on. At 8 cm the body stops them too, so a wall stays a wall. Missions
and voice commands never climb: the sensor cannot tell a sill from an obstacle.
For tests there are `policy` (`auto` without climbing), `trot` (its step without the
network) and `climb` (always the climbing steps).

Pairing a controller: Admin → "Search", put the pad into pairing mode,
"Pair". The "Gamepad input" panel shows the button names for
`picrawler_manual_buttons`.

## IMU (BNO085)

Installed by default (`picrawler_imu_enabled: false` leaves it out). The
service detects the module itself: it looks for a BNO08x at 0x4A and 0x4B
(`address = "auto"`) and reports the status `absent` until one answers,
checking again every 30 s, so a module plugged in later needs no deploy.
The MQTT password comes from `vault_mqtt_password_sensor_imu` if set, else
Ansible generates one in `credentials/`. While it runs, the look-around
scan takes its headings from the IMU's yaw. Publishes
`sensor/imu/attitude` at 20 Hz:
`{"roll", "pitch", "yaw", "tilt", "gyro": [x, y, z], "accel": [x, y, z], "ts"}`
in degrees, deg/s and m/s² in body axes (x forward, y left, z up;
roll > 0 = right side down, pitch > 0 = nose down, yaw > 0 = turned left).
It uses the game rotation vector (no magnetometer, the servos would
disturb it), so yaw is relative to the service start and drifts slowly.
The magnetometer is read as well (`compass = true`, the default): `"mag":
{"heading_deg", "north_deg", "field_ut", "dip_deg", "trusted", "accuracy"}`.
`mag_offset_ut` takes out the robot's own magnets (measured with
`spikes/compass`); `trusted` says whether what is left looks like the earth's
field. The map uses it while the robot stands, to take out the gyro's drift
(`services/mapper/compass.py`); the gait never does. The System tab's **Compass** panel shows it: where north lies
in the gyro frame (flat line = undisturbed), the field strength against the
earth's ~49 µT and dip ~66° (Germany), and a verdict (steady / disturbed /
unusable). Shielding does not help a compass, it would block the earth's
field too; distance from servos, battery and their wires does.

**Wiring.** The IMU has its own software I2C bus (3) on the free pins D2
and D3, so that it can never block the servo controller's bus:

| BNO085 | Robot HAT | Fusion HAT+ (`DIGITAL` header) |
|---|---|---|
| VIN | D2, 3V3 | 27, 3V3 |
| GND | D2, GND | 27, - |
| SDA | D2, SIG | 27, SIG |
| SCL | D3, SIG | 22, SIG |
| PS0, PS1 | open / GND (I2C mode) | |

Ansible switches the bus on in `config.txt` (`picrawler_imu_own_bus`), which
needs a reboot. The service looks there first and then on bus 1, so an IMU on
the HAT's I2C connector (with the HAT's microcontroller and the OLED) still works.

Check with `i2cdetect -y 3`: 4a (4b with DI/ADR bridged) must show up. Mount the board
flat and away from the servos if possible. If its x arrow does not point
forward, set `mount_yaw_deg` (or `upside_down`), then read roll/pitch while
the crawler stands on a level floor and enter them as `roll_offset_deg` and
`pitch_offset_deg`.

The arbiter then gets a `tipover_stop` rule (see "Safety behavior" below).

**If reads fail.** The BNO085 stretches the I2C clock, which the Pi's I2C
controller handles badly. The service resets the chip after 5 failed reads
in a row and reports `"status": "error"` meanwhile. A read that breaks off in
the middle of a byte can leave the chip holding SDA low, which blocks the whole
bus (on bus 1 the servo controller and the display, too; seen on 2027-01-01).
When no IMU answers, the service checks for that and clocks the line free
(`recovery.py`); the log then says `i2c-1 was blocked`.

## Servo board

The body, the HAT node, the ultrasonic node and the voice service find the
board themselves (`board = "auto"`, `picrawler/board.py`): Robot HAT or
Fusion HAT+. Robot HAT: servos and battery through `robot_hat`. Fusion HAT+:
everything through its kernel driver's sysfs files (PWM channels, `button`,
`led`, `speaker`, `/sys/class/power_supply/fusion-hat`). Its power button is
handled by the driver (hold 2 s: orderly shutdown, the body sits down on
SIGTERM); there is no RST button, so the display mode button and
`services.power` only work on a Robot HAT. `picrawler status` shows the board
(from `state/battery`), the web's hardware check lists it as "Servo board".
Where each cable goes on either board: [docs/wiring.md](../docs/wiring.md).

## Another robot: Microduck

`board = "microduck"` makes body, ultrasonic and IMU use the daemons of Pollen Robotics' biped; the IMU
service runs twice there (`[sensor]` `name` and `source`), for trunk and head. Arbiter, agent, web, CLI and MCP server run there unchanged. What works,
what does not and how to install it: [docs/microduck.md](../docs/microduck.md).

## Robot HAT buttons and LED

`services.sensor_hat` polls the USR (GPIO25) and RST (GPIO16) buttons at
50 Hz and publishes `sensor/hat/buttons` (`{"usr": 0|1, "rst": 0|1, "led"}`,
5 Hz and on every change) and `sensor/hat/event` (`press`, `release` with
`held_s`, `long_press` after 2 s). Like every sensor it never sends
commands: with `picrawler_hat_usr_stop` (default) the arbiter has a safety
rule `button_stop` (`usr == 1` -> stop). Holding USR for 2 s (it stops
first, like any press) also switches the Wi-Fi hotspot on: the node creates
`/run/picrawler/requests/hotspot` and `picrawler-netwatch` (network role,
root) takes it. That hotspot stays until USR is held again, which goes back
to the known networks. No MQTT on that path, so it works with the Wi-Fi
gone; it needs the HAT powered (battery in), otherwise the buttons read as
released. RST is the power and mode button:

- `services.power` watches `sensor/hat/buttons`; held for
  `picrawler_power_hold_s` (3 s) it sends `cmd/stop` with `sit`, publishes
  `power/state` (`holding` with `remaining_s`, `stopping`, `poweroff`) and
  runs `systemctl poweroff` `picrawler_power_sit_s` later. Releasing early,
  or the HAT sensor going quiet, cancels. It runs as `picrawler-power`, and
  `50-picrawler-power.rules` lets only that user power off (no reboot, no
  units).
- `services.display` switches to the next of `picrawler_display_modes` on a
  `release` held less than 1 s, shows the mode's name for a second, and a
  countdown while the power button is held.

The LED shows the robot's state from `status`, `state/motion`,
`state/battery` and `agent/status`: solid while a button is held, fast
blink when the body is offline, double blink on a low battery, solid while
a motion runs or the agent works, a short blip every 2 s when all is fine.

Enable it with `picrawler_hat_enabled: true` and a
`vault_mqtt_password_sensor_hat` in `vault.yml`. Pins and the pressed level
are in `picrawler_sensor_settings.hat`. Try it without hardware:
`python -m services.sensor_hat --config /dev/null --fake`.

## Voice and agent

Speak with the wake word first: "Crawler, geh zwei Schritte vorwärts",
"Crawler, such die Katze", "Crawler, was siehst du?". The wake word alone
("Krabbler!") opens a 6 s listening window (`[agent] listen_s`): the next
sentence needs no wake word, and the OLED shows the robot with a
microphone meanwhile (with dots while the agent works on a request). "Stopp" or "halt"
always stops at once, without waiting for the model. Admins can also type
requests on the live page.

**Missions** are tasks of many steps that run without a model
(`services/agent/missions.py`): "schau dich um" (turn once around, then say
what the camera saw), "such die Katze" / "finde den Ball" (look around, move
to another spot when the way is clear, up to three times; stops as soon as
it is in view), "dreh eine Runde" / "patrouillieren" (walk a short round,
turning away from obstacles), "folge mir" / "folge dem Ball" (walk after it,
wait when close, go on when it moves away; 2 minutes) and "komm her" (walk
up to the person in view and stop). These phrases start a mission directly, before
any model; larger brains can call the same macro tools. A state machine
then drives the robot at 5 Hz through the arbiter and speaks the result.
Any new request, "Stopp", "brich ab" or the gamepad ends a mission at once.
A mission also stops below `picrawler_agent_mission_min_battery_percent`
(20 %), after `picrawler_agent_mission_max_duration_s`, after too many
steps, or when the body refuses or the obstacle stop hits it four times in a
row. Sentences with "und"/"dann" go to the model. With the Vosk sentence
grammar, only the search phrases and "komm her" are heard so far
(spikes/functiongemma/README.md, "Round 5").

Who talks can be chosen in the web UI (Live > agent panel > brain, admins;
retained `config/brain`): "automatic" is the order Ansible set up,
"FunctionGemma only" answers everything itself, any other choice gets what
FunctionGemma finds no command in. Commands, missions and stop work the same
with every choice, the keyword parser stays the fallback. A choice whose
model is not loaded counts as "automatic".

The agent model is a `.litertlm` file of Gemma 4 E2B from the
`litert-community` organisation on Hugging Face; set its download URL as
`picrawler_agent_model_url`. Without it the agent still understands simple
commands through the keyword parser. A stronger model on a Mac can be added
with `picrawler_agent_remote_url` (OpenAI-compatible server, e.g.
`llama-server` or Ollama); it is skipped while unreachable.

Needs a USB microphone (`arecord -l` must list it). The speaker is the
Robot HAT's, or a Bluetooth speaker: set `picrawler_bluetooth_speaker` (MAC)
in the inventory and pair it once (web admin page, Bluetooth). Ansible then
installs BlueALSA (A2DP source only, no login session needed, PipeWire kept
away from Bluetooth); the voice plays to `bluealsa:DEV=<mac>` while the
speaker is connected and falls back to the Robot HAT speaker otherwise.

## Command line tool (on the Pi)

`picrawler` is installed by Ansible for the login user (config
`/etc/picrawler/cli.toml`, MQTT user `cli`). Over SSH:

```bash
picrawler                 # status: services, hardware check, battery, network, mic
picrawler watch           # the same, refreshed every 2 s
picrawler logs speech -f  # journal of a service (body, arbiter, agent, hat, gamepad, ...)
picrawler restart speech  # restart a service (sudo)
picrawler stop --sit      # emergency stop, then sit down
picrawler do wave         # one action (stand, sit, wave, dance, nod, look left, ...)
picrawler drive           # WASD/arrows walk (latched), x stand still, space STOP, 1-0 actions, q quit
picrawler fold            # sit down and draw all legs in, to put the robot away (also "Fold legs" on the Remote page)
picrawler gait auto       # switch the walking gait; without a name: show it (gaits: see "Walking gaits")
picrawler chat            # talk to the agent; --all also shows voice commands
picrawler ask "was siehst du?"
picrawler mqtt 'sensor/#' # live messages
```

Driving uses `remote/state` like the web remote: the arbiter's manual
mode, the safety stop and the body's obstacle interlock apply, and when
the tool stops sending (quit, SSH dropped) the arbiter centers the stick
after 1 s. On the Mac use the MCP server instead. Without a Pi:
`python3 -m services.cli --fake status`.

## MCP server

`services.mcp` offers the agent's robot tools (`walk`, `turn`, `do_action`,
`stop`, `look`, `distance`, `search`, `capture_frame`) to MCP clients such as
Claude Code, over Streamable HTTP at `https://<pi>:8090/mcp`. Off by default.
`capture_frame` returns one camera JPEG as an image (faces blurred, like the
stream); FunctionGemma and the keyword brain do not use it. `say` speaks a
text through the robot's speaker, only for clients with `say: true`.

**3D scans.** `deploy/reconstruct/` is a separate MCP server for a
GPU machine (tool `reconstruct_3d`, MapAnything: 2-8 JPEGs -> point cloud, `.ply`). It
knows nothing about the robot: an MCP client connected to both servers does
`capture_frame`, `turn`, `capture_frame`, then `reconstruct_3d`. The
optional `tailscale` role (`tailscale_enabled`) makes both reachable over
the tailnet with `tailscale serve`; see `deploy/reconstruct/README.md`.

**Setup.** On the control machine, one token per client:

```bash
python3 -m services.mcp.token laptop
```

Put the printed hash into `vault.yml` (`vault_mcp_token_sha256_laptop`), then
in `group_vars`:

```yaml
picrawler_mcp_enabled: true
picrawler_mcp_clients:
  - name: laptop
    scope: move            # observe: look, distance and stop only
    say: true              # may speak through the speaker; default false
    token_sha256: "{{ vault_mcp_token_sha256_laptop }}"
```

Run Ansible, then on the laptop trust the robot's CA (see "Certificates";
Claude Code does not read the macOS keychain, so also point it to the file)
and add the server:

```bash
cp deploy/ansible/credentials/ca/ca.crt ~/.config/picrawler-ca.crt
export NODE_EXTRA_CA_CERTS=~/.config/picrawler-ca.crt      # e.g. in ~/.zshrc
claude mcp add --transport http --scope user picrawler https://picrawler.local:8090/mcp \
  --header "Authorization: Bearer pcmcp_..."
```

`/mcp` in Claude Code shows whether it is connected. In hotspot mode use
`https://10.42.0.1:8090/mcp` (also in the certificate).

**Security.**

- TLS only: the service refuses to listen beyond loopback without a
  certificate. It has its own key, separate from the web UI's, signed by the
  local CA.
- Each client has its own random 256-bit token; the robot stores only the
  SHA-256 and compares in constant time. Revoke a client by removing it and
  running Ansible.
- Scopes: `observe` sees the camera and distance and may stop, `move` may
  also walk. Stop is never refused and never rate limited. `say: true` is a
  separate grant on top of either scope: at most 300 characters, 6
  announcements a minute for all clients together. It uses its own topic
  `voice/say`, not the agent's `agent/reply`, and waiting agent replies go first.
- 10 bad tokens within a minute lock the address out for 5 minutes; each
  client may make 60 tool calls a minute.
- Requests with an `Origin` header (web pages, DNS rebinding) are refused;
  bodies over 64 KiB, batches and unknown protocol versions too; tool
  arguments are checked against the schema before anything moves.
- The service runs as its own user `picrawler-mcp` (no I2C, GPIO, camera or
  API keys) with its own MQTT account. Its ACL allows `agent/goal`,
  `cmd/stop` and `voice/say`, never `cmd/action`: the arbiter decides, manual control wins,
  and the body's obstacle interlock and watchdog still apply. One movement at
  a time; a second is refused, not queued.
- Every call is logged with the client name: `journalctl -u picrawler-mcp`. For
  `say` only the length is logged, not the text.
- Keep the port in the LAN; do not forward it from the router. For access
  from outside use a VPN (WireGuard, Tailscale).

## Certificates

Ansible keeps a small certificate authority on the control machine in
`deploy/ansible/credentials/ca/` (gitignored) and signs a certificate for the
web UI and one for the MCP server. Each key is made on the robot and never
leaves it. Devices trust the CA once; the robot's certificates are then
renewed by any Ansible run within 60 days of expiry, without warnings.

- **Back up `credentials/ca/`.** Losing it means a new CA, installed again
  on every device. Set `vault_ca_passphrase` to encrypt the CA key.
- The CA may only sign names under `.local` and private addresses (name
  constraints), so even a leaked CA key cannot impersonate other websites on
  devices that trust it. Delete the directory to start a new CA.
- Names in the certificate: `<hostname>.local`, `10.42.0.1` (hotspot) and the
  robot's current LAN address; give the Pi a fixed DHCP lease, or add names
  with `picrawler_tls_extra_sans`.
- `picrawler_tls_ca: false` goes back to self-signed certificates.

Install the CA (`ca.crt`, also at `https://<pi>/ca.crt`, linked on the
login page; check it against the file on the control machine:
`openssl x509 -noout -fingerprint -sha256 -in ca.crt`):

- **macOS:** `sudo security add-trusted-cert -d -r trustRoot -k /Library/Keychains/System.keychain ca.crt`
  (Safari, Chrome). Firefox: Settings → Certificates → Import. Node-based
  tools such as Claude Code: `NODE_EXTRA_CA_CERTS=<path to ca.crt>`.
- **iPhone/iPad:** open `/ca.crt` in Safari (or AirDrop the file), Settings →
  "Profile Downloaded" → Install, then Settings → General → About →
  Certificate Trust Settings → turn on "PiCrawler local CA".
- **Python clients:** `ssl.create_default_context(cafile="ca.crt")`.

## On a Mac without a Pi

The web UI alone, without broker, Bluetooth or systemd (random detections,
fake gamepad, test card video):

```bash
pip install aiohttp
python3 -m services.web.hashpw            # paste the hash below
cat > /tmp/web.toml <<'TOML'
[http]
listen = "127.0.0.1:8080"
[users.admin]
role = "admin"
password_hash = "scrypt$..."
[log]
path = "/tmp/picrawler-log.db"
[system]
units = ["picrawler-body.service"]
TOML
python3 -m services.web --config /tmp/web.toml --fake   # then open http://127.0.0.1:8080
```

The whole stack:

With a local broker (e.g. `brew install mosquitto`, then
`mosquitto -p 1883`) and configs without a user:

```bash
printf 'robot_id = "1"\n[mqtt]\nhost = "127.0.0.1"\nport = 1883\n' > /tmp/dev.toml
python3 -m services.body --config /tmp/dev.toml --fake
python3 -m services.sensor_ultrasonic --config /tmp/dev.toml --fake
python3 -m services.arbiter --config arbiter-dev.toml   # with [[rule]], [manual], [wander]
python3 -m services.sensor_gamepad --config /tmp/dev.toml --fake
python3 -m services.vision --config /tmp/dev.toml --fake
python3 -m services.web --config web-dev.toml --fake    # web.toml plus the [mqtt] section
python3 -m services.sensor_speech --config /tmp/dev.toml --fake   # scripted phrases
python3 -m services.agent --config /tmp/dev.toml --fake           # keyword parser only
python3 -m services.voice --config /tmp/dev.toml --fake           # prints instead of speaking
python3 -m services.display --config /tmp/dev.toml --fake         # writes /tmp/picrawler-display.png (needs Pillow)
```

`--fake` replaces hardware: servo stand-in, a distance swinging between 10
and 70 cm, a gamepad walking a square, a test card with a drifting
"person". With an `[mqtt]` section the services use the broker, otherwise
they run alone. Requires `paho-mqtt>=2`, plus `aiohttp` for the web UI.

## Safety behavior (summary)

- The body starts without moving and only accepts GOAL commands while a
  heartbeat (`cmd/heartbeat`, sent by the arbiter at 4 Hz) is present. If
  it is missing for more than 1 s, a running GOAL motion stops.
- `cmd/stop` is always executed, even with a wrong timestamp or broken
  content. Afterwards, lower priorities are locked out for 1 s.
- Connection to the broker lost → stop, sit down after 5 s.
- Standing 90 s without a command → sit down, standing costs current all the time (`sit_idle_s`, 0 = never).
- `SIGTERM`/`Ctrl+C` → sit down, `status` = `offline`.
- Battery below 7.3 V for 20 s (low) → speed capped at 60, `dance`, `push up`
  and `excited` refused; below 7.0 V (critical) → sit down, motion refused until
  charged. A missing battery reading counts as "no battery" only after 30 s.
- Pi supply: the body reads `vcgencmd get_throttled` every 2 s and reports
  under-voltage edges on `event/power` (event log, `picrawler status`).
- The obstacle stop only fires while walking forward (`when_motion`), so the
  crawler can turn or back away from a wall. The body has its own interlock
  for the same case (`[interlock]` in body.toml), so this also holds when
  the arbiter is down.
- With the IMU: tipped over (`tilt` above `picrawler_tipover_tilt_deg`,
  default 60°, median of 5 readings) → `cmd/stop` with reason
  `tipped_over`, repeated every 0.5 s while it lies there, so the 1 s
  lockout holds until it is upright again. Unlike the obstacle stop this
  lives only in the arbiter.
- With the Robot HAT node: pressing USR → `cmd/stop` with reason `button`,
  repeated every second while it is held. Only in the arbiter.
- Precedence of goal sources in the arbiter: gamepad/remote > scan > agent >
  gestures (right arm held up -> stand, left arm -> sit, wave -> wave; found on
  their own in vision mode `detect` as soon as a person is seen) > wander. None of them beats the safety stop.
- Broker rights per service are defined in `services/common/topics.py`.
  After changing it, regenerate the Ansible vars:
  `python -m services.common.topics > deploy/ansible/roles/mosquitto/vars/main.yml`.
