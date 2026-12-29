# Our services on a Microduck

The [Microduck](https://github.com/pollen-robotics/microduck) is Pollen Robotics' 25 cm biped: an
RK3566 with 1 GB RAM, its own Linux without Python, and its own daemons for walking, camera and
gamepad. Our services run next to them. The duck walks and balances by itself; we send it where to
go, through the same topics and rules as on the crawler.

**State (2026-12-26): not tried on a real duck yet.** Tested were the adapter and the sensors
against the duck's real `robotd` and `tofd` with its MuJoCo simulator, and the installed services
(systemd 259, aarch64) against a stand-in for `robotd` (`tests/fake_duck.py`). The playbook itself
ran in check mode only.

## What runs there

| Service | On the duck | Why |
|---|---|---|
| MQTT broker, arbiter | yes | unchanged |
| body | yes, `services/body/microduck/` | moves through `robotd` instead of servos; validation, watchdog, interlock and battery are the same `BodyAdapter` |
| sensor_ultrasonic | yes, `microduck.py` in it | same topic, from the 8x8 depth sensor in the head |
| sensor_imu | yes, twice, `microduck.py` in it | trunk IMU as `sensor/imu`, head IMU as `sensor/imu-head` |
| agent | yes, spoken and typed commands | intent classifier and keyword rules; no language model fits next to the duck's own software |
| web, CLI | yes | web on port 9443 (8080 and 8443 are the duck's); no video there, the duck's own console shows it |
| MCP server | when a client is configured | motion and distance; no camera picture |
| learned policies (`agent/pilot.py`, policy gait) | no | trained for the crawler's legs; missions use the step rules |
| vision | no | `mediad` owns the camera, and there is no Coral or Hailo. Searching, following and `come_here` therefore do not work |
| sensor_speech | yes (`microduck_speech`) | Vosk recognizes on the duck, 201 MB; the face microphone is free as shipped, see below |
| voice | no | replies are text only (web UI): Piper would need more memory, and the duck uses the speaker itself |
| sensor_gamepad | no | the duck's `padd` owns the pad |
| mapper | no | made for the crawler's steps; the duck has `mapd` |
| sensor_hat, power, display, llm | no | no such hardware |

There are no services of the duck's own: `board = "microduck"` in a config picks the duck's side of
body, sensor_ultrasonic and sensor_imu, as `auto` picks the crawler's servo board. What they share for
talking to `robotd` and `tofd` is in `services/common/microduck.py`.

The duck has two IMUs, so sensor_imu runs twice with different configs (`[sensor]` `name` and `source`),
each with its own broker account. `sensor/imu` is the trunk: body, arbiter and agent use it.
`sensor/imu-head` moves with the head and says nothing about the body's stand; nothing uses it yet. On the
RK3566 board `robotd` reads it by default. On the Zero 3W prototype `tofd` does, and in the simulator there
is none: the service then reports `absent`.

The web UI leaves out what a robot does not have (`features` in `services/web/state.py`): map, gamepad,
Bluetooth, gait, pose, face blurring, `wave`. A service that was seen once and is gone stays, as a fault.
It shows the depth sensor's 64 zones (`sensor/ultrasonic/grid`) in any posture. The distance ahead is
one number computed from them, and only while the duck stands: sitting, the floor would look like a wall.

`dance` is a small choreography of 14 seconds (`motion.dance`): it bobs itself in as in the duck's own
dance, waddles left and right, rocks, leans too far and shakes its head about it, and bows. It needs
robotd at its 50 Hz: on an overloaded simulator (16 Hz) the duck fell over. `push up` is three times beak to the
floor and up again (it has no arms). `wave` and `cmd/frame` need four legs and are refused.

## Speech on the duck

The speech sensor reads the face microphone (ALSA's `default`) with the duck's own `arecord`; Vosk and
the sentence grammar are the crawler's. The duck's software opens the microphone only for `[audio]
pet_detect` in `robotd.toml`, which is off as shipped. Switched on, it holds the microphone and our speech
sensor does not start (one program at a time). Say "Roboter" as the wake word: "Ente" is not in the
grammar. Only the model of `microduck_language` is installed, a second one would not fit into the memory limit.

Measured 2026-12-27 in the VM (below) with all our services except MCP, eight sentences of a macOS voice:

| CPU brake | understood | Vosk per sentence | first sentence | control loop | memory left |
|---|---|---|---|---|---|
| 500 of 2000 | 8 of 8 | 0.10 to 0.19 s | 0.48 s | 50 Hz | 544 MB |
| 250 of 2000 | 8 of 8 | 0.21 to 0.41 s | 1.03 s | 50 Hz, 1 missed tick | 544 MB |

Our services hold 331 MB (speech 201, each sensor process 12), plus the files they read: 487 MB
without a limit, mostly the Vosk model's file cache. With `microduck_memory_max` (450 MB) and a cold cache, as
measured in the table, the kernel only dropped file cache and killed nothing. The head IMU was `absent`, as
always in the simulator.

Open until a real duck: its microphone (level, motor noise while walking, its own quacking), heat, and
memory bandwidth. A synthetic voice says nothing about real ones.

## Who drives

`robotd` obeys whoever wrote last. So that two controllers do not fight, the body refuses commands
while the duck's gamepad drives, its autonomy or a game is on, or it is held; the
reason is in `event/rejected`. After a fall it gets up by itself (the walking policy does that), and a
command to a duck on the floor gets it up first. A `cmd/stop` always goes through and also ends the duck's autonomy.
If our body dies, `robotd` stops by itself after 0.5 s.

## Measured in the simulator

| Command | Result |
|---|---|
| forward 0.15 m/s from a stand | does not walk |
| forward 0.30 m/s | 0.14 m/s, walks on 4 cm after a stop |
| backward 0.30 / 0.45 m/s | nothing / about 0.1 m/s |
| turn on the spot 1.0 / 1.5 rad/s | springs back / about 35 degrees/s |
| standing up from limp | about 5 s |
| `cmd/stop` | our side idle after 24 ms |

Hence the smallest speeds in `services/body/microduck/motion.py` (`Speeds`); check them first on a
real duck. Before a wall (stop at 20 cm) it stood 14 cm away by the depth sensor but 5 cm by
odometry; which of the two is off is not clarified, so measure it with a ruler.

## Shadow mode: a simulated duck copies the PiCrawler

The PiCrawler is driven as usual (gamepad, web, voice, missions), and a simulated duck in a window
on your computer does the same, through the code that would run on a real one:

```bash
spikes/microduck/sim.sh setup       # once: Pollen's robotd and simulator, about 3 GB in ~/.cache/picrawler-microduck
spikes/microduck/sim.sh shadow      # opens the window; other address: shadow picrawler@192.168.178.44
spikes/microduck/sim.sh stop
```

It only listens: `picrawler mqtt` on the robot prints the messages over SSH, and nothing goes back.
The robot needs no update for it. The terminal shows both side by side:

```
crawler  forward
duck     forward
duck     done after 1.6 s, moved 16 cm, turned 2 degrees
crawler  done after 5.2 s
```

- It shows whether commands, stops and missions make sense on a duck, and what it refuses (`wave`).
- It does not show whether a real duck stays on its feet. The simulator knows no carpet, and
  nothing of your rooms: the duck walks through an empty scene and drifts away from the crawler's
  path.
- The duck stops when the crawler was stopped or refused the command, not for the crawler's distance
  readings: the two stand in different places. The other way round, nothing the duck does reaches
  the crawler.

### A duck beside the crawler that decides for itself

`spikes/microduck/sim.sh shadow --web` opens one window: the duck on the left, its own web UI on the right,
logged in (`mirror.py`). Here the duck does not copy movements. It gets what people tell the crawler (sentences,
typed requests, gamepad, remote control, the stop button) and the crawler's camera, and has its own agent,
arbiter, body and vision service. Told to find a bottle, the crawler searches, and the duck says that it cannot
recognize one. Needs `vm/vm.sh setup` once (for the duck's networks) and ffmpeg.

- The crawler's stream comes over without anything the crawler recognized in it. Its upright middle becomes the
  picture of the duck's sensor (360x640, 43 x 67 degrees; the duck's lens has 45 x 73), and the duck's own
  vision service looks at it, with its two networks (person, duck) on the simulated NPU.
- Heads are blurred on the crawler, before the picture leaves it. On a real duck they are not when its networks look.
- **The camera stays on the crawler's head.** When the duck turns, its picture does not, so a search only finds what
  is in front of the crawler.
- The crawler's speech sensor keeps both microphones open, so no sound comes over, only the recognized
  sentences. The duck's answers stand in its web UI and the terminal, they are not spoken.
- Distance and attitude are the simulated duck's own. The crawler's stops for obstacles do not stop the duck.
- What is typed or clicked in the duck's web UI reaches only the duck. Its STOP does not stop the crawler.
- Closing the window or `sim.sh stop` ends all of it. Broker and web UI listen on 127.0.0.1.

## Voice control in the simulator

```bash
spikes/microduck/sim.sh voice                                    # speak: "Roboter, geh drei Schritte vor"
spikes/microduck/sim.sh voice --say "Roboter, dreh dich nach links"   # a macOS voice says it, no microphone
```

Our real services run on your computer around the simulated duck: speech sensor (Vosk, German), agent
(intent classifier, as on the duck), arbiter, body and sensors, with a broker on 127.0.0.1. Nothing is
recorded; the logs are in `/tmp/microduck-sim-<uid>/`. The microphone needs PortAudio
(`brew install portaudio`) and macOS asks once whether the terminal may use it; `--mic NAME` picks
another one, `--quiet` only prints the replies. macOS speaks them, not Piper. Here Vosk runs on your
computer; `vm.sh voice --on-duck` (next section) runs it in the duck's own system.

## The duck's own system in a virtual machine

On a Mac with Apple Silicon `spikes/microduck/vm/vm.sh` boots the duck's real image (four cores, 1 GB)
and connects it to the simulator. Our vision service runs in it on a simulated NPU:

```
spikes/microduck/vm/vm.sh setup                                     # once, after sim.sh setup and sim.sh voice
MICRODUCK_VM_RUN_US=0 spikes/microduck/vm/vm.sh start --webcam --remote strix
spikes/microduck/vm/vm.sh voice --mic Jabra                         # prints the web UI's address and password
spikes/microduck/vm/vm.sh voice --on-duck                           # Vosk in the VM, the Mac is only its microphone
spikes/microduck/vm/vm.sh stop
```

- `--on-duck`: the speech sensor runs in the VM as on a duck. The VM has no sound card, so its `arecord`
  is a stand-in that fetches the Mac's microphone (or the `--say` sentences) over the network. Not with `away.sh`.
- `--webcam`: the duck sees through the Mac's camera; a depth network stands in for its distance sensor.
- `--remote SSH_HOST`: another computer computes the detector and the depth network (below
  `~/picrawler-sim` there, through an SSH tunnel, nothing is stored). Only for the simulation. On the Mac
  alone the control loop fell to 16 to 43 Hz and the duck fell over; with it: 50 Hz.
- `MICRODUCK_VM_RUN_US`: how long a core runs of every 2000 us, to be about as slow as the duck's (default
  500, an estimate, see below). 0 switches the brake off.
- The web UI lists our services and their logs (`units.py`), but cannot restart them; the vision service
  runs in the VM and is missing there.

#### How close the VM is to the duck

Measured 2026-12-27 in the VM on an idle Mac mini M4 (one core each):

| run_us of 2000 | Python loop | slower than unbraked | AES-256-CBC, 16 KB | control loop |
|---|---|---|---|---|
| 0 (off) | 7 ms | 1x | 2232 MB/s | 50 Hz |
| 1000 | 20 ms | 2.9x | 861 MB/s | 50 Hz |
| 700 | 30 ms | 4.3x | | |
| 500 | 48 ms | 6.9x | | |
| 400 | 56 to 61 ms | 8 to 9x | 244 MB/s | 50 Hz |
| 250 | 120 ms | 17x | 136 MB/s | 50 Hz, 1 missed tick in 6 s |
| 160 | 184 to 188 ms | 27x | 77 MB/s | 50 Hz, 2 missed ticks in 7 s |
| 125 | 244 ms | 35x | 63 MB/s | 50 Hz, 2 missed ticks in 8 s |

- The brake costs more than its share: 160 of 2000 would be 12.5x, it is 27x. Every period the core goes
  idle and starts again.
- A real RK3566 (Radxa Zero 3W at 1.6 GHz) does 751 MB/s AES
  ([sbc-bench](https://github.com/ThomasKaiser/sbc-bench/blob/master/Results.md)), so the old default of 160
  was far too slow. No single value fits: AES has its own instructions and asks for about 900, ordinary
  code for less. 500 is an estimate until the same loop has run on a duck.
- The simulated NPU: Pollen's `duck-bench` takes 26 to 32 ms (p50) and 41 to 47 ms (p95) here, 25.7 and
  58.4 ms on a Radxa Zero 3. Its CPU figure is useless with the brake, the kernel counts by timer ticks.
- Not simulated: heat (Pollen saw 95 C and 408 MHz flat out), memory bandwidth, the eMMC, camera and codecs.

### A room with a second duck

`--stage` (with `away.sh`, or `vm.sh` with `--window-at`) replaces webcam and depth network: the duck sees a
light room through its own simulated camera, with a wall and a second duck (`stage.py`). That one is a
puppet: no software, no physics, it plays a recorded walk (`gait.json`) along the points it is sent. So
searching, recognizing, following and stopping happen in one world. `--no-mic` leaves out the microphone;
typed commands still go in over MQTT.

### On another Mac

`vm/away.sh` runs all of this on a second Mac with Apple Silicon. Only the window, the camera, the
microphone and the spoken replies stay here:

```
spikes/microduck/vm/away.sh macmini setup                # once, after vm.sh setup here; about 4 minutes
spikes/microduck/vm/away.sh macmini start --mic Jabra    # Ctrl-C ends voice control, the duck stays
spikes/microduck/vm/away.sh macmini stop
```

- It needs an ssh login with a key there and Homebrew's `podman` (for vfkit and gvproxy, no podman machine).
  Everything else goes to `~/.cache/picrawler-microduck` there. All traffic is in the ssh connection; no
  port is open to the network.
- `cockpit.py` is one window with the duck on the left (drag turns, scrolling zooms) and the web UI on the
  right, logged in as admin. Closing it does not stop the duck.
- A wall stands 1.5 m ahead of the start and a box beside it (`OBSTACLES` in `window.py`). The duck's depth
  sensor takes in every zone what is nearer, the wall there or what the webcam sees here. What it measures
  within 1.5 m stands in the picture as amber patches, red below 35 cm. Walked into the wall with the stick
  held, the body's interlock stopped it 14 cm before it. The webcam does not move with the duck: a hand in
  front of it stays as far away while the duck walks.
- Speech is recognized here (not on the duck), only the text goes over. The camera's picture goes over as JPEGs and is not stored.
- The physics run next to `robotd`, not next to the window: it asks the body at least twice per 20 ms
  tick, and one exchange over Wi-Fi took 11 ms in the median and over 100 ms at times.
- Measured with a Mac mini M4 that computes the networks itself, brake off, during a dance: control loop
  49.8 to 50 Hz without a missed tick, 13.7 pictures a second in the web UI.

## Installing

One time, on the control machine:

```bash
cd deploy/ansible
cp inventory/group_vars/microduck/vault.example.yml inventory/group_vars/microduck/vault.yml   # web login
# inventory/hosts.yml: the group microduck from hosts.example.yml
ansible-galaxy collection install -r requirements.yml
```

Connect the USB-C port in the head (the duck is then 192.168.42.1). The duck itself needs internet
for the first run (Python and libraries, 74 MB). Then:

```bash
ansible-playbook microduck.yml --ask-pass --ask-become-pass
```

`--ask-pass` needs `sshpass` here; with a key on the duck it is not needed. The committed state of
this checkout is installed (`microduck_version`), uncommitted changes are not.

Everything is below `/var/lib/robot/picrawler`, the only place that survives an OS update:

- **Shipping image:** the system partition is read-only, so the units live in `/run` and are gone
  after a reboot. Start them again with `sudo /var/lib/robot/picrawler/start`.
- **Development image** (writable): they are enabled and start with the duck.

`sudo /var/lib/robot/picrawler/stop` stops them, with `--remove` for good. `sudo
/var/lib/robot/picrawler/picrawler status` is the command line tool. All services together may use
400 MB (`microduck_memory_max`); they took 180 MB in the test. The object log and the broker's
retained settings are in `/var/lib/picrawler`, which is RAM on the shipping image.

## First steps on a real duck

On the floor, with room around it and a hand near it:

1. `picrawler status`: battery, IMU and distance arrive. Hold a hand 30 cm in front of the beak and
   compare the distance.
2. `picrawler ask "ente steh auf"`, then one step forward, then a turn. Compare with the table.
3. A long walk and the stop button of the web UI.
4. A walk towards a box: it must stop in front of it.
5. `systemctl status robotd` and the walk itself: does our load disturb its 50 Hz loop?
