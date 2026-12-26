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
| body | `services/body_microduck` | moves through `robotd` instead of servos; validation, watchdog, interlock and battery are the body's own `BodyAdapter` |
| sensor_ultrasonic, sensor_imu | `services/sensor_microduck` | same topics, from the duck's 8x8 depth sensor and trunk IMU |
| agent | yes, typed commands | intent classifier and keyword rules; no language model fits next to the duck's own software |
| web, CLI | yes | web on port 9443 (8080 and 8443 are the duck's); no video there, the duck's own console shows it |
| MCP server | when a client is configured | motion and distance; no camera picture |
| learned policies (`agent/pilot.py`, policy gait) | no | trained for the crawler's legs; missions use the step rules |
| vision | no | `mediad` owns the camera, and there is no Coral or Hailo. Searching, following and `come_here` therefore do not work |
| sensor_speech, voice | no | the duck owns microphone and speaker; speech alone took 449 MB on the Pi |
| sensor_gamepad | no | the duck's `padd` owns the pad |
| mapper | no | made for the crawler's steps; the duck has `mapd` |
| sensor_hat, power, display, llm | no | no such hardware |

`wave`, `push up`, `dance` and `cmd/frame` need four legs and are refused.

## Who drives

`robotd` obeys whoever wrote last. So that two controllers do not fight, the body refuses commands
while the duck's gamepad drives, its autonomy or a game is on, or it is held or has fallen; the
reason is in `event/rejected`. A `cmd/stop` always goes through and also ends the duck's autonomy.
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

Hence the smallest speeds in `services/body_microduck/motion.py` (`Speeds`); check them first on a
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
