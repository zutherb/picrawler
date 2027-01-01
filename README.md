<p align="center"><img src="docs/logo.svg" width="160" alt="PiCrawler logo"></p>

# Picrawler motion framework

A stripped-down fork of [sunfounder/picrawler](https://github.com/sunfounder/picrawler)
that only contains the robot's motion stack: leg kinematics, gait
definitions and servo control. Voice/LLM, audio, camera and sensor code
has been removed from the library. On top of it, `services/` adds an
MQTT-based service stack (body, arbiter, sensors), see
[docs/target-architecture.md](docs/target-architecture.md).

## Blog series

The project is written up step by step on bernd-zuther.de:

- [PiCrawler: Physical AI on the Raspberry Pi – Architecture of an Autonomous Robot](https://bernd-zuther.de/en/blog/2026/12/21/picrawler-physical-ai-raspberry-pi-architecture-autonomous-robot/)
  (overview: design principles, provisioning, where the project stands)
- [Part 1: Hardware, SDK, and the Pure Motion Core](https://bernd-zuther.de/en/blog/2026/12/22/picrawler-part1-hardware-sdk-motion-core/)
  (the hardware, installing the library, the motion core in `picrawler/`)
- [Part 2: A Wire to the Outside World – MQTT, Broker ACL, and the Body Service](https://bernd-zuther.de/en/blog/2026/12/23/picrawler-part2-mqtt-broker-acl-body-service/)
  (`services/body`, the access rights in `services/common/topics.py`, what happens when a connection drops)
- [Part 3: Who Decides? The Arbiter, Its Rules, and the Priority Chain](https://bernd-zuther.de/en/blog/2026/12/24/picrawler-part3-arbiter-rules-priority-chain/)
  (`services/arbiter`: safety rules from the config, manual control, scan, agent, gestures, wander)
- [Part 4: From a Spoken Command to agent/goal – the Agent Service](https://bernd-zuther.de/en/blog/2026/12/26/picrawler-part4-agent-service-voice-control/)
  (`services/agent`: wake word, the order of the brains, tools, the stop fast path, missions)
- [LiteRT-LM and Gemma 4 E2B: How a Language Model Runs Offline on a Raspberry Pi](https://bernd-zuther.de/en/blog/2026/12/27/litert-lm-gemma-4-e2b-language-model-raspberry-pi/)
  (the offline language model behind `services/agent`: LiteRT, LiteRT-LM, tool calls, measurements on the Pi 5 and the Hailo-10H)
- [Part 5: What the Robot Sees – the Vision Service, the Edge Accelerator, and the Local Map](https://bernd-zuther.de/en/blog/2026/12/28/picrawler-part-5-vision-edge-accelerator-local-map/)
  (`services/vision`, `services/mapper`: two camera streams, Coral or Hailo-10H, depth from one image, privacy, the occupancy map)
- [Part 6: Command Center – System Tab, Recordings, and Bluetooth Audio](https://bernd-zuther.de/en/blog/2026/12/29/picrawler-part-6-command-center-system-tab-recordings-bluetooth/)
  (`services/web`: live stream, metrics without Prometheus, video recordings, gamepad and speaker over Bluetooth)
- [Part 7: A Real Pentest of the Command Center](https://bernd-zuther.de/en/blog/2026/12/30/picrawler-part-7-pentest-of-the-command-center/)
  (a black-box pentest of `services/web` and the Pi: what held, seven findings and what became of them)
- [Part 8: Two New Ears and a Faster Brain – Vosk, Whisper, and a Fine-Tuned FunctionGemma](https://bernd-zuther.de/en/blog/2026/12/31/picrawler-part-8-vosk-whisper-functiongemma/)
  (`services/sensor_speech` and `services/agent`: Vosk and whisper, the wake word, two microphones, the fine-tuned command model)

The trained models are on Hugging Face:

- [picrawler-policies](https://huggingface.co/zutherb/picrawler-policies): the learned gait and the six policies above it (`learned_locomotion/`)
- [picrawler-functiongemma](https://huggingface.co/zutherb/picrawler-functiongemma): the command model for the Pi 5 (`spikes/functiongemma/`)
- [picrawler-intent](https://huggingface.co/zutherb/picrawler-intent): the command classifier for the Pi 4 (`spikes/intent/`)

## Layout

```
picrawler/
  kinematics.py   # pure math: coord2polar / polar2coord / limits (no hardware)
  gaits.py        # MoveList: all gaits as frames of 4 [x, y, z] leg tips (no hardware)
  picrawler.py    # Picrawler(robot_hat.Robot): drives the 12 servos
  executor.py     # MotionExecutor: one worker thread, priorities, stop between frames
services/         # MQTT microservices: body, arbiter, sensors, vision, web UI (see services/README.md)
deploy/ansible/   # provisions the Pi: Mosquitto, venv, systemd units
apps/ios/         # iPhone/iPad remote control (SwiftUI), finds the robot via Bonjour or its hotspot
learned_locomotion/ # gait and go-to policies trained in simulation (CPU or Coral), 2D mapper (see learned_locomotion/README.md)
spikes/coral/     # Coral TPU environment check and benchmark
docs/             # target architecture, wiring of both servo boards (wiring.md), logo, style guide
tests/            # run off-hardware with a fake robot_hat
examples/         # motion-only demos (need the real robot)
```

`kinematics` and `MoveList` can be imported without `robot_hat`, so you
can plan or test motions on any machine. `Picrawler` is imported lazily and
needs `robot_hat` on the Raspberry Pi.

## Installation

```bash
cd ~/
git clone -b 2.5.x --depth=1 https://github.com/sunfounder/robot-hat.git
cd robot-hat && sudo python3 install.py
cd ~/
git clone https://github.com/zutherb/picrawler.git
sudo pip3 install ~/picrawler --break-system-packages
# for the keyboard examples:
sudo pip3 install readchar --break-system-packages
```

## Usage

```python
from picrawler import Picrawler

crawler = Picrawler()
crawler.do_step('stand', 40)
crawler.do_action('forward', 2, 70)          # named gait, repeated
crawler.do_step([[45, 45, -50]] * 4, 60)     # one frame of leg-tip coords (mm)
crawler.do_single_leg(0, [60, 10, -40], 70)  # move one leg
crawler.add_action('hop', [[[50, 50, -50]] * 4, [[50, 50, -40]] * 4])
crawler.do_action('hop')
crawler.do_step('sit', 40)
```

Leg order in every frame: right front, left front, left rear, right rear.

Built-in gaits: `stand`, `sit`, `forward`, `backward`, `turn left`,
`turn right`, `turn left angle`, `turn right angle`, `wave`, `push up`,
`dance`, `look left`, `look right`, `look up`, `look down`.

Interruptible execution from other threads:

```python
from picrawler.executor import Command, MotionExecutor, Priority

ex = MotionExecutor(crawler)
ex.start()
ex.submit(Command("action", "forward", steps=5, speed=70))
ex.stop()                 # aborts between two frames, locks out lower priorities for 1 s
ex.shutdown(sit=True)
```

Off-hardware kinematics:

```python
from picrawler import kinematics, MoveList

kinematics.leg_servo_angles([45, 45, -50])  # servo-order angles of one leg
MoveList()['forward']                        # frames of the forward gait
```

## Wiring

Where the servos, the ultrasonic sensor and the I2C devices go on the
Robot HAT V4 and on the Fusion HAT+, and how to check it after a board swap
(`picrawler test`): [docs/wiring.md](docs/wiring.md).

## Visual style

Logo, mascot, colours and the list of every file that carries them:
[docs/STYLE_GUIDE.md](docs/STYLE_GUIDE.md). Read it before changing any
colour, icon or logo; PNGs must be re-rendered by hand.

## Tests

```bash
python3 -m unittest discover -s tests -t .
```

## Examples

Run with `sudo` on the robot:

| Example | Description |
|---------|-------------|
| `0_calibration.py` | Servo calibration helper |
| `1_move.py` | Walk and turn |
| `2_keyboard_control.py` | W/A/S/D keyboard control |
| `9_do_step.py` | Custom step coordinates |
| `10_do_single_leg.py` | Adjust a single leg |
| `11_record_new_step.py` | Record and replay steps |
| `12_twist.py` | Twist body motion |
| `14_preset_actions.py` | Poses (wave, look, push up, …) |
| `servo_zeroing.py` | Set all servos to 0° for assembly |

## License

GPLv3, like the upstream project.
