# Moving from the Coral to a Hailo-10H

Replacing the Coral Edge TPU by a Hailo-10H M.2 module (8 GB) on a dual M.2
carrier, next to the NVMe.
Status 2026-12-22: runs on an ASUS UGen300 M.2 (Hailo-10H, 8 GB, board SKU 10)
on a SunFounder Dual NVMe Raft (ASM1182e, PCIe Gen 2 x1), since 2026-12-23
with HailoRT 5.5.0 (before: 5.3.0) built from Hailo's public sources. Benchmark against the Coral:
`spikes/accel/README.md`. The Ansible path below is written but not yet run.

## Hardware

| | before | now |
|---|---|---|
| Carrier | Pineboards HatDrive! AI, ASM1182e, PCIe Gen 2 x1 | SunFounder Dual NVMe Raft, ASM1182e, PCIe Gen 2 x1 |
| Accelerator | Coral Edge TPU | ASUS UGen300 M.2 (Hailo-10H, 8 GB LPDDR4, M.2 key M, board SKU 10) |
| Slots | M key (NVMe) + E key (Coral) | two M key, 2230 to 2280; mounts under the Pi, the 40-pin header stays free for the Fusion HAT+ |

Both carriers have the same switch and link, so the Coral and Hailo numbers in
`spikes/accel/README.md` compare at equal bandwidth. A Coral on the Raft
needs an M.2 key M version or an E-to-M adapter that carries PCIe.

Check before buying or building:

- **Power is the main risk.** The carrier supplies 5 V / 3 A for both slots
  together (2 A pogo pins, 1 A PCIe connector). The module takes 2.5 W
  typically and **up to 8.25 W** (datasheet), about 1.8 A at 5 V with converter
  losses; the NVMe comes on top, and all of it through the Fusion HAT+'s 5 V
  supply. The robot reported under-voltage and
  NVMe timeouts on 2026-12-18 with the Coral: find that cause first.
- **Length.** The 8 GB module (HM22HB1C2FAE) is a 2280. Measure the space under
  the robot, also for the 50 mm PCIe cable and the module's heatsink.
- **Cooling.** The Pi runs at 65 to 73 C already; the module needs its own
  heatsink and some air.
- Hailo specifies PCIe x4; x1 through the switch works (measured 2026-12-22).
- With the original Pi power supply `get_throttled` stayed 0x0 through the
  benchmarks; on the robot's own supply it reported under-voltage before the
  card was even busy. Walking with the card on battery is still unmeasured.

## Software

| Job | Coral | Hailo-10H |
|---|---|---|
| Objects | SSD MobileNet v2, 300x300 | YOLOv8s, 640x640 |
| Faces (blurring) | SSD MobileNet v2 face | SCRFD 2.5g |
| Depth grid | MiDaS small | SC-DepthV3, on since 2026-12-23 |
| Commands, speech | CPU | unchanged, CPU |

- **Not** Raspberry Pi's `h10-hailort*` 5.1.1 packages: their firmware only
  covers the AI HAT+ 2 (SKUs 0, 1, 3-6). An M.2 module such as the UGen300
  reports SKU 10 and the driver fails with `u-boot-10.dtb.signed` error -2.
- Instead, all public, pinned in `roles/pcie/defaults/main.yml`:
  driver `hailo-ai/hailort-drivers` (tag `v5.5.0`, DKMS, builds on kernel
  6.18), firmware from Hailo's S3 (`Hailo10H/5.5.0/FW`, has SKU 10),
  `hailo-ai/hailort` 5.5.0 built into `/usr/local` (`HAILO_BUILD_TOOLS` needs
  internal sources: leave it off, `hailortcli` is built anyway). The Python
  binding is built from the same tree into the robot's virtualenv.
- The device is `/dev/h1x-0` (not `/dev/hailo0`), root only by default; a udev
  rule gives it to the group `hailo`, the picrawler user is in it.
- A card that an older driver touched only comes up again after a reboot
  (`Timeout waiting for firmware file ... stage 1`).
- HailoRT 5.3 refuses read-only input arrays (`ValueError: array is not writeable`).
- Models: model zoo v5.1.0 HEFs run on 5.3.0 and 5.5.0 (YOLOv8s, SCRFD, SC-DepthV3), ViTPose small from v5.3.0 on 5.5.0 too.
- `services/vision/hailo.py` has the classes; a model path ending in `.hef`
  selects them (`inference.make_detector`).
- Ansible finds the card (`pcie_hailo_enabled: auto`), installs the packages,
  downloads the models and writes `vision.toml`. The 4K page kernel stays.
- System tab: "Hailo-10H" replaces the Coral line. Its
  temperature and memory come from the vision service (`hailo.card_stats`).
- `spikes/coral|depth` and the camera part of the standalone loop in
  `learned_locomotion/` need the Coral; they stop working. The gait policy in
  the body service runs on the CPU and is not affected.

## Steps

To measure both cards against each other first: `spikes/accel/README.md`.

1. Back up: `/var/lib/picrawler`, `/etc/picrawler` and the calibration file.
   Keep the Coral and the HatDrive for the way back.
2. `sudo rpi-eeprom-update -a`, then `sudo poweroff`, disconnect the battery.
3. Swap the carrier, NVMe first, **without the Hailo**. Boot and check:
   `lspci` shows the ASM1182e and the NVMe, `findmnt /mnt/picrawler-data`, no new
   `nvme ... timeout` in `journalctl -k`.
4. Power off, add the Hailo with its heatsink. Boot: `lspci -nn | grep 1e60`.
5. `ansible-playbook site.yml` (reboots once after the driver).
6. Check the card alone:

   ```bash
   hailortcli fw-control identify          # Device Architecture: HAILO10H
   sudo systemctl stop picrawler-vision
   cd /opt/picrawler/src && /opt/picrawler/venv/bin/python -m spikes.hailo.check /var/lib/picrawler/vision/models/*.hef
   vcgencmd get_throttled                  # must stay 0x0
   sudo systemctl start picrawler-vision
   ```

7. In the web UI: objects are labelled correctly, **faces are blurred** (the
   stream goes black if the face model fails), then walk while watching
   `get_throttled`.

Way back: put the HatDrive and Coral in, run the playbook. `auto` picks the
Coral's driver and models again.

## Language model (picrawler-llm)

`hailo-ollama` from `hailo-ai/hailo_model_zoo_genai` (tag of the runtime,
v5.5.0) runs as `picrawler-llm`: user picrawler, localhost:8000, Ollama API
and `/v1/chat/completions`. Qwen3-1.7B-Instruct (3.0 GB, v5.5.0 HEF) is
loaded at deploy. 5.5 finds the HEF by file name (`hef_filename` in the
manifest) and refuses requests without `Content-Type: application/json`.
Qwen3-4B is published for 5.5, untested here.

Gemma 4 E2B on 5.5.0 (2026-12-23, twelve German sentences to be sorted into
commands): 9 of 12 like Qwen3-1.7B, first token 0.45 s, 5.6 tokens/s, 17.5 s to
load. That was alone on the card. Next to the vision service, in the group
SHARED, it did not load (`HAILO_INTERNAL_FAILURE`, `Failed to create LLM`).
With `optimize_memory_on_device` it does: the embedding tables stay on the Pi
(1.9 GB in the process), 11 s to load, same speed, vision keeps running. That
needs a libhailort built with `-DHAILO_BUILD_CLIENT_TOKENIZER=ON` (cargo), which
Ansible does not do, and hailo-ollama does not set the option. Its German has
made-up words ("Spinnweagma"), word for word the same without the option, so it
is the published HEF: not worth switching to. Qwen3-VL-2B, also through the
Python API next to vision: 11 of 12, 4.9 tokens/s, first token 1.5 s.

It joins the VDevice group `SHARED`: without it the vision models get
`HAILO_OUT_OF_PHYSICAL_DEVICES` while the server runs; with it both work, with
unchanged vision times (YOLOv8s 20.5 ms, SSD 13.2 ms).

Measured 2026-12-22: about 7 s to load, first token after 0.65 s, then about
4.8 tokens/s; the Pi's CPU stays free. German answers are clumsy, and it got
"obstacle ahead on the left, which way?" wrong: not for motion decisions.

### One model for small talk and pictures (`picrawler_llm_vision`)

On by default since 2027-01-02: seeing is worth more on a robot than somewhat better
small talk. It ran on the robot from 2026-12-29 on, next to the vision service, ready
13.5 s after its start; its answers about pictures there are not measured yet. Questions
about the picture go to it whichever brain is chosen in the web UI. `true` replaces
hailo-ollama and Qwen3-1.7B by `services/llm` with Qwen3-VL-2B (3.2 GB): hailo-ollama
ignores pictures, HailoRT's Python `VLM` class answers with and without one.
What is loaded when:

| Model | Where | Loaded |
|---|---|---|
| detector, faces, depth, pose, places | Hailo | always, first at boot |
| Qwen3-VL-2B (small talk, picture questions, second look of a search) | Hailo | always, after vision answers |
| FunctionGemma (commands) | Pi CPU, cores 0-2 | always |

Nothing is swapped at run time: the card holds the key/value cache of one
language model, loading took 23 to 246 s next to vision and the NVMe on the one
PCIe lane, and a process of the group that ends can take vision down. Because
detection drops to about 2 frames/s while the model writes, it is only asked
while the robot stands (`services/agent/see.py`), never for obstacles.

Tested beforehand 2026-12-26 with the same model in Ollama's 4-bit version on
another machine, with the agent's own prompts: 100 COCO pictures of rooms, 588
yes/no questions each, against COCO's labels.

| Question, picture | there: yes | of these small (<1 % of the picture) | not there: no |
|---|---|---|---|
| German, 336x336 | 248/288 (86 %) | 75/106 | 286/300 (95 %) |
| English, 336x336 | 271/288 (94 %) | 92/106 | 278/300 (92 %) |
| German, 640x640 | 255/288 (88 %) | 83/106 | 282/300 (94 %) |

Some of the 14 wrong German "yes" are things COCO did not label (a desk as
"Tisch"). So the second look at an unsure find asks in English. Stricter
wordings made it worse (12 pictures, `spikes/vlm/bench_pictures.py`).
Descriptions of rooms were mostly right, with a slip now and then (a kitchen
called a living room), in clumsy German. Its small talk is weaker than
Qwen3-1.7B's ("Ich bin in der Luft").
The HEF is quantized differently, so this says nothing final about the card.

To measure on the robot: `python -m spikes.vlm.bench_pictures` (answers and
times), frame rate meanwhile.

## Open questions, to measure on the robot

- Whether the Fusion HAT+ supplies the module's peak while the servos walk.
- Detection at 640x640 from the 300x300 lores frame: small objects gain
  nothing until `[camera] lores` grows, which costs CPU for floor and flow.
- SC-DepthV3 in centimetres: on three COCO photos its order of near and far
  agrees with MiDaS on the CPU (rank correlation 0.95 and 0.83 in rooms, 0.20
  on a snow slope); 12 ms per frame. The distances on the robot's own floor
  are not measured yet.
- Language models: `hailo-ollama` speaks the OpenAI API, so `OpenAiBrain`
  could use it. Hailo lists 5 to 10 tokens/s for models of 1 to 2 B. Gemma 4
  E2B (5.5 tokens/s) needs a runtime newer than 5.4.0, the archive has 5.1.1.
  The fine-tuned FunctionGemma stays on the CPU for now. Since 2026-12-23 the
  small-vocabulary version compiles with DFC 5.5 and a community compiler: the
  `DIVIDE_BY_WORDS` error came from a context cut between a matmul and its
  reshape, and `resources_param` with 50 % utilization avoids it. HailoRT 5.5
  also needs a 0/1 attention mask (that compiler assumes the 5.3 format). The
  HEF loads in 0.6 s and gives the first token after 0.14 s, but the text is
  nonsense, with 2 layers as with 18, so the cause is systematic and not found.

## Sources

- [Hailo-10H M.2 module](https://hailo.ai/products/generative-ai-accelerators/hailo-10h-m-2-generative-ai-acceleration-module/), [datasheet](https://hailo.ai/hailo-files/hailo-10h-m-2-key-m-et-datasheet-en/)
- [Raspberry Pi AI software](https://www.raspberrypi.com/documentation/computers/ai.html)
- [Vision models](https://github.com/hailo-ai/hailo_model_zoo), [language models](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst)
- [Trixie packaging pitfalls](https://community.hailo.ai/t/missing-debian-trixie-packages-in-developer-zone-original-ai-hat-2-manual-gives-non-working-device/19450), [kernel 6.18](https://community.hailo.ai/t/hailo-10h-working-on-kernel-6-18-34-rpi-5-using-pr-52-hailort-5-3-0/19511)
