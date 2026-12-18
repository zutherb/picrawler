# Moving from the Coral to a Hailo-10H

Plan for replacing the Coral Edge TPU by a Hailo-10H M.2 module (8 GB) on
Seeed Studio's PCIe 3.0 to dual M.2 HAT, next to the existing NVMe.
Status 2026-12-18: software prepared, **nothing run on a Hailo yet**.

## Hardware

| | today | planned |
|---|---|---|
| Carrier | Pineboards HatDrive! AI, ASM1182e, PCIe Gen 2 | Seeed dual M.2 HAT, ASM2806, up to Gen 3 x1 |
| Accelerator | Coral Edge TPU | Hailo-10H, 8 GB, M.2 key M |
| Slots | | both key M, 2230 to 2280; the HAT mounts under the Pi, the 40-pin header stays free for the Fusion HAT+ |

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
- Seeed lists Hailo-8/8L, not the 10H. Hailo specifies PCIe x4; x1 through
  the switch is expected to work (the Raspberry Pi AI HAT+ 2 is x1) but unproven here.

## Software

| Job | Coral | Hailo-10H |
|---|---|---|
| Objects | SSD MobileNet v2, 300x300 | YOLOv8s, 640x640 |
| Faces (blurring) | SSD MobileNet v2 face | SCRFD 2.5g |
| Depth grid | MiDaS small | SC-DepthV3, **off** until compared |
| Commands, speech | CPU | unchanged, CPU |

- Packages from Raspberry Pi's archive: `h10-hailort-pcie-driver`,
  `h10-hailort`, `python3-h10-hailort`, all 5.1.1, held. They conflict with the
  Hailo-8 packages (`hailo-all`). The driver compiled cleanly against
  6.18.65+rpt-rpi-v8 on the robot (not loaded).
- Models: model zoo v5.1.0 for hailo10h. There is no v5.1.1 set; runtime 5.1.1
  parses the v5.1.0 files. Hailo-8 files do not work.
- `services/vision/hailo.py` has the classes; a model path ending in `.hef`
  selects them (`inference.make_detector`).
- Ansible finds the card (`pcie_hailo_enabled: auto`), installs the packages,
  downloads the models and writes `vision.toml`. The 4K page kernel stays.
- System tab: "Hailo-10H" replaces the Coral line. Its temperature is not shown yet.
- `rl_coral/` and `spikes/coral|depth` need the Coral; they stop working.

## Steps

To measure both cards against each other first: `spikes/accel/README.md`.

1. Back up: `/var/lib/picrawler`, `/etc/picrawler` and the calibration file.
   Keep the Coral and the HatDrive for the way back.
2. `sudo rpi-eeprom-update -a`, then `sudo poweroff`, disconnect the battery.
3. Swap the carrier, NVMe first, **without the Hailo**. Boot and check:
   `lspci` shows ASM2806 and the NVMe, `findmnt /mnt/picrawler-data`, no new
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
8. Only when all of this is stable for a day: `pcie_gen: 3`, repeat 6 and 7.

Way back: put the HatDrive and Coral in, run the playbook. `auto` picks the
Coral's driver and models again.

## Open questions, to measure on the robot

- Whether the Fusion HAT+ supplies the module's peak while the servos walk.
- Detection at 640x640 from the 300x300 lores frame: small objects gain
  nothing until `[camera] lores` grows, which costs CPU for floor and flow.
- SC-DepthV3 against MiDaS (`spikes/depth`): its output formula in `HailoDepth`
  is taken from memory of Hailo's postprocessing, not verified. Until then there is no
  depth grid, so also no 3D room points and no depth-based obstacles.
- Language models: `hailo-ollama` speaks the OpenAI API, so `OpenAiBrain`
  could use it. Hailo lists 5 to 10 tokens/s for models of 1 to 2 B. Gemma 4
  E2B (5.5 tokens/s) needs a runtime newer than 5.4.0, the archive has 5.1.1.
  The fine-tuned FunctionGemma is not available as HEF and stays on the CPU.
- Whether vision and `hailo-ollama` can share the card (group id `SHARED`).

## Sources

- [Seeed dual M.2 HAT](https://www.seeedstudio.com/PCIe3-0-to-dual-M-2-hat-for-Raspberry-Pi-5-p-6358.html), [wiki](https://wiki.seeedstudio.com/raspberry_pi_5_uses_pcie_hat_dual_hat/)
- [Hailo-10H M.2 module](https://hailo.ai/products/generative-ai-accelerators/hailo-10h-m-2-generative-ai-acceleration-module/), [datasheet](https://hailo.ai/hailo-files/hailo-10h-m-2-key-m-et-datasheet-en/)
- [Raspberry Pi AI software](https://www.raspberrypi.com/documentation/computers/ai.html)
- [Vision models](https://github.com/hailo-ai/hailo_model_zoo), [language models](https://github.com/hailo-ai/hailo_model_zoo_genai/blob/main/docs/MODELS.rst)
- [Trixie packaging pitfalls](https://community.hailo.ai/t/missing-debian-trixie-packages-in-developer-zone-original-ai-hat-2-manual-gives-non-working-device/19450), [kernel 6.18](https://community.hailo.ai/t/hailo-10h-working-on-kernel-6-18-34-rpi-5-using-pr-52-hailort-5-3-0/19511)
