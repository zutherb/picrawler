# Coral against Hailo-10H

Same frames, the vision service's own classes, one card at a time. This
compares the two solutions (SSD MobileNet 300x300 against YOLOv8s 640x640,
MiDaS against SC-DepthV3), not the bare chips. Times include scaling and
postprocessing, not decoding or the camera.

Everything lies on the SD card in `/home/picrawler/bench` (frames, models, own
Python environment, Hailo packages), so it runs without the NVMe. The frames
show the home: they stay on the robot and out of git.

## Public data, for everybody

`public.py` downloads the same bytes for everybody (pinned by SHA-256):

- 500 images of [COCO val2017](https://cocodataset.org) with their truth: the
  first ones with 640x480 pixels. Annotations CC BY 4.0, the images keep their
  Flickr licences.
- Four of [Intel's sample videos](https://github.com/intel-iot-devkit/sample-videos)
  (CC BY 4.0): street, walking faces, classroom, bottles.

```bash
cd ~/bench
(cd src && python3 -m spikes.accel.public ../public)     # 110 MB stay, 240 MB more on the way
./measure.sh coral public public                         # timing twice, then the videos
cd src && ../venv/bin/python -m spikes.accel.bench compare ../coral-public-1.json --truth ../public/truth.json
```

On another machine: `src` is this repository, `venv` has numpy, pillow and
ai-edge-litert, ffmpeg and the Edge TPU runtime come from the system. `models`
needs the files named in `bench.py`: the two SSD models and `coco_labels.txt`
from [google-coral/test_data](https://github.com/google-coral/test_data), MiDaS
compiled as in `spikes/depth`, the Hailo files from the model zoo
(`docs/hailo-10h.md`).

- **Images:** an object counts as found with the right label and an IoU of at
  least 0.5, at the service's own settings (score 0.4, at most 10 objects). This
  is not COCO's mAP and not comparable with published values.
- **Videos** play in real time like a camera, the newest frame is always taken:
  frames done per second, frames skipped, age of a frame when its result is
  ready. Once with the object model only, once with all three. `blinks_per_100`
  = labels gone or there for one frame only, per 100 frames, over every frame.
  There is no truth for the videos.
- Not measured: how good faces and depth are, and the camera and web stream.

## Coral alone on the HatDrive

The same conditions the Hailo will get later: no NVMe, everything from the SD
card, so the robot services are off. The Coral goes straight into the E-key
slot, without the adapter. Do not run the playbook meanwhile.

```bash
cd ~/bench
lspci -nn | grep 1ac1 && ls /dev/apex_0      # card and driver
./measure.sh coral hatdrive-sd               # two runs
vcgencmd get_throttled                       # must be 0x0
cd src && ../venv/bin/python -m spikes.accel.bench compare ../coral-hatdrive-1.json ../coral-hatdrive-sd-1.json
```

## Hailo-10H on the SunFounder Raft

ASUS UGen300 M.2 in one slot of the SunFounder Dual NVMe Raft (same ASM1182e
switch and Gen 2 x1 link as the HatDrive), no NVMe, robot services off, the
original Pi power supply, servos idle. Do not run the playbook meanwhile:
without the NVMe it would write to the SD card.

Raspberry Pi's 5.1.1 packages cannot start this module (no firmware for board
SKU 10, `docs/hailo-10h.md`). Driver (DKMS, installed by hand with `sudo make
install_dkms`), firmware and HailoRT 5.3.0 come from Hailo's public sources;
HailoRT and its Python binding are built into `~/bench` without root:

```bash
cd ~/bench/hailo-src        # hailort-drivers, hailort (master-v5.3.0), fw-5.3.0
cmake -S hailort -B hailort/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$HOME/bench/hailort-5.3.0
cmake --build hailort/build -j3 && cmake --install hailort/build
cd hailort/hailort/libhailort/bindings/python/platform
CMAKE_PREFIX_PATH=$HOME/bench/hailort-5.3.0 ~/bench/venv/bin/pip wheel --no-build-isolation --no-deps -w ../wheels .
~/bench/venv/bin/pip install --no-deps ../wheels/hailort-*.whl
cd ~/bench
./measure.sh hailo raft && ./measure.sh hailo public public
./measure.sh hailo-ssd raft && ./measure.sh hailo-ssd public public    # the Coral's SSD on the Hailo
```

`bench run --lores 300` gives the Hailo the 300x300 frames of today's service
instead of 640x640.

## Detection quality

`compare --truth truth.csv` counts hits, misses and false alarms per label
(not positions). One line per checked frame, only the name when it is empty:

```
20261206-162812-0007.jpg,chair,chair,potted plant
20261206-162812-0012.jpg
```

Faces cannot be judged with the present frames: they come from the web UI's
recordings, where faces are already blurred. The recordings are 960x540.

## Results

Coral on the Pineboards HatDrive (PCIe Gen 2 x1), 2026-12-18, 234 frames from
six recordings, 3 passes, run twice with equal results. The other robot
services were running, the vision service was stopped.

| | median ms | p95 ms | CPU ms |
|---|---|---|---|
| objects | 6.2 | 6.6 | 1.3 |
| faces | 6.8 | 6.9 | 2.0 |
| depth | 38.9 | 39.0 | 5.0 |
| all in turn | 97.2 | 97.4 | 9.3 |

In turn costs 45 ms more than the sum of the three (51.9 ms), probably because
the models evict each other from the Edge TPU's small on-chip memory. Coral
58 to 61 C, no under-voltage.

Repeated on 2026-12-19 after refitting the HatDrive, again with the NVMe and the
robot services: medians within 0.2 ms, same detections. Coral 42 to 52 C (cold start).

### Public data

Coral on the HatDrive, 2026-12-19, vision service stopped, the other robot
services running. Two runs with equal detections, Coral 54 to 59 C, no
under-voltage.

| | median ms | p95 ms | CPU ms |
|---|---|---|---|
| objects | 6.2 | 6.6 | 1.4 |
| faces | 7.3 | 7.5 | 2.5 |
| depth | 38.8 | 38.9 | 5.0 |
| all in turn | 97.6 | 97.8 | 9.8 |

Objects: 1151 of 3873 found (29.7 %), 305 false alarms, 79.1 % of the
detections right. Size decides (share of the image's area):

| object covers | found |
|---|---|
| 10 % or more | 620 of 764 (81 %) |
| 1 to 10 % | 409 of 1287 (32 %) |
| less than 1 % | 129 of 1822 (7 %) |

(The sizes are matched separately, so their sum is slightly above 1151.)

| video, 20 s | frames/s | objects only: skipped | all three: frames/s | skipped | age p95 ms | blinks per 100 |
|---|---|---|---|---|---|---|
| bottle-detection | 29.8 | 0 | 10.3 | 391 of 597 | 129 | 0.5 |
| classroom | 30 | 0 | 10.3 | 393 of 600 | 129 | 3.2 |
| face-demographics-walking | 12 | 0 | 10.3 | 33 of 240 | 176 | 0.0 |
| person-bicycle-car-detection | 12 | 0 | 10.3 | 33 of 240 | 176 | 3.8 |

### Hailo-10H

ASUS UGen300 M.2 on the SunFounder Raft (PCIe Gen 2 x1), HailoRT 5.3.0,
2026-12-22, everything else as above; two runs each with equal detections,
Pi 46 to 50 C, no under-voltage. `hailo` = YOLOv8s 640x640, SCRFD-2.5G,
SC-DepthV3 (model zoo v5.1.0); `hailo-ssd` = the Coral's object model
(SSD MobileNet v2 300x300, same TF1 checkpoint, zoo v5.3.0) on the same
300x300 frames, SCRFD-500M, SC-DepthV3. No SSD face model or MiDaS is
compiled for the Hailo-10H, so faces and depth stay different models.

Public data, median / p95 / CPU ms:

| | coral | hailo | hailo-ssd |
|---|---|---|---|
| objects | 6.2 / 6.6 / 1.4 | 21.4 / 22.1 / 2.5 | 13.7 / 14.2 / 1.6 |
| faces | 7.3 / 7.5 / 2.5 | 27.6 / 28.1 / 12.1 | 28.0 / 29.3 / 12.4 |
| depth | 38.8 / 38.9 / 5.0 | 13.9 / 14.1 / 5.9 | 13.0 / 14.4 / 5.4 |
| all in turn | 97.6 / 97.8 / 9.8 | 70.9 / 72.0 / 22.0 | 63.0 / 65.5 / 21.4 |

The home frames give the same picture (all in turn: Coral 97.2, hailo 68.0,
hailo-ssd 60.0 ms).

| objects found (of 3873) | found | false alarms | detections right |
|---|---|---|---|
| coral (SSD) | 1151 (29.7 %) | 305 | 79.1 % |
| hailo (YOLOv8s) | 1765 (45.6 %) | 371 | 82.6 % |
| hailo-ssd (SSD) | 1243 (32.1 %) | 310 | 80.0 % |

Videos, all three models: Coral 10.3 frames/s (age p95 129-176 ms), hailo
14.5-14.7 (69-101 ms), hailo-ssd 16.9 (61-92 ms); objects alone keep up with
30 frames/s on all three.

- The same small model takes twice as long on the Hailo as on the Coral
  (13.7 against 6.2 ms): one frame at a time over PCIe and the runtime costs
  more than the network itself. Hailo's own figure for this model, 450
  frames/s, needs several frames in flight.
- The Hailo wins the round only through depth (14 against 39 ms), and costs
  twice the CPU, mostly SCRFD's decoding in Python (~12 ms). SCRFD-500M is
  no faster than 2.5G: the time is the 640x640 input and the decoding.
- YOLOv8s finds half again as many objects as SSD, with fewer false persons.
- The 4K page kernel and the Coral's settings stayed; the Hailo did not need
  more.
