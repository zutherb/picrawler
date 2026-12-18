# Coral against Hailo-10H

Same frames, the vision service's own classes, one card at a time. This
compares the two solutions (SSD MobileNet 300x300 against YOLOv8s 640x640,
MiDaS against SC-DepthV3), not the bare chips. Times include scaling and
postprocessing, not decoding or the camera.

Everything lies on the SD card in `/home/picrawler/bench` (frames, models, own
Python environment, Hailo packages), so it runs without the NVMe. The frames
show the home: they stay on the robot and out of git.

## Both cards on the Seeed board

The Coral Dual Edge TPU needs an adapter from its E key to the board's M key;
the NVMe comes out. Robot on the bench, strong supply, servos idle. Do not run
the playbook meanwhile: without the NVMe it would write to the SD card.

```bash
cd ~/bench
lspci -nn | grep -E "1ac1|1e60"              # both cards
sudo apt install ./debs/*.deb && sudo reboot  # once, the Hailo driver
hailortcli fw-control identify
./measure.sh coral seeed
./measure.sh hailo seeed
vcgencmd get_throttled                       # must be 0x0
cd src && ../venv/bin/python -m spikes.accel.bench compare ../coral-seeed-1.json ../hailo-seeed-1.json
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

Hailo-10H: not measured yet.
