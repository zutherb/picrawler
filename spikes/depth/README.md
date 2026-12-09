# Spike M-V2: depth from the camera instead of a ToF sensor

Goal: find out whether a monocular depth network on the Coral (or the
Pi 5's CPU) can stand in for a VL53L5CX: an 8 x 8 grid of distances
ahead, including things the camera's floor edge misses (table edges,
overhangs). The result decides whether `services/vision` gets a depth
output for the mapper and the body's interlock, or whether a ToF sensor
is needed after all.

How it works (`depthgrid.py`): MiDaS predicts relative inverse depth, right
up to an unknown scale and offset. The floor fixes both: for floor pixels
(`services/vision/floor.floor_mask`) the camera geometry
(`services/vision/geometry.py`) knows the true depth, so a least-squares fit
over them turns every pixel into centimetres. The grid takes a low
percentile of the forward distance per cell and marks cells clearly closer
than the floor would be as obstacles.

## Acceptance

- Edge TPU: `edgetpu_compiler` maps at least 90 % of the operations to the
  TPU (see the `.log`).
- Speed: median at most 50 ms per frame on the TPU, or at most 150 ms on
  the CPU as a fallback (the floor flow and detector also need time).
- Floor fit: `fit_rms_rel` at most 0.15 on frames with visible floor.
- Accuracy, three scenes measured with a tape (wall at 50 cm and 100 cm,
  a chair, a table edge at crawler height): the centre cell within 15 %
  of the tape (`--truth-cm`), and the table edge shows as obstacle cells
  where `sensor/vision/floor` sees free floor.
- Side by side: the detector's frame rate with depth running as well
  (later, once both share the TPU in one process).

## Candidates

| Model | Source | Format | Use |
|---|---|---|---|
| MiDaS v2.1 small int8 | [nxp/midas-v2-imx](https://huggingface.co/nxp/midas-v2-imx), `assets/quantized_tflite_model/midas_v2_1_small_quant.tflite` (MIT, Intel ISL) | full-integer inside, float in/out | compile for the Edge TPU |
| MiDaS small fp16 | [litert-community/MiDaS-small](https://huggingface.co/litert-community/MiDaS-small), `midas_small_256_fp16.tflite` (MIT) | fp16 | CPU baseline |

Both take 256 x 256 RGB scaled to 0..1 (`--scaling unit`, the default).

## Already checked on the Mac (no Pi needed)

- Operators of the int8 model: QUANTIZE 1, CONV_2D 73, DEPTHWISE_CONV_2D 24,
  ADD 27, RELU 7, RESIZE_BILINEAR 5, DEQUANTIZE 1. All but the first and
  last are on the Edge TPU's list; RESIZE_BILINEAR has conditions, the
  compiler log will tell.
- Input scaling: with /255 the int8 model matches the fp16 model with
  correlation 0.996 on NXP's sample image, with raw 0..255 only 0.92 (a
  washed-out top-to-bottom gradient). That gradient fits the floor very
  well and misses obstacles, so the floor fit alone cannot judge a model:
  look at the PNGs too.
- CPU on an M-series Mac: int8 17 ms, fp16 50 ms. Not the Pi's numbers.
- The pipeline runs end to end (`bench_depth.py` on NXP's sample image).

## Edge TPU compiler (done on the Mac with podman)

Edge TPU Compiler 14.1 on the unpatched int8 model: 109 of 138 operations
on the TPU (79 %, below the 90 % target). All five RESIZE_BILINEAR fail
with "Operation version not supported" (version 3, half_pixel_centers),
the first one splits the graph and the decoder behind it runs on the CPU
(13 CONV_2D, 6 ADD, 3 RELU at the high resolutions). Parameters: 7.03 MiB
cached on the chip, 9.03 MiB streamed from the host per frame.

`patch_resize.py` rewrites the resizes to version 1 (half_pixel_centers
off). Cost on NXP's sample image: correlation with the fp16 model 0.991
instead of 0.996. Compiled again: **136 of 138 operations on the TPU
(98.6 %)**, one subgraph; only QUANTIZE (in) and DEQUANTIZE (out) stay on
the CPU. Acceptance for the compiler met. Open: 6.97 MiB of parameters
fit on the chip, 10.78 MiB are streamed over PCIe for every frame, which
will cost time; the Pi measurement shows how much.

```bash
python3 -m spikes.depth.patch_resize midas_v2_1_small_quant.tflite midas_v2_1_small_quant_hpc0.tflite
spikes/depth/compile.sh midas_v2_1_small_quant_hpc0.tflite
```

## On the Pi

0. Models: download the two files above to `/var/lib/picrawler/depth/`
   (or anywhere). Compile the int8 one on a machine with docker or podman
   (Google's Coral apt repository is gone; the script fetches the last
   compiler bundle from GitHub, pinned and checksummed):

   ```bash
   spikes/depth/compile.sh midas_v2_1_small_quant.tflite
   # podman with a dedicated machine:
   CONTAINER_CONNECTION=picrawler-build spikes/depth/compile.sh midas_v2_1_small_quant.tflite
   ```

   Note the operation summary from `midas_v2_1_small_quant_edgetpu.log`
   and copy `midas_v2_1_small_quant_edgetpu.tflite` to the Pi.

1. Frames, with the vision service running (it keeps the camera; frames
   come from its snapshot URL, faces blurred). Put the crawler in front of
   each scene and measure the distance straight ahead with a tape:

   ```bash
   cd /opt/picrawler/src
   sudo -u picrawler /opt/picrawler/venv/bin/python -m spikes.depth.bench_depth --capture 3 \
       --out /tmp/depth/wall-50
   ```

2. Measure, with the vision service stopped (the Edge TPU serves one
   process at a time):

   ```bash
   sudo systemctl stop picrawler-vision
   PY=/opt/picrawler/venv/bin/python
   $PY -m spikes.depth.bench_depth --tpu --model midas_v2_1_small_quant_edgetpu.tflite \
       --images '/tmp/depth/wall-50/*.jpg' --truth-cm 50 --out /tmp/depth/results
   $PY -m spikes.depth.bench_depth --model midas_small_256_fp16.tflite --model midas_v2_1_small_quant.tflite \
       --images '/tmp/depth/wall-50/*.jpg' --truth-cm 50 --out /tmp/depth/results
   sudo systemctl start picrawler-vision
   ```

   Each model prints one JSON line; the PNGs show the camera frame, the
   depth map (amber = near) and the grid (red = obstacle). Put the JSON
   lines and a sentence per scene under "Results".

The paths above assume the Ansible layout (`picrawler_src_dir`,
`picrawler_venv`); check `deploy/ansible/roles/picrawler/defaults/main.yml`
if yours differ. The camera geometry comes from `/etc/picrawler/vision.toml`;
calibrate it first (see `services/vision/geometry.py`), the floor fit
depends on it.

## Results

(pending: the Pi 5 is being replaced)
