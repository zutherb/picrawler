# Spike M-V1: LiteRT on the Pi 5 GPU (VideoCore VII)

Question: can we offload anything useful to the Pi 5 GPU with LiteRT, now
that Google announced GPU inference on the Pi 5 through LiteRT's WebGPU
(Vulkan) backend (August 2026)? Candidates were a float face detector
(to take load off the Coral) and a segmentation model for the floor map
(`services/vision/floor.py` is a colour heuristic).

**Result (2026-12-05): no. On our Pi the LiteRT GPU path does not run on the
GPU at all.** Dawn (the WebGPU implementation inside LiteRT) rejects the
V3D Vulkan driver and silently falls back to Mesa's `llvmpipe`, a Vulkan
driver that runs on the CPU. That fallback is 25-35x slower than plain
XNNPACK on the CPU. Keep detection on the Coral and other models on the
CPU; re-test when Mesa or LiteRT changes (one command, see below).

Blog post that covers this result: [Part 5: What the Robot Sees – the Vision Service, the Edge Accelerator, and the Local Map](https://bernd-zuther.de/en/blog/2026/12/28/picrawler-part-5-vision-edge-accelerator-local-map/).

## What was tested

- Pi 5 8 GB, Debian 13 (trixie), kernel 6.18.65+rpt-rpi-v8,
  Mesa 26.2.7 (`mesa-vulkan-drivers`, V3DV, Vulkan 1.3), libvulkan1 1.4.309
- `ai-edge-litert==2.4.1` (the version the vision service already pins).
  Its aarch64 wheel ships `libLiteRtWebGpuAccelerator.so`; nothing else
  needs to be installed.
- LiteRT `CompiledModel` API with `HardwareAccelerator.GPU | CPU`
- All robot services running (as in normal operation); the Pi has **no
  active cooling** and was at 85-89 °C and throttled (`0xe0006`, V3D clock
  500 MHz instead of 800). CPU numbers are therefore the throttled ones.

## Why the GPU is not used

LiteRT's log (`bench.py --log`) shows:

```
Warning: Vulkan shaderUniform*ArrayDynamicIndexing required.
 - While initializing adapter (backend=BackendType::Vulkan)
Selected adapter: llvmpipe (LLVM 19.1.7, 128 bits), arch=software, ... adapterType=CPU / Software
```

`vulkaninfo` confirms that V3DV reports
`shaderUniformBufferArrayDynamicIndexing`,
`shaderSampledImageArrayDynamicIndexing`,
`shaderStorageBufferArrayDynamicIndexing` and
`shaderStorageImageArrayDynamicIndexing` as `false`. Dawn requires them.
With only the Broadcom driver visible
(`VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/broadcom_icd.json`) model
creation fails instead of falling back. Google's post gives no Mesa version
or setup steps, so their setup must differ (newer Mesa or a patched Dawn).

## Measurements

Median latency per inference in ms (input filled with random data, output
read back after each run). `cpu/inf` is the CPU time the process spends per
inference.

| Model | Input | CPU, 4 threads | CPU, 1 thread | "GPU" (= llvmpipe) |
|---|---|---|---|---|
| BlazeFace short range (MediaPipe, fp16) | 128×128 | **2.7-2.9** (cpu/inf 7.5) | 5.2 | 74 (cpu/inf 145) |
| SSD MobileNet v2 face, quant (CPU twin of our Coral face model) | 320×320 | 67 (cpu/inf 158) | 155 | not measured (1) |
| DeepLab v3 (MediaPipe, fp32) | 257×257 | 40-42 (cpu/inf 96) | 81 | 1122 |
| EfficientDet-Lite0 (MediaPipe, fp32) | 320×320 | 65-67 (cpu/inf 153) | 122 | 1535 |

(1) The first run timed only the submit on the GPU path (fixed in
`bench.py`); it was not repeated for this model.

Raw data: `results/picrawler-20261205.jsonl`, environment:
`results/picrawler-20261205-env.txt`.

What else came out of it:

- **BlazeFace on the CPU costs almost nothing** (~3 ms, ~7 ms of CPU time
  per frame). If the Coral ever becomes a bottleneck because object and
  face model share it, moving the face detector to the CPU is a cheap
  option; the GPU is not needed for that.
- A segmentation model for the floor (DeepLab-sized) costs ~40 ms and about
  one core while it runs. At 2-3 Hz that is affordable on the CPU, but it
  competes with Gemma and whisper (see `spikes/agent/`).
- On the GPU path `run_by_index()` returns before the GPU is done. Callers
  must read the outputs (or otherwise wait) before using them, and timing
  without that is meaningless.

## Re-run

```bash
./check_env.sh                 # Vulkan devices, Mesa version, LiteRT libs
python3 -m venv .venv && .venv/bin/pip install numpy ai-edge-litert==2.4.1
PYTHON=.venv/bin/python ./run_all.sh   # downloads models, writes results/<host>-<date>.jsonl
```

Single model with the full LiteRT log:

```bash
.venv/bin/python bench.py --model models/deeplab_v3.tflite --accel gpu+cpu --log
```

`bench.py` reports `gpu_adapter` and `gpu_is_software`; as long as it says
`llvmpipe` / `true`, the GPU is not used. Worth re-testing after a Mesa
update that enables the `*ArrayDynamicIndexing` features in V3DV or after a
LiteRT release that no longer needs them. `run_all.sh` also measures
latency with 3 busy CPU cores (`--load 3`) and the SoC power from the PMIC
(`--power`, `vcgencmd pmic_read_adc`); both only make sense once the real
GPU is used.

## Sources

- Google: [Mastering edge AI on Raspberry Pi with LiteRT and Gemma](https://developers.googleblog.com/en/mastering-edge-ai-on-raspberry-pi-with-litert-and-gemma/) (2026-08-11)
- [LiteRT GPU delegate](https://developers.google.com/edge/litert/performance/gpu)
- Models: [MediaPipe model files](https://ai.google.dev/edge/mediapipe/solutions/guide), [google-coral/test_data](https://github.com/google-coral/test_data)
