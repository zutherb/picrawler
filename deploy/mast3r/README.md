# MASt3R reconstruction server (workstation side of the scan3d tool)

Runs on a GPU workstation in the LAN, not on the robot's Pi (MASt3R needs
a real GPU; the Pi has none). The robot's `scan3d` tool
(`services/agent/scan3d.py`) sends two camera frames here and gets back a
point count, extent and a saved `.ply` file.

## Setup (verified on an AMD Strix Halo iGPU via ROCm 7.2, PyTorch
2.10.0+rocm7.2.4; should work the same on any CUDA box with the official
install, just without the ROCm detour below)

```
git clone --recursive https://github.com/naver/mast3r
cd mast3r
pip install scikit-learn roma gradio matplotlib tqdm opencv-python scipy \
    einops trimesh tensorboard 'pyglet<2' 'huggingface-hub[torch]>=0.22'
# torch/torchvision: install separately for your GPU; do NOT let the
# requirements.txt files above pull a CPU/CUDA build over an existing
# ROCm one.
mkdir -p checkpoints
wget -O checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth \
    https://download.europe.naverlabs.com/ComputerVision/MASt3R/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth

# this file expects to live at <mast3r clone>/../reconstruct_server.py,
# or adjust the sys.path.insert lines at the top to match your layout
python3 reconstruct_server.py   # PORT env var, default 8090
```

On first run it writes a random bearer token to `/work/reconstruct_token.txt`
(or wherever `TOKEN_FILE` points); put that path in the robot's
`agent.toml` under `[map3d]` as `token_file`.

## Known limitations (found running this on ROCm, not NVIDIA/CUDA)

- MASt3R's optional compiled RoPE CUDA kernel is NVIDIA-only; without it
  PyTorch falls back to a pure-Python RoPE implementation. Correct, slower.
- Some ROCm hipBLASLt matmul calls refuse with `HIPBLAS_STATUS_NOT_SUPPORTED`
  and PyTorch recovers via the unfused cuBLAS path automatically - also
  correct, also slower. On the Strix Halo iGPU above, a 2-image
  reconstruction took 20-50s; expect single-digit seconds on a real CUDA
  GPU with the compiled kernel.
- VRAM use was low in testing (~3 GB peak for 2 images at 512px), so the
  model itself is not the bottleneck on either backend; the above two
  fallbacks are.

## What this is not

Not a bundle-adjusted multi-view reconstruction: each ordered image pair's
point cloud is concatenated as-is, so overlapping views add redundant but
not perfectly aligned points. Fine for a one-shot "what does this look
like in 3D" scan; not a substitute for proper structure-from-motion if a
clean single mesh is ever needed.

## Not yet done

This script has not been tested against real images captured by the
robot's own camera, only against MASt3R's own Chateau demo pair and in
isolation over HTTP with a bearer token. End-to-end (robot -> this
server -> back to the robot's agent) is unverified.
