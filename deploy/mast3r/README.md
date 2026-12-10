# MASt3R reconstruction server (workstation side)

A standalone MCP server (JSON-RPC 2.0 over HTTP, POST /mcp) running on a
GPU workstation in the LAN, not on the robot's Pi (MASt3R needs a real
GPU; the Pi has none). One tool: `reconstruct_3d`, taking 2 to 4 base64
JPEGs and returning a point count, extent and a saved `.ply` file.

This server knows nothing about the robot. The intended use is an MCP
client (e.g. Claude Code) connected to BOTH this server and the robot's
own MCP server (`services/mcp` in this repo) at once, doing the
orchestration itself: `capture_frame` on the robot, `turn`, `capture_frame`
again, then `reconstruct_3d` here with the two images. There is no
robot-side tool that calls this server directly - that was an earlier,
more tightly-coupled design (an HTTP client baked into a `scan3d` robot
tool) that got replaced with this one once the actual use case turned out
to be "one MCP client talks to two independent MCP servers", not "the
robot calls the workstation".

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
python3 reconstruct_server.py   # PORT env var, default 8095 (not 8090 -
    # the robot's own services/mcp also listens on 8090; keep them distinct
    # even though they run on different machines)
```

On first run it writes a random bearer token to `/work/reconstruct_token.txt`
(or wherever `TOKEN_FILE` points); whatever MCP client calls `reconstruct_3d`
needs that token as its `Authorization: Bearer ...` header.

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

## Hardening

Ported inline from `services/mcp/app.py` and `services/web/auth.py`
(copied, not imported - this file stays standalone, no dependency on the
picrawler repo's package layout):

- Constant-time bearer-token check (`hmac.compare_digest`), not `!=`.
- **Lockout**: 10 bad tokens from one address within 60s locks that
  address out for 300s (`429`, `Retry-After: 300`) - including requests
  with the *correct* token once locked, since the lock is per-address,
  not per-token.
- **Rate limit**: `CALLS_PER_MINUTE` (default 20) calls per address per
  minute; over that, `429` with `Retry-After: 10`.
- **Origin check**: a non-empty `Origin` header not in `ALLOWED_ORIGINS`
  (env var, comma-separated) is refused with `403` - guards against
  DNS rebinding from a browser page; an MCP client sends no Origin at
  all and is unaffected.

Still true regardless of the above: this binds `0.0.0.0` inside its
container, so anything that can already reach the container's bridge
network (not just the Tailscale/LAN path) hits it over **plain HTTP**,
protected only by the bearer token - the hardening narrows the blast
radius of a stray exposure, it does not make this a server you should
expose beyond a LAN or a tailnet.

## Verified so far

Real `initialize`/`tools/list`/`tools/call` JSON-RPC round trips over HTTP
with bearer-token auth: `reconstruct_3d` with a real 2-image pair returned
196608 points, correct error replies for a wrong token (401), too few
images (`isError: true`, not a transport error) and an unknown tool name
(JSON-RPC -32602). Also real: three further example reconstructions with
the Chateau pair and a 3-image NLE tower set, 98k-471k points depending on
confidence filtering and image count.

Also verified over Tailscale: `tailscale serve --bg --https 8096
http://<container-ip>:8095` exposes this server at
`https://<tailnet-node>.<tailnet>.ts.net:8096/mcp` with a real trusted
cert (Tailscale's HTTPS Certificates feature, enabled once in the admin
console) - full `initialize`/`tools/list`/`tools/call` round trip through
that URL worked identically to the direct container-IP call, same 196608
points. `tailscale set --operator=<user>` once (as root) lets that user
run `tailscale serve`/`status` without sudo afterwards.

Also verified: the Lockout and RateLimiter hardening against the real
server - 10 bad tokens in a row from one address correctly produced a
429 with Retry-After: 300 on the 10th attempt (even for a subsequent
request with the *correct* token, confirming the lock is per-address);
20 calls per minute correctly produced a 429 with Retry-After: 10 on the
21st. The main reconstruct_3d path was re-verified after this change and
still returns the same 196608-point result for the Chateau pair.

## Not yet done

Not tested: the robot's own `capture_frame` tool feeding real camera JPEGs
into this server over an actual network hop (only MASt3R's own demo images
have been used so far). An MCP client actually driving both this server
and the robot's MCP server together in one session - the intended use
case - is also unverified end to end.
