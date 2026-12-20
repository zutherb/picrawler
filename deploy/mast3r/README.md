# MASt3R reconstruction server (workstation side)

A standalone MCP server (JSON-RPC 2.0 over HTTP, POST /mcp) running on a
GPU workstation in the LAN, not on the robot's Pi (MASt3R needs a real
GPU; the Pi has none). Two ways from photos to 3D:

| | `reconstruct_3d` (MASt3R) | photo set tools (COLMAP) |
|---|---|---|
| Input | 2 to 4 base64 JPEGs in the call | 8 to 150 photos, uploaded with curl |
| Good for | a quick look at a room from a few robot photos | a clean model of one object, photographed all around |
| Result | loose point cloud (`.ply`) | closed, coloured mesh (GLB), web viewer, preview, cloud |
| Scale | metres, estimated | none |
| Licence of the method | CC BY-NC-SA 4.0, non-commercial | COLMAP is BSD |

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

## Photo sets (COLMAP)

Dozens of photos do not fit into a tool call and the work takes many
minutes, so there are three tools instead of one:

1. `create_photo_set` returns an id and an upload address.
2. `for f in *.jpg; do curl -sSf -T "$f" https://<server>/upload/<id>/; done`
3. `reconstruct_photos` starts the job and returns at once (one job at a time).
   Options: `credit` (attribution, stored in the GLB and shown in the
   viewer), `remove_ground`, `crop`.
4. `reconstruction_status` gives the step, later the links
   `https://<server>/files/<id>/{viewer.html,model.glb,cloud.ply,preview.png}`.

The id is 128 random bits and the only key to that one set, so uploads and
downloads need no bearer token. Treat the address as a secret; the server
log shortens it.

`photo_sets.py` keeps the sets (standard library only, tested in
`tests/test_mast3r_photos.py`), `photogrammetry.py` computes: COLMAP camera
poses (CPU), one plane-sweep depth map per photo (PyTorch, so ROCm works;
COLMAP's own dense stereo is CUDA-only), fusion, Poisson surface, export.
Both files must lie next to `reconstruct_server.py`. COLMAP comes as a wheel
into its own folder, the container's Python packages stay as they are:

```
pip install --no-deps --target /work/colmap_lib pycolmap   # PYCOLMAP_PATH to change it
```

Sets stay in `/work/photo_sets` (`PHOTO_DIR`) until someone deletes them.
Links use the address of the request; set `PUBLIC_URL` if that is wrong.

Good photos: sharp, all around the object in two heights, about 70 %
overlap, one camera and zoom, nothing moving. Smooth, shiny or transparent
surfaces fail.

## Network exposure: loopback only, reached via `tailscale serve`

The server binds `127.0.0.1` by default (`HOST` env var to change it) -
deliberately not reachable from anywhere else, including a Docker
bridge network. If this runs in a container (as in testing here), run
it with **`--network host`**, not the default bridge network, so that
"127.0.0.1 inside the container" and "127.0.0.1 on the actual
workstation" are the same address - otherwise nothing outside the
container's own network namespace, including `tailscale serve` running
on the host, could reach it at all:

```
docker run -d --name mast3r --network host \
  --device=/dev/kfd --device=/dev/dri/renderD128 \
  -v /path/to/work:/work \
  <your-rocm-or-cuda-image> python3 /work/reconstruct_server.py
```

Then expose it over the tailnet with a trusted cert instead of plain
HTTP, exactly as for the robot's own `services/mcp` (see
`deploy/ansible/roles/tailscale/` and
`docs/target-architecture.md` section 12):

```
tailscale serve --bg --https 8096 http://127.0.0.1:8095
```

This reaches the server at `https://<node>.<tailnet>.ts.net:8096/mcp`
from anywhere in the tailnet, while the bridge-network / open-LAN path
that existed when this ran with the default Docker network (`0.0.0.0`
inside the container, reachable from the container's bridge IP) is
gone entirely - confirmed by `curl` against the bridge IP returning
connection refused after switching to `--network host` and `127.0.0.1`.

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
- Every bodyless response (`401`/`403`/`429`/`405`/`202`) sends an
  explicit `Content-Length: 0`. Found the hard way: without it, a
  HTTP/1.1 keep-alive client (`curl`, not Python's `urllib`) cannot
  tell the empty body ended and hangs until its own timeout instead of
  seeing the status code at once.

Resolved, not just narrowed: the server now binds `127.0.0.1` only (see
"Network exposure" above) - the container/bridge-network exposure this
paragraph used to warn about is gone when run with `--network host` as
documented. The bearer token, lockout and rate limit remain real
defenses for anyone who does reach the loopback address (the tailnet, or
a login on the workstation itself), they are not the only layer.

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
