# 3D reconstruction server (workstation side)

A standalone MCP server (JSON-RPC 2.0 over HTTP, POST /mcp) running on a
GPU workstation in the LAN, not on the robot's Pi (the model needs a real
GPU; the Pi has none). Two ways from photos to 3D:

| | `reconstruct_3d` (MapAnything) | photo set tools (COLMAP) |
|---|---|---|
| Input | 2 to 8 base64 JPEGs in the call | 8 to 150 photos, uploaded with curl |
| Good for | a quick look at a room from a few robot photos | a clean model of one object, photographed all around |
| Result | loose point cloud (`.ply`) | closed, coloured mesh (GLB), web viewer, preview, cloud |
| Scale | metres, estimated | none |
| Licence of the method | Apache 2.0 (code and the `-apache` model) | COLMAP is BSD |

This server knows nothing about the robot. The intended use is an MCP
client (e.g. Claude Code) connected to BOTH this server and the robot's
own MCP server (`services/mcp` in this repo) at once, doing the
orchestration itself: `capture_frame` on the robot, `turn`, `capture_frame`
again, then `reconstruct_3d` here with the images. There is no
robot-side tool that calls this server directly - that was an earlier,
more tightly-coupled design (an HTTP client baked into a `scan3d` robot
tool) that got replaced with this one once the actual use case turned out
to be "one MCP client talks to two independent MCP servers", not "the
robot calls the workstation".

## Setup (verified on an AMD Strix Halo iGPU with ROCm 7.2 and PyTorch
2.10.0+rocm7.2.4)

MapAnything goes into its own venv. If PyTorch for your GPU is already
installed elsewhere, as here in a ROCm container, a `.pth` file makes it
visible, and pip then leaves it alone (check with `--dry-run` first):

```
mkdir -p /work/mapanything && cd /work/mapanything
git clone --depth 1 https://github.com/facebookresearch/map-anything repo
python3 -m venv venv
/opt/venv/bin/python -c "import site; print(site.getsitepackages()[0])" \
    > "$(venv/bin/python -c 'import site; print(site.getsitepackages()[0])')/base.pth"
venv/bin/pip install --dry-run ./repo    # must not list torch
venv/bin/pip install ./repo
venv/bin/python -c "from huggingface_hub import snapshot_download as d; \
    d('facebook/map-anything-apache', local_dir='model')"    # 4.9 GB

MODEL_PATH=/work/mapanything/model venv/bin/python /work/reconstruct/reconstruct_server.py
```

Use the `-apache` model only: the plain `facebook/map-anything` is
CC BY-NC 4.0. `PORT` defaults to 8095, not 8090, where the robot's own
`services/mcp` listens.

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
`tests/test_reconstruct_photos.py`), `photogrammetry.py` computes: COLMAP camera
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
docker run -d --name reconstruct --network host \
  --device=/dev/kfd --device=/dev/dri/renderD128 \
  -v /path/to/work:/work \
  -e MODEL_PATH=/work/mapanything/model <your-rocm-or-cuda-image> \
  /work/mapanything/venv/bin/python /work/reconstruct/reconstruct_server.py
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

## Known limitations

- PyTorch has no memory-saving attention kernel on this GPU, so memory grows
  with the square of the number of images: 56 images in one call asked for
  170 GB. That is why the tool takes at most 8.
- The model needs images from different places. When the camera only turns
  on the spot, depth is a guess: in a kitchen scan of that kind the
  distances were about 18 % off before every photo was scaled by hand, and
  the model gave nearly every pixel its lowest confidence.
- The result is a rough point cloud, not a mesh. For one object use the
  photo set tools.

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

2026-12-20, with photos from the robot's camera, on the workstation above:

- `reconstruct_3d` over HTTP: 2 images 13 s (265186 points), 8 images 41 s
  (1142343 points). 1 and 9 images are refused, a wrong token gets 401.
- `create_photo_set` answers; `photogrammetry.py` and pycolmap import in the
  MapAnything venv.

Earlier, with the same HTTP code but another model behind `reconstruct_3d`:
lockout after 10 bad tokens, 429 above 20 calls per minute, and the round
trip through `tailscale serve` with a trusted certificate.

## Not yet done

- A whole photo set job (COLMAP to GLB) inside the MapAnything venv.
- One MCP client driving this server and the robot's together in a session.
