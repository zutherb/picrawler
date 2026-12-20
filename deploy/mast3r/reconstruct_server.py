"""MASt3R reconstruction as its own MCP server (JSON-RPC 2.0 over HTTP).

POST /mcp, one message, JSON reply - like picrawler's own services/mcp, but
standalone (this runs on a GPU workstation, not the robot, and does not
import anything from that repo). reconstruct_3d takes 2 to 4 base64 JPEGs
from slightly different angles and returns a point count, extent and the
saved .ply file name as a text result.

For a clean model of one object there are three more tools around COLMAP
(photo_sets.py, photogrammetry.py): create_photo_set, reconstruct_photos and
reconstruction_status. Dozens of photos do not fit into a tool call, so they
come in as PUT /upload/<set>/<name>, and the results are GET
/files/<set>/<name>; the random set id in the address is the credential.

Meant to be called directly by an MCP client that also talks to the
robot's own MCP server (services/mcp in the picrawler repo) and does the
orchestration itself: capture_frame there, turn there, capture_frame
again, reconstruct_3d here. This server does not know about the robot at
all, deliberately - the two are independent MCP servers, not one calling
the other.

Auth/hardening ported inline from services/mcp/app.py and
services/web/auth.py (copied, not imported - this file stays standalone):
constant-time bearer-token check, an Origin check against DNS rebinding,
a Lockout after repeated bad tokens from one address, and a per-address
call-rate limit. Local network (or Tailscale, see deploy/mast3r/README.md)
only by design regardless - this hardening narrows the blast radius of a
stray exposure, it is not a substitute for keeping it off the open LAN.
"""
import base64
import hmac
import http.server
import json
import os
import re
import secrets
import shutil
import sys
import time
import traceback

sys.path.insert(0, '/work/mast3r')
sys.path.insert(0, '/work/mast3r/dust3r')
sys.path.insert(0, '/work/mast3r/dust3r/croco')

import numpy as np
import torch

from photo_sets import MAX_PHOTO_BYTES, TOOL_NAMES, TOOLS, PhotoSets, PhotoTools, Refused

from mast3r.model import AsymmetricMASt3R
from dust3r.inference import inference
from dust3r.utils.image import load_images

CKPT = "/work/mast3r/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
OUTPUT_DIR = "/work/scans"
PHOTO_DIR = os.environ.get("PHOTO_DIR", "/work/photo_sets")
PUBLIC_URL = os.environ.get("PUBLIC_URL", "").rstrip("/")    # for links; empty: taken from the request
TOKEN_FILE = "/work/reconstruct_token.txt"
MAX_BODY = 16 * 1024 * 1024    # a few JPEGs at robot-camera resolution
CONF_PERCENTILE = 50            # keep the upper half of points by confidence
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603
# Allowed Origin headers for a browser-style caller; an MCP client sends
# none at all, which is also accepted (see Handler.do_POST) - only a
# non-empty, not-listed Origin is refused.
ALLOWED_ORIGINS = frozenset(o for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o)
FAIL_LIMIT, FAIL_WINDOW_S, LOCKOUT_S = 10, 60.0, 300.0   # same defaults as services/mcp/app.py
CALLS_PER_MINUTE = int(os.environ.get("CALLS_PER_MINUTE", "20"))
TOOL = {
    "name": "reconstruct_3d",
    "description": "Dense 3D point-cloud reconstruction from 2 to 4 JPEG images taken from "
                   "slightly different angles of the same scene. Slow (seconds, not millis); "
                   "needs a real GPU, runs on this workstation. Returns a point count, the "
                   "scene extent in metres and the saved .ply file name.",
    "inputSchema": {"type": "object", "additionalProperties": False,
                    "properties": {"images": {"type": "array", "minItems": 2, "maxItems": 4,
                                              "items": {"type": "string"},
                                              "description": "Base64-encoded JPEG bytes, 2 to 4 images."}},
                    "required": ["images"]},
    "annotations": {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False},
}

os.makedirs(OUTPUT_DIR, exist_ok=True)

if os.path.exists(TOKEN_FILE):
    with open(TOKEN_FILE) as f:
        TOKEN = f.read().strip()
else:
    TOKEN = secrets.token_hex(24)
    # owner-only: the token is the server's only credential
    with os.fdopen(os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
        f.write(TOKEN)
print("reconstruct: bearer token at", TOKEN_FILE)

print("reconstruct: loading MASt3R...")
_t0 = time.time()
MODEL = AsymmetricMASt3R.from_pretrained(CKPT).to("cuda")
MODEL.eval()
print("reconstruct: model ready in %.1fs" % (time.time() - _t0))


def write_ply(path, pts, colors):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\n" % len(pts))
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(pts, colors):
            f.write("%f %f %f %d %d %d\n" % (p[0], p[1], p[2], c[0], c[1], c[2]))


def reconstruct(image_bytes_list):
    """Run MASt3R over the given JPEG bytes; returns a result dict."""
    tmp_paths = []
    try:
        for i, data in enumerate(image_bytes_list):
            p = "/tmp/reconstruct_in_%d_%d.jpg" % (os.getpid(), i)
            with open(p, "wb") as f:
                f.write(data)
            tmp_paths.append(p)
        images = load_images(tmp_paths, size=512, verbose=False)
        n = len(images)
        pairs = [(images[i], images[j]) for i in range(n) for j in range(n) if i != j]
        t0 = time.time()
        with torch.no_grad():
            output = inference(pairs, MODEL, "cuda", batch_size=1, verbose=False)
        ms = int((time.time() - t0) * 1000)

        # One point set per ordered pair (first image of each pair); simple
        # concatenation, not a bundle-adjusted merge, so overlapping pairs add
        # redundant but reasonably-aligned points. Good enough for a one-shot
        # demo scan, not for building a clean single mesh.
        all_pts, all_colors = [], []
        for p1_idx, (img1, _) in enumerate(pairs):
            pts = output["pred1"]["pts3d"][p1_idx].cpu().numpy().reshape(-1, 3)
            conf = output["pred1"]["conf"][p1_idx].cpu().numpy().reshape(-1)
            img = img1["img"][0].permute(1, 2, 0).cpu().numpy()
            img = ((img - img.min()) / max(1e-6, img.max() - img.min()) * 255).astype(np.uint8)
            colors = img.reshape(-1, 3)
            mask = conf > np.percentile(conf, CONF_PERCENTILE)
            all_pts.append(pts[mask])
            all_colors.append(colors[mask])
        pts = np.concatenate(all_pts, axis=0) if all_pts else np.zeros((0, 3))
        colors = np.concatenate(all_colors, axis=0) if all_colors else np.zeros((0, 3), dtype=np.uint8)

        stamp = time.strftime("%Y%m%d-%H%M%S")
        fname = "scan_%s.ply" % stamp
        write_ply(os.path.join(OUTPUT_DIR, fname), pts, colors)

        extent = (pts.max(axis=0) - pts.min(axis=0)).tolist() if len(pts) else [0, 0, 0]
        return {"ok": True, "points": int(len(pts)), "images_used": n, "inference_ms": ms,
                "extent_m": [round(float(v), 2) for v in extent], "file": fname}
    finally:
        for p in tmp_paths:
            try:
                os.remove(p)
            except OSError:
                pass


def error(msg_id, code, message):
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def result(msg_id, value):
    return {"jsonrpc": "2.0", "id": msg_id, "result": value}


def tool_result(msg_id, text, is_error=False):
    return result(msg_id, {"content": [{"type": "text", "text": text}], "isError": is_error})


class Lockout:
    """Locks an address out for lockout_s after `limit` failures within
    window_s. Ported from services/mcp/app.py (same defaults)."""

    def __init__(self, limit=FAIL_LIMIT, window_s=FAIL_WINDOW_S, lockout_s=LOCKOUT_S, clock=time.monotonic):
        self.limit, self.window_s, self.lockout_s = limit, window_s, lockout_s
        self._clock = clock
        self._failures = {}               # address -> [mono times]
        self._locked = {}                 # address -> mono time the lockout ends

    def locked(self, key):
        until = self._locked.get(key)
        if until is None:
            return False
        if self._clock() >= until:
            del self._locked[key]
            return False
        return True

    def fail(self, key):
        now = self._clock()
        hits = [t for t in self._failures.get(key, []) if now - t < self.window_s] + [now]
        self._failures[key] = hits
        if len(hits) >= self.limit:
            self._locked[key] = now + self.lockout_s
            self._failures.pop(key, None)
            return True
        return False

    def clear(self, key):
        self._failures.pop(key, None)


class RateLimiter:
    """At most `limit` attempts per `window_s` per key (e.g. client
    address). Ported from services/web/auth.py."""

    def __init__(self, limit=5, window_s=60.0, clock=time.monotonic):
        self.limit = limit
        self.window_s = window_s
        self._clock = clock
        self._hits = {}

    def allow(self, key):
        now = self._clock()
        hits = [t for t in self._hits.get(key, []) if now - t < self.window_s]
        if len(hits) >= self.limit:
            self._hits[key] = hits
            return False
        hits.append(now)
        self._hits[key] = hits
        return True


LOCKOUT = Lockout()
CALLS = RateLimiter(limit=CALLS_PER_MINUTE, window_s=60.0)
SETS = PhotoSets(PHOTO_DIR)
PHOTO_TOOLS = PhotoTools(SETS)


def token_ok(auth_header):
    """Constant-time bearer-token check (hmac.compare_digest), not `!=`."""
    if not isinstance(auth_header, str):
        return False
    expected = "Bearer " + TOKEN
    return hmac.compare_digest(auth_header.encode("utf-8", "replace"), expected.encode("utf-8"))


class McpHandler:
    """Answers one JSON-RPC message; mirrors picrawler's services/mcp/protocol.py
    structure but has no scopes/auth split by client."""

    def handle(self, message, base_url=""):
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return error(None, INVALID_REQUEST, "expected a single JSON-RPC 2.0 message")
        method, msg_id = message.get("method"), message.get("id")
        if not isinstance(method, str) or "id" not in message:
            return None               # a response to us, or a notification: ignore
        if isinstance(msg_id, bool) or not isinstance(msg_id, (str, int)):
            return error(None, INVALID_REQUEST, "id must be a string or an integer")
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return error(msg_id, INVALID_PARAMS, "params must be an object")
        if method == "initialize":
            requested = params.get("protocolVersion")
            version = requested if requested in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
            return result(msg_id, {"protocolVersion": version, "capabilities": {"tools": {"listChanged": False}},
                                   "serverInfo": {"name": "mast3r-reconstruct", "title": "MASt3R reconstruction",
                                                  "version": "0.2"},
                                   "instructions": "reconstruct_3d (MASt3R): 2 to 4 images of a scene in, a rough "
                                                   "point cloud out. For a clean closed model of one object from "
                                                   "dozens of photos: create_photo_set, upload with curl, "
                                                   "reconstruct_photos (COLMAP), reconstruction_status."})
        if method == "ping":
            return result(msg_id, {})
        if method == "tools/list":
            return result(msg_id, {"tools": [TOOL] + TOOLS})
        if method == "tools/call":
            return self.call(msg_id, params, base_url)
        return error(msg_id, METHOD_NOT_FOUND, "method not found: %s" % method[:64])

    def call(self, msg_id, params, base_url):
        name, args = params.get("name"), params.get("arguments") or {}
        if isinstance(name, str) and name in TOOL_NAMES:
            return tool_result(msg_id, *PHOTO_TOOLS.call(name, args, base_url))
        if name != TOOL["name"]:
            return error(msg_id, INVALID_PARAMS, "unknown tool")
        images_b64 = args.get("images") if isinstance(args, dict) else None
        if not isinstance(images_b64, list) or not 2 <= len(images_b64) <= 4:
            return tool_result(msg_id, "Invalid arguments: need 2 to 4 base64 images.", True)
        try:
            image_bytes = [base64.b64decode(s) for s in images_b64]
        except Exception as e:
            return tool_result(msg_id, "Invalid arguments: bad base64 (%s)." % e, True)
        try:
            out = reconstruct(image_bytes)
        except Exception:
            traceback.print_exc()
            return tool_result(msg_id, "Internal error during reconstruction.", True)
        x, y, z = out["extent_m"]
        text = ("3D reconstruction done: %d points from %d images, extent about %.1f x %.1f x %.1f m, "
                "saved as %s (%d ms)." % (out["points"], out["images_used"], x, y, z, out["file"],
                                          out["inference_ms"]))
        return tool_result(msg_id, text, False)


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    mcp = McpHandler()

    def log_message(self, fmt, *args):
        # a set id is a credential: keep only its beginning in the log
        print("reconstruct:", re.sub(r"([0-9a-f]{8})[0-9a-f]{24}", r"\1...", fmt % args), flush=True)

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _empty(self, status, headers=None):
        # Every bodyless response needs an explicit Content-Length: 0 under
        # HTTP/1.1 keep-alive (protocol_version above) - without it the
        # client cannot tell the (empty) body ended and hangs waiting for
        # more data until its own timeout. Hit this for real with curl
        # against the 401/403/429 paths before this helper existed.
        self.send_response(status)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _base_url(self):
        """How the caller reached us, for links in tool results."""
        if PUBLIC_URL:
            return PUBLIC_URL
        host = self.headers.get("X-Forwarded-Host") or self.headers.get("Host") or ""
        if not re.fullmatch(r"[A-Za-z0-9.-]+(:[0-9]+)?", host):
            host = "127.0.0.1"
        return "%s://%s" % ("https" if self.headers.get("X-Forwarded-Proto") == "https" else "http", host)

    def _foreign_origin(self):
        origin = self.headers.get("Origin")
        return bool(origin and ALLOWED_ORIGINS and origin not in ALLOWED_ORIGINS)

    def do_GET(self):
        match = re.fullmatch(r"/files/([0-9a-f]{32})/([a-z.]+)", self.path)
        if not match:
            self._empty(405, {"Allow": "POST"})
            return
        try:
            path, kind = SETS.result(*match.groups())
        except Refused as e:
            self._send_json(404, {"error": str(e)})
            return
        with open(path, "rb") as f:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(os.fstat(f.fileno()).st_size))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")       # the address is the key
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                                                        "style-src 'unsafe-inline'; img-src 'self'")
            self.end_headers()
            shutil.copyfileobj(f, self.wfile)

    def do_PUT(self):
        # a refused upload leaves its body unread, so the connection cannot be reused
        self.close_connection = True
        match = re.fullmatch(r"/upload/([0-9a-f]{32})/([^/?#]+)", self.path)
        if not match or self._foreign_origin():
            self._send_json(404 if not match else 403, {"error": "not found" if not match else "origin"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        self.connection.settimeout(60)
        try:
            count = SETS.add(*match.groups(), length, self.rfile.read)
        except Refused as e:
            self._send_json(413 if length > MAX_PHOTO_BYTES else 400, {"error": str(e)})
            return
        except TimeoutError:
            return
        self._send_json(201, {"photos": count})

    def do_POST(self):
        if self.path != "/mcp":
            self._send_json(404, {"error": "not found"})
            return
        address = self.client_address[0] if self.client_address else "?"
        # DNS-rebinding guard, same idea as services/mcp/app.py: a browser
        # page sends an Origin header, an MCP client does not send one at
        # all - only a non-empty, not-allowed Origin is refused.
        origin = self.headers.get("Origin")
        if origin and ALLOWED_ORIGINS and origin not in ALLOWED_ORIGINS:
            self._empty(403)
            return
        if LOCKOUT.locked(address):
            self._empty(429, {"Retry-After": "300"})
            return
        if not token_ok(self.headers.get("Authorization", "")):
            LOCKOUT.fail(address)
            self._empty(401, {"WWW-Authenticate": 'Bearer realm="mast3r-reconstruct"'})
            return
        LOCKOUT.clear(address)
        # "application/json; charset=utf-8" is fine too
        if self.headers.get("Content-Type", "").split(";")[0].strip().lower() != "application/json":
            self._send_json(415, {"error": "expected application/json"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY:
            self._send_json(413, {"error": "bad or too large body"})
            return
        try:
            message = json.loads(self.rfile.read(length))
        except (UnicodeDecodeError, ValueError):
            self._send_json(400, error(None, PARSE_ERROR, "invalid JSON"))
            return
        if isinstance(message, list):
            self._send_json(400, error(None, -32600, "batches are not supported"))
            return
        if not CALLS.allow(address):
            self._empty(429, {"Retry-After": "10"})
            return
        reply = self.mcp.handle(message, self._base_url())
        if reply is None:
            self._empty(202)
            return
        self._send_json(200, reply)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8095"))
    # Loopback only by default - deliberately not reachable from the
    # container's bridge network at all; run the container with
    # --network host (see deploy/mast3r/README.md) so this loopback is
    # the HOST's loopback, which tailscale serve (running on the host)
    # can then reach. Override with HOST=0.0.0.0 only if you have your
    # own reason to accept connections from the bridge network too.
    host = os.environ.get("HOST", "127.0.0.1")
    server = http.server.ThreadingHTTPServer((host, port), Handler)
    print("reconstruct: MCP server listening on %s:%d/mcp" % (host, port))
    server.serve_forever()
