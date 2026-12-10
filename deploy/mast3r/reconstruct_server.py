"""MASt3R reconstruction as its own MCP server (JSON-RPC 2.0 over HTTP).

POST /mcp, one message, JSON reply - like picrawler's own services/mcp, but
standalone (this runs on a GPU workstation, not the robot, and does not
import anything from that repo). One tool: reconstruct_3d, taking 2 to 4
base64 JPEGs from slightly different angles and returning a point count,
extent and the saved .ply file name as a text result.

Meant to be called directly by an MCP client that also talks to the
robot's own MCP server (services/mcp in the picrawler repo) and does the
orchestration itself: capture_frame there, turn there, capture_frame
again, reconstruct_3d here. This server does not know about the robot at
all, deliberately - the two are independent MCP servers, not one calling
the other.

Bearer-token auth, local network only by design (see check_listen in the
picrawler mcp service for the same TLS-or-loopback rule; this demo
intentionally skips that and should stay off the open LAN).
"""
import base64
import http.server
import json
import os
import secrets
import sys
import time
import traceback

sys.path.insert(0, '/work/mast3r')
sys.path.insert(0, '/work/mast3r/dust3r')
sys.path.insert(0, '/work/mast3r/dust3r/croco')

import numpy as np
import torch

from mast3r.model import AsymmetricMASt3R
from dust3r.inference import inference
from dust3r.utils.image import load_images

CKPT = "/work/mast3r/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
OUTPUT_DIR = "/work/scans"
TOKEN_FILE = "/work/reconstruct_token.txt"
MAX_BODY = 16 * 1024 * 1024    # a few JPEGs at robot-camera resolution
CONF_PERCENTILE = 50            # keep the upper half of points by confidence
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26")
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL_ERROR = -32700, -32600, -32601, -32602, -32603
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
    with open(TOKEN_FILE, "w") as f:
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


class McpHandler:
    """Answers one JSON-RPC message; mirrors picrawler's services/mcp/protocol.py
    structure but has exactly one tool and no scopes/auth split by client."""

    def handle(self, message):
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
                                                  "version": "0.1"},
                                   "instructions": "One tool, reconstruct_3d: 2 to 4 images of the same scene in, "
                                                   "a point cloud summary out. Slow; needs a real GPU."})
        if method == "ping":
            return result(msg_id, {})
        if method == "tools/list":
            return result(msg_id, {"tools": [TOOL]})
        if method == "tools/call":
            return self.call(msg_id, params)
        return error(msg_id, METHOD_NOT_FOUND, "method not found: %s" % method[:64])

    def call(self, msg_id, params):
        name, args = params.get("name"), params.get("arguments") or {}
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
        print("reconstruct:", fmt % args)

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.send_response(405)
        self.send_header("Allow", "POST")
        self.end_headers()

    def do_POST(self):
        if self.path != "/mcp":
            self._send_json(404, {"error": "not found"})
            return
        auth = self.headers.get("Authorization", "")
        if auth != "Bearer " + TOKEN:
            self.send_response(401)
            self.send_header("WWW-Authenticate", 'Bearer realm="mast3r-reconstruct"')
            self.end_headers()
            return
        if self.headers.get("Content-Type") != "application/json":
            self._send_json(415, {"error": "expected application/json"})
            return
        length = int(self.headers.get("Content-Length", "0"))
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
        reply = self.mcp.handle(message)
        if reply is None:
            self.send_response(202)
            self.end_headers()
            return
        self._send_json(200, reply)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8095"))
    server = http.server.ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print("reconstruct: MCP server listening on :%d/mcp" % port)
    server.serve_forever()
