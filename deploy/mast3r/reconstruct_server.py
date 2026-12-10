"""Tiny MASt3R reconstruction server.

POST /reconstruct with {"images": [base64 jpeg, base64 jpeg, ...]} (2-4 images,
taken from slightly different angles) runs MASt3R and returns a summary plus
a saved .ply point cloud. Bearer-token auth, local network only by design
(see check_listen in the picrawler mcp service for the same TLS-or-loopback
rule; this demo intentionally skips that and should stay off the open LAN).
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
from PIL import Image

from mast3r.model import AsymmetricMASt3R
from dust3r.inference import inference
from dust3r.utils.image import load_images

CKPT = "/work/mast3r/checkpoints/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth"
OUTPUT_DIR = "/work/scans"
TOKEN_FILE = "/work/reconstruct_token.txt"
MAX_BODY = 16 * 1024 * 1024    # a few JPEGs at robot-camera resolution
CONF_PERCENTILE = 50            # keep the upper half of points by confidence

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


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        print("reconstruct:", fmt % args)

    def _send_json(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/reconstruct":
            self._send_json(404, {"error": "not found"})
            return
        auth = self.headers.get("Authorization", "")
        if auth != "Bearer " + TOKEN:
            self._send_json(401, {"error": "unauthorized"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_BODY:
            self._send_json(413, {"error": "bad or too large body"})
            return
        try:
            body = json.loads(self.rfile.read(length))
            images_b64 = body.get("images")
            if not isinstance(images_b64, list) or not 2 <= len(images_b64) <= 4:
                self._send_json(400, {"error": "need 2 to 4 base64 images"})
                return
            image_bytes = [base64.b64decode(s) for s in images_b64]
        except Exception as e:
            self._send_json(400, {"error": "bad request: %s" % e})
            return
        try:
            result = reconstruct(image_bytes)
            self._send_json(200, result)
        except Exception:
            traceback.print_exc()
            self._send_json(500, {"error": "reconstruction failed"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8090"))
    server = http.server.ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print("reconstruct: listening on :%d" % port)
    server.serve_forever()
