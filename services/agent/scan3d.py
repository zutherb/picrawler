"""3D scan tool: two camera frames from slightly different angles, sent to a
MASt3R reconstruction server in the LAN (a GPU workstation, not the Pi), for
a dense point cloud. Unlike sensor/vision/depth (a coarse 8x8 obstacle grid,
real time, on-Pi, used for navigation), this is an on-demand, offloaded,
much more detailed one-shot scan - complementary, not a replacement.

Network and GPU heavy; call sparingly (one scan takes seconds, not millis).
"""
import base64
import json
import time
import urllib.error
import urllib.request

SNAPSHOT_TIMEOUT_S = 3.0
RECONSTRUCT_TIMEOUT_S = 60.0
TURN_STEPS = 1


def read_token(cfg):
    path = cfg.get("token_file")
    if not path:
        return cfg.get("token")
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def fetch_snapshot(url, timeout=SNAPSHOT_TIMEOUT_S):
    """Latest JPEG from the vision service's local snapshot endpoint, or None."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read()
    except (urllib.error.URLError, OSError):
        return None


def send_reconstruct(url, token, images, timeout=RECONSTRUCT_TIMEOUT_S):
    """(result dict, None) on success, (None, error text) on failure.

    images: list of JPEG bytes (2 to 4). result keys: points, images_used,
    inference_ms, extent_m ([x, y, z] in metres), file (saved .ply name).
    """
    body = json.dumps({"images": [base64.b64encode(b).decode("ascii") for b in images]}).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")), None
    except urllib.error.HTTPError as e:
        return None, "HTTP %d" % e.code
    except (urllib.error.URLError, OSError, ValueError) as e:
        return None, str(e)


class Scan3D:
    """Bound to a World and the reconstruction server's config; makes the
    `scan3d` tool. snapshot_url defaults to the vision service's own local
    endpoint (same Pi, no auth: see services/vision/stream.py)."""

    def __init__(self, world, reconstruct_url, token=None, snapshot_url="http://127.0.0.1:8081/snapshot.jpg",
                 speed=60, fetch_snapshot=fetch_snapshot, send_reconstruct=send_reconstruct):
        self.world = world
        self.reconstruct_url = reconstruct_url
        self.token = token
        self.snapshot_url = snapshot_url
        self.speed = speed
        self._fetch_snapshot = fetch_snapshot
        self._send_reconstruct = send_reconstruct

    def run(self):
        """Take two camera frames (turning a little in between) and send them
        to the 3D reconstruction service; a dense point-cloud scan of what is
        ahead, saved on that service. Slow (several seconds); do not repeat
        quickly.
        """
        if not self.reconstruct_url:
            return "3D scan is not configured."
        first = self._fetch_snapshot(self.snapshot_url)
        if first is None:
            return "Failed: no camera frame available."
        outcome, detail = self.world.act("turn right", TURN_STEPS, self.speed)
        if outcome != "done":
            return "Failed: could not turn for the second angle (%s)." % (detail or outcome)
        second = self._fetch_snapshot(self.snapshot_url)
        if second is None:
            return "Failed: no camera frame for the second angle."
        t0 = time.monotonic()
        result, error = self._send_reconstruct(self.reconstruct_url, self.token, [first, second])
        if error:
            return "Failed: 3D reconstruction service unreachable (%s)." % error
        if not result.get("ok"):
            return "Failed: 3D reconstruction service reported an error."
        took = time.monotonic() - t0
        x, y, z = result.get("extent_m", [0, 0, 0])
        return ("3D scan done: %d points, extent about %.1f x %.1f x %.1f m, saved as %s (%.0fs)."
                % (result.get("points", 0), x, y, z, result.get("file", "?"), took))
