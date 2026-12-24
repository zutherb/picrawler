"""The pose the body ended in, kept over a restart.

Servos do not report their position, and opening them writes one to each.
Written with the pose the crawler really sits in, the legs stay still. There
are two mirrored sitting poses, depending on the leg pair that stepped last
(Picrawler.stand_position), so the last one is kept in a small file.
"""
import json
import math
import os

SERVOS = 12


def load(path):
    """(servo angles, stand_position), or None without a usable file."""
    if not path:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        angles, stand = [float(a) for a in data["angles"]], data["stand_position"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if len(angles) != SERVOS or stand not in (0, 1) or not all(math.isfinite(a) and abs(a) <= 90 for a in angles):
        return None
    return angles, int(stand)


def save(path, angles, stand_position, require_mount=None):
    """Keep the pose; False if that did not work (the next start then uses the default)."""
    if not path or (require_mount and not os.path.ismount(require_mount)):
        return False
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path + ".new", "w", encoding="utf-8") as f:
            json.dump({"angles": [round(a, 3) for a in angles], "stand_position": stand_position}, f)
        os.replace(path + ".new", path)
    except OSError as e:
        print("body: pose not saved: %s" % e, flush=True)
        return False
    return True
