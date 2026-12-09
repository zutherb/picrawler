"""Relative depth from a monocular network -> centimetres -> a ToF-like grid.

MiDaS predicts *relative inverse depth*: right up to an unknown scale and
offset (1/z = a * pred + b). The floor fixes both: for floor pixels the
camera geometry (services/vision/geometry.py) knows the true depth, so a
least-squares fit over them gives a and b, and with them every pixel's
depth in cm. Pure numpy, no camera, no model: testable anywhere.

grid() then reduces the depth map to rows x cols cells like a VL53L5CX
(8 x 8): per cell a low percentile of the forward distance, and whether
something stands there that is closer than the floor would be.
"""
import math

import numpy as np


def camera_rays(geometry):
    """Per pixel: (y_norm, depth of the floor along the optical axis or nan above the horizon)."""
    h, w = geometry.height, geometry.width
    v = (np.arange(h) + 0.5)[:, None] * np.ones((1, w))
    y = (v - geometry.cy) / geometry.fy
    down = y * math.cos(geometry.tilt) + math.sin(geometry.tilt)
    with np.errstate(divide="ignore", invalid="ignore"):
        floor_z = np.where(down > 1e-6, geometry.height_cm / down, np.nan)
    return y, floor_z


def fit_scale(pred, floor_z, mask, max_cm=150.0, min_points=50):
    """(a, b, rms_rel) with 1/z ~ a * pred + b over floor pixels (mask), or None.

    rms_rel: relative depth error of the fit on those pixels, the first
    sign of whether the network's floor is any good.
    """
    sel = mask & np.isfinite(floor_z) & (floor_z <= max_cm)
    if int(sel.sum()) < min_points:
        return None
    p = pred[sel].astype(np.float64)
    inv = 1.0 / floor_z[sel]
    A = np.stack([p, np.ones_like(p)], axis=1)
    (a, b), *_ = np.linalg.lstsq(A, inv, rcond=None)
    fitted = a * p + b
    if a <= 0 or np.any(fitted <= 0):
        return None
    rel = (1.0 / fitted - floor_z[sel]) / floor_z[sel]
    return float(a), float(b), float(np.sqrt(np.mean(rel ** 2)))


def metric_depth(pred, a, b):
    """Depth along the optical axis in cm (nan where the fit says 'beyond infinity')."""
    inv = a * pred.astype(np.float64) + b
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(inv > 1e-6, 1.0 / inv, np.nan)


def forward_cm(z, y, geometry):
    """Horizontal distance ahead of the camera for depth z along each pixel's ray."""
    return z * (math.cos(geometry.tilt) - y * math.sin(geometry.tilt))


def grid(ahead, floor_ahead, rows=8, cols=8, percentile=10, obstacle_ratio=0.85, max_cm=400.0):
    """[[{"cm", "obstacle"}]]: low percentile of the forward distance per cell; obstacle when
    clearly closer than the floor would be there (or anything finite above the horizon)."""
    h, w = ahead.shape
    out = []
    for r in range(rows):
        row = []
        for c in range(cols):
            cell = ahead[r * h // rows:(r + 1) * h // rows, c * w // cols:(c + 1) * w // cols]
            floor = floor_ahead[r * h // rows:(r + 1) * h // rows, c * w // cols:(c + 1) * w // cols]
            ok = np.isfinite(cell) & (cell > 0) & (cell <= max_cm)
            if not ok.any():
                row.append({"cm": None, "obstacle": False})
                continue
            cm = float(np.percentile(cell[ok], percentile))
            expected = float(np.nanmedian(floor)) if np.isfinite(floor).any() else math.inf
            row.append({"cm": round(cm, 1), "obstacle": bool(cm < obstacle_ratio * expected)})
        out.append(row)
    return out
