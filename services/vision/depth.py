"""Depth from the camera image: a stand-in for a ToF sensor (VL53L5CX).

A monocular network (MiDaS v2.1 small, int8, compiled for the Edge TPU, see
spikes/depth) predicts *relative inverse depth*: right up to an unknown
scale and offset (1/z = a * pred + b). The floor fixes both: for floor
pixels (floor.floor_mask) the camera geometry knows the true depth, so a
least-squares fit over them gives a and b, and with them every pixel's
depth in cm. When no floor is visible (a wall right ahead) the last fit is
kept for hold_s.

The depth map is then reduced to rows x cols cells like a VL53L5CX: per
cell a low percentile of the forward distance, the height of that point
above the floor, and whether something stands there that is clearly closer
than the floor would be. `columns` gives per image column the nearest
obstacle low enough to block the crawler (height <= clearance_cm), with
its bearing: what the mapper draws into the map.

The math is pure numpy (testable anywhere); the model runs on the Edge TPU
only, like the detector (no silent CPU fallback).
"""
import math
import random
import time

import numpy as np

from . import floor
from .inference import DetectorUnavailable, _make_interpreter

TOPIC = "sensor/vision/depth"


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


def height_cm(z, y, geometry):
    """Height above the floor of the point at depth z along each pixel's ray."""
    return geometry.height_cm - z * (y * math.cos(geometry.tilt) + math.sin(geometry.tilt))


def grid(ahead, floor_ahead, rows=8, cols=8, percentile=10, obstacle_ratio=0.85, max_cm=400.0, height=None,
         min_share=0.2):
    """[[{"cm", "obstacle"(, "height_cm")}]] like a ToF sensor's zones.

    Pixel by pixel, something stands there when it is clearly closer than the
    floor would be on that ray (or anything finite above the horizon). A cell
    is an obstacle when at least min_share of its pixels are; its cm is then a
    low percentile over those pixels, otherwise over all of them. Comparing per
    pixel matters near the horizon, where the floor distance changes a lot
    within one cell. With `height` (per pixel, cm) each cell also gets the
    height of its nearest points."""
    h, w = ahead.shape
    with np.errstate(invalid="ignore"):
        standing = ~np.isfinite(floor_ahead) | (ahead < obstacle_ratio * floor_ahead)
    out = []
    for r in range(rows):
        row = []
        rs = slice(r * h // rows, (r + 1) * h // rows)
        for c in range(cols):
            cs = slice(c * w // cols, (c + 1) * w // cols)
            cell = ahead[rs, cs]
            ok = np.isfinite(cell) & (cell > 0) & (cell <= max_cm)
            if not ok.any():
                row.append({"cm": None, "obstacle": False} if height is None
                           else {"cm": None, "obstacle": False, "height_cm": None})
                continue
            hit = ok & standing[rs, cs]
            obstacle = int(hit.sum()) >= max(1, min_share * int(ok.sum()))
            use = hit if obstacle else ok
            cm = float(np.percentile(cell[use], percentile))
            entry = {"cm": round(cm, 1), "obstacle": bool(obstacle)}
            if height is not None:
                hc = height[rs, cs][use & (cell <= cm)]
                entry["height_cm"] = round(float(np.median(hc)), 1) if hc.size else None
            row.append(entry)
        out.append(row)
    return out


def columns(cells, geometry, clearance_cm=25.0):
    """Per grid column: bearing of its centre and the nearest obstacle cell no higher than
    clearance_cm (cm, or None when the column shows nothing in the crawler's way)."""
    cols = len(cells[0]) if cells else 0
    out = []
    for c in range(cols):
        u = (c + 0.5) * geometry.width / cols
        near = [row[c]["cm"] for row in cells
                if row[c]["obstacle"] and row[c]["cm"] is not None
                and (row[c].get("height_cm") is None or row[c]["height_cm"] <= clearance_cm)]
        out.append({"bearing_deg": round(geometry.bearing(u), 1), "cm": min(near) if near else None})
    return out


def resample(rgb, size):
    """Nearest-neighbour resize to size x size (the lores frame is already small)."""
    h, w = rgb.shape[:2]
    rows = ((np.arange(size) + 0.5) * h / size).astype(int)
    cols = ((np.arange(size) + 0.5) * w / size).astype(int)
    return rgb[rows][:, cols]


class TpuDepth:
    """MiDaS on the Edge TPU: predict(rgb at input size) -> (relative inverse depth, ms)."""

    def __init__(self, model_path, bgr=True):
        self.interpreter, self.backend = _make_interpreter(model_path)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        self.size = int(self.input["shape"][1])
        self.bgr = bgr                    # NXP's MiDaS was trained on BGR (OpenCV) frames
        self.tpu = True

    def predict(self, rgb):
        started = time.perf_counter()
        x = (rgb[..., ::-1] if self.bgr else rgb).astype(np.float32) / 255.0
        dtype = self.input["dtype"]
        if dtype in (np.int8, np.uint8):
            scale, zero = self.input["quantization"]
            x = np.clip(np.round(x / scale + zero), np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)
        self.interpreter.set_tensor(self.input["index"], x[None])
        self.interpreter.invoke()
        out = self.interpreter.get_tensor(self.output["index"])
        if self.output["dtype"] in (np.int8, np.uint8):
            scale, zero = self.output["quantization"]
            out = (out.astype(np.float32) - zero) * scale
        return out.reshape(self.size, self.size), (time.perf_counter() - started) * 1000


class DepthEstimator:
    """estimate(rgb, geometry_factory, now) -> payload for sensor/vision/depth."""

    def __init__(self, model, rows=8, cols=8, max_cm=150.0, clearance_cm=25.0, hold_s=2.0, max_fit_rms=0.3):
        self.model = model
        self.rows, self.cols = rows, cols
        self.max_cm = max_cm
        self.clearance_cm = clearance_cm
        self.hold_s = hold_s
        self.max_fit_rms = max_fit_rms
        self.backend = getattr(model, "backend", "?")
        self.tpu = getattr(model, "tpu", False)
        self._fit = None                  # (a, b, rms, t)
        self._rays = None                 # (geometry key, y, floor_z, floor_ahead)

    def _rays_for(self, geometry):
        key = (geometry.width, geometry.height, geometry.fx, geometry.fy, geometry.tilt, geometry.height_cm)
        if self._rays is None or self._rays[0] != key:
            y, floor_z = camera_rays(geometry)
            self._rays = (key, y, floor_z, forward_cm(floor_z, y, geometry))
        return self._rays[1:]

    def estimate(self, rgb, geometry_for, now):
        """rgb: lores frame (any size); geometry_for(w, h): CameraGeometry for that size."""
        frame = resample(rgb, self.model.size)
        geometry = geometry_for(self.model.size, self.model.size)
        pred, ms = self.model.predict(frame)
        y, floor_z, floor_ahead = self._rays_for(geometry)
        fit = fit_scale(pred, floor_z, floor.floor_mask(frame), max_cm=self.max_cm)
        if fit is not None and fit[2] <= self.max_fit_rms:
            self._fit = fit + (now,)
        payload = {"frame_ts": time.time(), "rows": self.rows, "cols": self.cols, "max_cm": self.max_cm,
                   "ms": round(ms, 1)}
        if self._fit is None or now - self._fit[3] > self.hold_s:
            empty = [[None] * self.cols for _ in range(self.rows)]
            return dict(payload, status="no_floor", cm=empty, obstacle=[[False] * self.cols for _ in empty],
                        columns=[{"bearing_deg": c["bearing_deg"], "cm": None}
                                 for c in columns([[{"cm": None, "obstacle": False}] * self.cols], geometry)],
                        fit_rms=None, fit_age_s=None)
        a, b, rms, at = self._fit
        z = metric_depth(pred, a, b)
        cells = grid(forward_cm(z, y, geometry), floor_ahead, self.rows, self.cols, max_cm=self.max_cm,
                     height=height_cm(z, y, geometry))
        return dict(payload, status="ok",
                    cm=[[c["cm"] for c in row] for row in cells],
                    obstacle=[[c["obstacle"] for c in row] for row in cells],
                    height_cm=[[c["height_cm"] for c in row] for row in cells],
                    columns=columns(cells, geometry, self.clearance_cm),
                    fit_rms=round(rms, 3), fit_age_s=round(now - at, 2))


class FakeDepth:
    """For --fake (no frames): a wall at 120 cm and a box drifting across, same payload shape."""

    backend = "fake"
    tpu = True
    needs_frames = False

    def __init__(self, rows=8, cols=8, max_cm=150.0, hfov_deg=53.5):
        self.rows, self.cols, self.max_cm, self.hfov = rows, cols, max_cm, hfov_deg
        self._t0 = time.monotonic()

    def estimate(self, rgb, geometry_for, now):
        t = now - self._t0
        box = int((t / 3) % self.cols)
        cm, obstacle, height = [], [], []
        for r in range(self.rows):
            floor_cm = None if r < 3 else round(150 - (r - 3) * 25, 1)
            row = [120.0 if r < 3 else floor_cm for _ in range(self.cols)]
            hit = [r < 3 for _ in range(self.cols)]
            if r >= 3:
                row[box] = 45.0 + random.random() * 2
                hit[box] = True
            cm.append(row)
            obstacle.append(hit)
            height.append([round(30.0 - 10.0 * r, 1) if r < 3 else (round(12.0 - r, 1) if h else 0.0) for h in hit])
        step = self.hfov / self.cols
        cols = [{"bearing_deg": round(self.hfov / 2 - (c + 0.5) * step, 1),
                 "cm": round(cm[self.rows - 1][c], 1) if c == box else None} for c in range(self.cols)]
        return {"frame_ts": time.time(), "rows": self.rows, "cols": self.cols, "max_cm": self.max_cm, "ms": 0.0,
                "status": "ok", "cm": cm, "obstacle": obstacle, "height_cm": height, "columns": cols,
                "fit_rms": 0.05, "fit_age_s": 0.0}


__all__ = ["TOPIC", "DetectorUnavailable", "DepthEstimator", "FakeDepth", "TpuDepth", "camera_rays", "columns",
           "fit_scale", "forward_cm", "grid", "height_cm", "metric_depth", "resample"]
