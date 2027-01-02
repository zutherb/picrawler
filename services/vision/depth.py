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

Where the floor falls away (a stair edge) the network sees farther than
the floor would be: `drops` marks such cells with the distance where the
floor ends, drop_cm is the nearest one roughly ahead (the arbiter's
cliff_stop rule watches it). A fresh ultrasonic echo anchors the scale:
the nearest point in the image's middle near the horizon is pinned to the
echo's distance (echo_anchor), weighted like ECHO_WEIGHT of the floor
pixels, so the fit holds up when little floor is visible. The drops come
from the floor alone: the network squeezes far distances, and a fit bent to
an echo at 50-90 cm made plain floor look like an edge (false cliff stops on
parquet, 2026-12-25).

`points` keeps more of the map for the mapper's 3D room model: per block
of block x block pixels (a 32 x 32 raster for MiDaS' 256 x 256) the median
distance and height of the pixels that stand above the floor, with the
block's own bearing. The vision service publishes it less often, on
sensor/vision/points, so the 8 x 8 grid stays small.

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
POINTS_TOPIC = "sensor/vision/points"
POINTS_RASTER = 32                # points per image side (blocks of 8 pixels for MiDaS' 256)
ECHO_RANGE_CM = (15.0, 150.0)     # ultrasonic readings used to anchor the depth scale
OUTLIER_ROUNDS = 3                # refits without the floor pixels that do not fit
ECHO_WEIGHT = 0.3                 # the echo counts like this share of the floor pixels


def camera_x(geometry):
    """Per image column: x_norm."""
    return (np.arange(geometry.width) + 0.5 - geometry.cx) / geometry.fx


def camera_rays(geometry):
    """Per pixel: (y_norm, depth of the floor along the optical axis or nan above the horizon)."""
    h, w = geometry.height, geometry.width
    x = camera_x(geometry)
    v = (np.arange(h) + 0.5)[:, None] * np.ones((1, w))
    y = (v - geometry.cy) / geometry.fy
    down = geometry.level(x, y)[2]
    with np.errstate(divide="ignore", invalid="ignore"):
        floor_z = np.where(down > 1e-6, geometry.height_cm / down, np.nan)
    return y, floor_z


def fit_scale(pred, floor_z, mask, max_cm=150.0, min_points=50, anchor=None, outlier=0.3):
    """(a, b, rms_rel) with 1/z ~ a * pred + b over floor pixels (mask), or None.

    rms_rel: relative depth error of the fit on those pixels, the first
    sign of whether the network's floor is any good. Pixels off by more than
    `outlier` after a fit are left out of the next (up to OUTLIER_ROUNDS): what looks like
    floor but lies lower (beyond a stair edge) must not bend the plane.
    anchor: (pred value, z cm, weight) of one more known point, e.g. the
    ultrasonic echo, counted like `weight` floor pixels.
    """
    sel = mask & np.isfinite(floor_z) & (floor_z <= max_cm)
    if int(sel.sum()) < min_points:
        return None
    p = pred[sel].astype(np.float64)
    target = floor_z[sel].astype(np.float64)

    def solve(p, target):
        A = np.stack([p, np.ones_like(p)], axis=1)
        y = 1.0 / target
        if anchor is not None:
            w = math.sqrt(anchor[2])
            A = np.vstack([A, [[anchor[0] * w, w]]])
            y = np.append(y, w / anchor[1])
        (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
        return a, b

    a, b = solve(p, target)
    fitted = a * p + b
    for _ in range(OUTLIER_ROUNDS):
        if a <= 0 or np.any(fitted <= 0):
            break
        keep = np.abs(1.0 / fitted - target) / target <= outlier
        if not min_points <= int(keep.sum()) < keep.size:
            break
        p, target = p[keep], target[keep]
        a, b = solve(p, target)
        fitted = a * p + b
    if a <= 0 or np.any(fitted <= 0):
        return None
    rel = (1.0 / fitted - target) / target
    return float(a), float(b), float(np.sqrt(np.mean(rel ** 2)))


def echo_anchor(pred, z_floor_fit, y, geometry, echo_cm, floor_mask, half_deg=8.0, max_off=0.5):
    """(pred value, z cm) where the ultrasonic echo hit, or None.

    The sensor looks straight ahead along the body, like the camera but for its tilt: its echo is the nearest thing in
    the image's middle near the horizon. That pixel window's nearest point
    (high percentile of the inverse depth) gets the echo's distance. None
    when the window is mostly floor (the echo is not from there), or when
    the floor-only fit puts it more than max_off (relative) away: the echo
    probably came from something thin the network does not see."""
    h, w = pred.shape
    down = y * math.cos(geometry.tilt) + math.sin(geometry.tilt)
    rows = np.abs(down[:, 0] if down.ndim == 2 else down) <= math.sin(math.radians(half_deg))
    half_px = geometry.fx * math.tan(math.radians(half_deg))
    cols = np.abs(np.arange(w) + 0.5 - geometry.cx) <= half_px
    window = np.zeros((h, w), dtype=bool)
    window[np.ix_(rows, cols)] = True
    if not window.any() or floor_mask[window].mean() > 0.5:
        return None
    value = float(np.percentile(pred[window], 90))
    z_echo = echo_cm * math.cos(geometry.tilt)            # level ray: forward = z / cos(tilt)
    z_fit = float(np.nanpercentile(z_floor_fit[window], 10)) if np.isfinite(z_floor_fit[window]).any() else None
    if z_fit is None or abs(z_fit - z_echo) / z_echo > max_off:
        return None
    return value, z_echo


def drops(ahead, floor_ahead, rows=8, cols=8, ratio=1.35, min_share=0.5, max_cm=150.0):
    """[[cm or None]]: cells where the floor falls away (a stair edge, the end of a table top).

    A pixel below the horizon whose floor would be within max_cm, but which
    the network sees clearly farther (or not at all) than that floor, looks
    past an edge. A cell with at least min_share such pixels gets the
    distance where its floor ends (the nearest of their floor distances)."""
    h, w = ahead.shape
    floor = np.isfinite(floor_ahead) & (floor_ahead <= max_cm)
    with np.errstate(invalid="ignore"):
        beyond = floor & (~np.isfinite(ahead) | (ahead > ratio * floor_ahead))
    out = []
    for r in range(rows):
        rs = slice(r * h // rows, (r + 1) * h // rows)
        row = []
        for c in range(cols):
            cs = slice(c * w // cols, (c + 1) * w // cols)
            n = int(floor[rs, cs].sum())
            hit = beyond[rs, cs]
            if n == 0 or int(hit.sum()) < min_share * n:
                row.append(None)
            else:
                row.append(round(float(np.min(floor_ahead[rs, cs][hit])), 1))
        out.append(row)
    return out


def nearest_drop(drop_cells, cols_info, half_width_deg=20.0):
    """Distance to the nearest edge roughly ahead (columns within half_width_deg), or None."""
    near = [cell for row in drop_cells for c, cell in enumerate(row)
            if cell is not None and c < len(cols_info) and abs(cols_info[c]["bearing_deg"]) <= half_width_deg]
    return min(near) if near else None


def metric_depth(pred, a, b):
    """Depth along the optical axis in cm (nan where the fit says 'beyond infinity')."""
    inv = a * pred.astype(np.float64) + b
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(inv > 1e-6, 1.0 / inv, np.nan)


def forward_cm(z, y, geometry, x=0.0):
    """Horizontal distance ahead of the camera for depth z along each pixel's ray (x only matters for a roll)."""
    return z * geometry.level(x, y)[1]


def height_cm(z, y, geometry, x=0.0):
    """Height above the floor of the point at depth z along each pixel's ray."""
    return geometry.height_cm - z * geometry.level(x, y)[2]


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


def points(ahead, floor_ahead, height, geometry, block=8, max_cm=150.0, min_height_cm=3.0, max_height_cm=200.0,
           obstacle_ratio=0.85, min_share=0.25):
    """[[bearing_deg, cm, height_cm]]: one point per block x block pixels where at least min_share of
    the pixels stand clearly closer than the floor (as in grid), the median of those pixels' forward
    distance (cm, as grid's cells) and height above the floor. Floor-level points are left out."""
    h, w = ahead.shape
    rows, cols = h // block, w // block
    if not rows or not cols:
        return []
    shape = (rows, block, cols, block)
    a = ahead[:rows * block, :cols * block]
    f = floor_ahead[:rows * block, :cols * block]
    hgt = height[:rows * block, :cols * block]
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(a) & (a > 0) & (a <= max_cm) & np.isfinite(hgt)
        hit = ok & (~np.isfinite(f) | (a < obstacle_ratio * f))
    count = hit.reshape(shape).sum(axis=(1, 3))
    enough = count >= max(1, int(min_share * block * block))
    if not enough.any():
        return []
    a_hit = np.where(hit, a, np.nan).reshape(shape).transpose(0, 2, 1, 3).reshape(rows, cols, -1)
    h_hit = np.where(hit, hgt, np.nan).reshape(shape).transpose(0, 2, 1, 3).reshape(rows, cols, -1)
    out = []
    for r, c in zip(*np.nonzero(enough)):
        cm = float(np.nanmedian(a_hit[r, c]))
        up = float(np.nanmedian(h_hit[r, c]))
        if min_height_cm <= up <= max_height_cm:
            out.append([round(geometry.bearing((c + 0.5) * block), 1), round(cm), round(up)])
    return out


def columns(cells, geometry, clearance_cm=25.0, min_height_cm=3.0):
    """Per grid column: bearing of its centre and the nearest obstacle cell between min_height_cm and
    clearance_cm high (cm, or None when the column shows nothing in the crawler's way).

    Lower than that it is floor the network took for nearer than it is, mostly at the picture's lower
    corners: 14 cm away, 2.6 cm high where nothing was (on the robot, 2027-01-02). Two such columns are
    enough to make the patrol policy turn on the spot."""
    cols = len(cells[0]) if cells else 0
    out = []
    for c in range(cols):
        u = (c + 0.5) * geometry.width / cols
        near = [row[c]["cm"] for row in cells
                if row[c]["obstacle"] and row[c]["cm"] is not None
                and (row[c].get("height_cm") is None or min_height_cm <= row[c]["height_cm"] <= clearance_cm)]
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
        self._floor_fit = None            # (a, b) without the echo, for the drops
        self._rays = None                 # (geometry key, y, floor_z, floor_ahead)

    def _rays_for(self, geometry):
        key = (geometry.width, geometry.height, geometry.fx, geometry.fy, geometry.tilt, geometry.height_cm,
               geometry.roll, geometry.pitch)
        if self._rays is None or self._rays[0] != key:
            y, floor_z = camera_rays(geometry)
            self._rays = (key, y, floor_z, forward_cm(floor_z, y, geometry, camera_x(geometry)))
        return self._rays[1:]

    def estimate(self, rgb, geometry_for, now, echo_cm=None, with_points=False):
        """rgb: lores frame (any size); geometry_for(w, h): CameraGeometry for that size;
        echo_cm: a fresh ultrasonic distance (straight ahead), used to anchor the scale;
        with_points: also a "points" list (see points()) when the fit is good."""
        frame = resample(rgb, self.model.size)
        geometry = geometry_for(self.model.size, self.model.size)
        pred, ms = self.model.predict(frame)
        y, floor_z, floor_ahead = self._rays_for(geometry)
        mask = floor.floor_mask(frame)
        fit = fit_scale(pred, floor_z, mask, max_cm=self.max_cm)
        floor_fit, anchored = fit, False
        if fit is not None and echo_cm is not None and ECHO_RANGE_CM[0] <= echo_cm <= ECHO_RANGE_CM[1]:
            anchor = echo_anchor(pred, metric_depth(pred, fit[0], fit[1]), y, geometry, echo_cm, mask)
            if anchor is not None:
                n = int((mask & np.isfinite(floor_z) & (floor_z <= self.max_cm)).sum())
                with_echo = fit_scale(pred, floor_z, mask, max_cm=self.max_cm,
                                      anchor=anchor + (ECHO_WEIGHT * n,))
                if with_echo is not None:
                    fit, anchored = with_echo, True
        if fit is not None and fit[2] <= self.max_fit_rms:
            self._fit, self._floor_fit = fit + (now,), floor_fit[:2]
        payload = {"frame_ts": time.time(), "rows": self.rows, "cols": self.cols, "max_cm": self.max_cm,
                   "ms": round(ms, 1)}
        if self._fit is None or now - self._fit[3] > self.hold_s:
            empty = [[None] * self.cols for _ in range(self.rows)]
            return dict(payload, status="no_floor", cm=empty, obstacle=[[False] * self.cols for _ in empty],
                        columns=[{"bearing_deg": c["bearing_deg"], "cm": None}
                                 for c in columns([[{"cm": None, "obstacle": False}] * self.cols], geometry)],
                        fit_rms=None, fit_age_s=None)
        a, b, rms, at = self._fit
        z, x = metric_depth(pred, a, b), camera_x(geometry)
        ahead = forward_cm(z, y, geometry, x)
        cells = grid(ahead, floor_ahead, self.rows, self.cols, max_cm=self.max_cm, height=height_cm(z, y, geometry, x))
        cols = columns(cells, geometry, self.clearance_cm)
        z_floor_fit = metric_depth(pred, *self._floor_fit)
        by_floor = forward_cm(z_floor_fit, y, geometry, x)
        # the same without the echo's help: who checks the camera against the echo needs this one
        unanchored = columns(grid(by_floor, floor_ahead, self.rows, self.cols, max_cm=self.max_cm,
                                  height=height_cm(z_floor_fit, y, geometry, x)), geometry, self.clearance_cm)
        edge = drops(by_floor, floor_ahead, self.rows, self.cols, max_cm=self.max_cm)
        if with_points:
            payload["points"] = points(ahead, floor_ahead, height_cm(z, y, geometry, x), geometry,
                                       block=max(1, ahead.shape[1] // POINTS_RASTER), max_cm=self.max_cm)
        return dict(payload, status="ok",
                    cm=[[c["cm"] for c in row] for row in cells],
                    obstacle=[[c["obstacle"] for c in row] for row in cells],
                    height_cm=[[c["height_cm"] for c in row] for row in cells],
                    columns=cols, columns_unanchored=unanchored, drop=edge, drop_cm=nearest_drop(edge, cols), echo_anchor=anchored,
                    fit_rms=round(rms, 3), fit_age_s=round(now - at, 2))


class FakeDepth:
    """For --fake (no frames): a wall at 120 cm and a box drifting across, same payload shape."""

    backend = "fake"
    tpu = True
    needs_frames = False

    def __init__(self, rows=8, cols=8, max_cm=150.0, hfov_deg=53.5):
        self.rows, self.cols, self.max_cm, self.hfov = rows, cols, max_cm, hfov_deg
        self._t0 = time.monotonic()

    def estimate(self, rgb, geometry_for, now, echo_cm=None, with_points=False):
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
        extra = {}
        if with_points:                   # the wall (10-30 cm high) and the box, a few points each
            extra["points"] = [[round(self.hfov / 2 - (c + 0.5) * step / 4, 1), 120, z]
                               for c in range(self.cols * 4) for z in (10, 20, 30)]
            extra["points"] += [[cols[box]["bearing_deg"], 46, z] for z in (4, 8)]
        return {**extra, "frame_ts": time.time(), "rows": self.rows, "cols": self.cols, "max_cm": self.max_cm,
                "ms": 0.0, "status": "ok", "cm": cm, "obstacle": obstacle, "height_cm": height, "columns": cols,
                "drop": [[None] * self.cols for _ in range(self.rows)], "drop_cm": None, "echo_anchor": False,
                "fit_rms": 0.05, "fit_age_s": 0.0}


__all__ = ["TOPIC", "DetectorUnavailable", "DepthEstimator", "FakeDepth", "TpuDepth", "camera_rays", "columns",
           "drops", "echo_anchor", "fit_scale", "forward_cm", "grid", "height_cm", "metric_depth",
           "nearest_drop", "points", "resample", "POINTS_TOPIC"]
