"""Rooms with a target and obstacles, and what the robot's sensors report in them.

Geometry only (walls and upright cylinders seen from above), batched over n
rooms, so the same sensors serve the fast training environment and the
PyBullet evaluation. Errors are modelled on the robot's services:

- detections: bearing and floor distance from the box's bottom edge
  (services/vision/geometry.py: 9 cm high camera, so a small angle error is
  a large distance error far away), missed when small or half hidden, no
  distance when the foot is cut off by the picture's lower edge
- floor columns (floor edge / depth grid): 8 over the camera's view, 2 Hz,
  with the errors measured on the robot (ColumnErrors, spikes/perception)
- ultrasonic: nearest thing within +-7.5 degrees, misses and echoes
"""
import numpy as np

from learned_locomotion.goto import contract, flats

COLUMNS = 8
CAMERA_M = 0.066            # camera and ultrasonic ahead of the body's centre
CAMERA_H = 0.09
ROBOT_R = 0.155             # feet in the trot stance, stride and policy offsets included
TARGET_GAP, START_GAP = 0.34, 0.32
FAR = 50.0


class ColumnErrors:
    """What the camera's depth grid gets wrong, measured on the robot on 2027-01-02 (spikes/perception).

    The error of a distance belongs to the place, not to the picture: 2 to 16 % too near in every picture of a
    scene, with only 1 to 4 % noise. Beside the middle it sometimes sees something at 40 to 50 cm where nothing is,
    for seconds; in the middle the echo would notice (services/common/depth_check.py)."""

    NOISE, LOST, PHANTOMS = 0.03, 0.02, 0.5             # share of the rooms where things appear that are not there
    COMES, GOES = 0.08, 0.15                            # per reading, 2 a second: there for 3 s, gone for 6 s

    def __init__(self, n, rng):
        self.rng = rng
        self.scale = np.ones((n, COLUMNS))
        self.haunted = np.zeros(n, bool)
        self.phantom = np.full((n, COLUMNS), np.inf)

    def reset(self, i):
        rng = self.rng
        self.scale[i] = rng.uniform(0.82, 1.03) * (1 + rng.normal(0, 0.04, COLUMNS))
        self.haunted[i] = rng.random() < self.PHANTOMS
        self.phantom[i] = np.inf

    def __call__(self, d):
        """True distances (n, COLUMNS) in m -> reported ones, nan where a column says nothing."""
        rng, there = self.rng, np.isfinite(self.phantom).any(axis=1)
        chance = rng.random(len(d))
        self.phantom[there & (chance < self.GOES)] = np.inf
        for i in np.flatnonzero(self.haunted & ~there & (chance < self.COMES)):
            side, wide = rng.integers(2), rng.integers(1, 4)            # one to three columns from one edge on
            columns = slice(0, wide) if side else slice(COLUMNS - wide, COLUMNS)
            self.phantom[i, columns] = rng.uniform(0.38, 0.55)
        d = np.minimum(d * self.scale, self.phantom) * (1 + rng.normal(0, self.NOISE, d.shape))
        return np.where(rng.random(d.shape) < self.LOST, np.nan, d)


class Rooms:

    solid_target = True                 # the target is a thing that can be seen and touched
    moving = False                      # the target walks, see advance()
    flat_share = 0.0                    # of the rooms: a whole flat from goto/flats.py (training)
    pool_size = 150

    def __init__(self, n, rng, max_obstacles=5, hard=None):
        self.n, self.rng, self.k = n, rng, max_obstacles
        self.hard = hard                    # None: mixed, else "open", "behind" or "blocked"
        self.half = np.zeros((n, 2))
        self.target = np.zeros((n, 2))
        self.target_r, self.target_h = np.zeros(n), np.zeros(n)
        self.obst = np.full((n, max_obstacles, 2), FAR)
        self.obst_r = np.full((n, max_obstacles), 0.05)
        self.pose = np.zeros((n, 3))        # x, y, yaw of the body's centre
        for name in ("hfov", "vfov", "tilt", "tilt_err", "bearing_err", "miss", "us_miss", "us_echo"):
            setattr(self, name, np.zeros(n))
        self.imu_ok, self.sonar_ok, self.floor_ok = (np.ones(n, bool) for _ in range(3))
        self.column_errors = ColumnErrors(n, rng)
        self.flat = np.zeros(n, bool)
        self.boxes = np.full((n, flats.BOXES, 4), FAR)
        self.fields = np.zeros((n, *flats.GRID), np.float32)       # way to the target in a flat
        self.pool = [flats.Layout(rng, ROBOT_R) for _ in range(self.pool_size)] if self.flat_share and hard is None else []
        self.layouts = [None] * n
        self.reset(np.arange(n))

    def reset(self, idx):
        rng = self.rng
        for i in np.atleast_1d(idx):
            self.flat[i] = bool(self.pool) and rng.random() < self.flat_share
            if self.flat[i]:
                self._flat(i, self.pool[rng.integers(len(self.pool))])
            else:
                self.boxes[i] = FAR
                self._room(i)
            wide = rng.random() < 0.7       # the 102 degree camera of the robot, else the original one
            self.hfov[i], self.vfov[i] = np.radians((102.0, 67.0) if wide else (53.5, 31.0))
            self.tilt[i] = np.radians(8.0)
            self.tilt_err[i] = np.radians(rng.normal(0, 0.7))
            self.bearing_err[i] = np.radians(rng.normal(0, 1.5))
            self.miss[i] = rng.uniform(0.02, 0.2)
            self.us_miss[i], self.us_echo[i] = rng.uniform(0, 0.1), rng.uniform(0, 0.03)
            self.column_errors.reset(i)

    # --- flats ---

    def _flat(self, i, layout):
        self._enter(i, layout)
        r, h = self.rng.uniform(0.04, 0.18), self.rng.uniform(0.1, 1.6)
        self._place(i, r, h, lambda start, goal: 0.8 + r < np.hypot(*(goal - start)) < 2.6
                    and (self.rng.random() < 0.1 or layout.sees(start, goal)))

    def _enter(self, i, layout):
        self.layouts[i], self.half[i], self.boxes[i] = layout, layout.half, layout.boxes
        self.obst[i], self.obst_r[i] = FAR, 0.05

    def _place(self, i, r, h, fits, tries=60):
        """Target and robot somewhere in the flat where fits(start, goal); the last try counts anyway."""
        rng, layout = self.rng, self.layouts[i]
        for _ in range(tries):
            g = rng.integers(flats.GOALS)
            goal = np.array(layout.at(*layout.goals[g]))
            start = np.array(layout.at(*layout.stand[rng.integers(len(layout.stand))])) + rng.uniform(-0.04, 0.04, 2)
            if np.hypot(*(goal - start)) > r + START_GAP and fits(start, goal):
                break
        self.target[i], self.target_r[i], self.target_h[i], self.fields[i] = goal, r, h, layout.fields[g]
        self.pose[i] = (*start, rng.uniform(-np.pi, np.pi))

    def flat_way(self):
        """Way left to the target around the walls, for the rows that are flats."""
        return flats.look_up(self.fields, self.pose[:, 0], self.pose[:, 1])

    def _room(self, i):
        rng = self.rng
        kind = self.hard or rng.choice(["open", "behind", "blocked"], p=[0.25, 0.25, 0.5])
        for _ in range(200):
            half = rng.uniform(1.2, 2.2, 2)
            start = rng.uniform(-1, 1, 2) * (half - 0.4)
            r, h = rng.uniform(0.04, 0.18), rng.uniform(0.1, 0.5)
            target = rng.uniform(-1, 1, 2) * (half - 0.05 - r)
            way = target - start
            far = np.hypot(*way)
            if not 0.8 + r < far < 2.6:
                continue
            to = np.arctan2(way[1], way[0])
            yaw = to + (rng.uniform(-0.4, 0.4) if kind != "behind" else rng.uniform(1.2, 2 * np.pi - 1.2))
            spots, radii = [], []
            count = rng.integers(0, 3) if kind == "open" else rng.integers(1, self.k + 1)
            if kind == "blocked":           # one right on the straight line
                q = rng.uniform(0.4, 0.62)
                side = np.array([-way[1], way[0]]) / far * rng.uniform(-0.1, 0.1)
                spots.append(start + q * way + side)
                radii.append(rng.uniform(0.06, 0.16))
            for _ in range(20):
                if len(spots) >= count:
                    break
                c, cr = rng.uniform(-1, 1, 2) * half, rng.uniform(0.04, 0.2)
                off = abs(np.cross(np.append(way / far, 0), np.append(c - start, 0))[2])
                if kind == "open" and off < 0.35 + cr:
                    continue
                spots.append(c)
                radii.append(cr)
            keep = [(c, cr) for c, cr in zip(spots, radii)
                    if np.hypot(*(c - start)) > cr + START_GAP and np.hypot(*(c - target)) > cr + r + TARGET_GAP]
            if kind == "blocked" and (not keep or keep[0][0] is not spots[0]):
                continue
            self.half[i], self.target[i], self.target_r[i], self.target_h[i] = half, target, r, h
            self.obst[i], self.obst_r[i] = FAR, 0.05
            for j, (c, cr) in enumerate(keep[:self.k]):
                self.obst[i, j], self.obst_r[i, j] = c, cr
            self.pose[i] = (*start, yaw)
            return
        raise RuntimeError("no room found")

    def advance(self, dt):
        """What moves by itself goes on by dt seconds."""

    # --- geometry ---

    def eye(self):
        """Camera position, world."""
        x, y, yaw = self.pose.T
        return np.stack([x + CAMERA_M * np.cos(yaw), y + CAMERA_M * np.sin(yaw)], axis=1)

    def cast(self, bearings, with_target=True):
        """Distance from the camera along bearings (n, m) to the nearest wall, obstacle or target."""
        eye = self.eye()
        a = self.pose[:, 2:3] + bearings
        dx, dy = np.cos(a), np.sin(a)
        with np.errstate(divide="ignore", invalid="ignore"):
            tx = (np.sign(dx) * self.half[:, :1] - eye[:, :1]) / dx
            ty = (np.sign(dy) * self.half[:, 1:] - eye[:, 1:]) / dy
        best = np.maximum(np.fmin(tx, ty), 0.0)
        centres, radii = self.obst, self.obst_r
        if with_target and self.solid_target:
            centres = np.concatenate([centres, self.target[:, None]], axis=1)
            radii = np.concatenate([radii, self.target_r[:, None]], axis=1)
        rel = centres - eye[:, None]                                    # n, k, 2
        along = rel[:, None, :, 0] * dx[..., None] + rel[:, None, :, 1] * dy[..., None]
        across2 = (rel ** 2).sum(-1)[:, None] - along ** 2
        inside = radii[:, None] ** 2 - across2
        hit = np.where((inside > 0) & (along > 0), along - np.sqrt(np.maximum(inside, 0)), FAR)
        best = np.minimum(best, np.maximum(hit.min(axis=2), 0.0))
        f = np.flatnonzero(self.flat)
        if len(f):
            b = self.boxes[f][:, None] - np.tile(eye[f], 2)[:, None, None]             # f, 1, boxes, 4
            with np.errstate(divide="ignore", invalid="ignore"):
                x = b[..., [0, 2]] / dx[f][..., None, None]
                y = b[..., [1, 3]] / dy[f][..., None, None]
            enter = np.maximum(x.min(axis=-1), y.min(axis=-1))
            leave = np.minimum(x.max(axis=-1), y.max(axis=-1))
            best[f] = np.minimum(best[f], np.where((leave >= enter) & (leave > 0), np.maximum(enter, 0.0), FAR).min(axis=2))
        return best

    def to_target(self):
        """(bearing, distance to its near side) from the camera."""
        rel = self.target - self.eye()
        d = np.hypot(rel[:, 0], rel[:, 1])
        b = np.arctan2(rel[:, 1], rel[:, 0]) - self.pose[:, 2]
        return (b + np.pi) % (2 * np.pi) - np.pi, np.maximum(d - self.target_r, 0.0)

    def there(self):
        """Really arrived: at most 60 cm away and in front."""
        bearing, dist = self.to_target()
        return (dist < 0.6) & (np.abs(bearing) < np.radians(30))

    def clearance(self):
        """(to obstacles and walls, to the target) from the robot's edge, negative = touching."""
        xy = self.pose[:, :2]
        o = (np.hypot(*(self.obst - xy[:, None]).transpose(2, 0, 1)) - self.obst_r).min(axis=1)
        w = (self.half - np.abs(xy)).min(axis=1)
        f = np.flatnonzero(self.flat)
        if len(f):
            b, p = self.boxes[f], xy[f, None]
            w[f] = np.minimum(w[f], np.hypot(*np.maximum(np.maximum(b[..., :2] - p, p - b[..., 2:]), 0.0).transpose(2, 0, 1)).min(axis=1))
        t = np.hypot(*(self.target - xy).T) - self.target_r if self.solid_target else np.full(self.n, FAR)
        return np.minimum(o, w) - ROBOT_R, t - ROBOT_R

    # --- sensors ---

    def detect(self):
        """(seen, bearing, dist, dist_ok, box height): the target as sensor/vision/detections has it."""
        rng, n = self.rng, self.n
        bearing, dist = self.to_target()
        full = np.hypot(*(self.target - self.eye()).T)
        half_w = np.arcsin(np.minimum(self.target_r / np.maximum(full, 0.05), 0.99))
        rays = bearing[:, None] + half_w[:, None] * np.array([-0.8, -0.4, 0.0, 0.4, 0.8])
        free = self.cast(rays, with_target=False) > dist[:, None]
        framed = np.abs(rays) < self.hfov[:, None] / 2
        share = (free & framed).mean(axis=1)
        d = np.maximum(dist, 0.03)
        bottom = np.arctan2(CAMERA_H, d) - self.tilt                    # below the picture's middle
        top = np.arctan2(CAMERA_H - self.target_h, d) - self.tilt
        lim = self.vfov / 2
        scale = 2 * np.tan(lim)
        height = (np.tan(np.clip(bottom, -lim, lim)) - np.tan(np.clip(top, -lim, lim))) / scale
        size = np.degrees(np.sqrt(np.maximum(height * self.vfov, 0) * 2 * half_w))
        p = (1 - self.miss) * np.clip((size - 1.5) / 3.5, 0.0, 1.0)     # small ones are missed often
        seen = (share >= 0.5) & (rng.random(n) < p)
        noisy = np.arctan2(CAMERA_H, d) + self.tilt_err + np.radians(rng.normal(0, 0.35, n))
        dist_ok = seen & (bottom < 0.96 * lim) & (noisy > np.radians(1.0))
        measured = CAMERA_H / np.tan(np.maximum(noisy, np.radians(1.0)))
        b = bearing + self.bearing_err + np.radians(rng.normal(0, 1.0, n))
        return seen, b, measured, dist_ok, height

    def floor(self):
        """(bearings, distances) of the image columns, nan = free or sensor missing; the target counts as an obstacle too."""
        q = (np.arange(COLUMNS) + 0.5) / COLUMNS - 0.5
        rays = q * self.hfov[:, None]
        # each column reports the nearest thing in it: three rays per column
        step = self.hfov[:, None, None] / COLUMNS / 3 * np.array([-1.0, 0.0, 1.0])
        d = self.cast((rays[..., None] + step).reshape(self.n, -1)).reshape(self.n, COLUMNS, 3).min(axis=2)
        d = self.column_errors(d)
        return rays, np.where((d < contract.RANGE_M) & self.floor_ok[:, None], d, np.nan)

    def sonar(self):
        rng = self.rng
        d = self.cast(np.tile(np.radians([-7.5, -3.75, 0.0, 3.75, 7.5]), (self.n, 1))).min(axis=1)
        d = np.minimum(d + rng.normal(0, 0.01, self.n), 3.0)
        d = np.where(rng.random(self.n) < self.us_miss, 3.0, d)
        return np.maximum(np.where(rng.random(self.n) < self.us_echo, rng.uniform(0.05, 1.0, self.n), d), 0.0)
