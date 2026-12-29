"""Random flats for training: two to four rooms with doors, furniture with edges, table legs.

A Layout is geometry around the flat's middle: axis-aligned boxes inside four outer walls,
the places the robot can stand and get to, and for some of them how far it is
from everywhere else (Dijkstra on a 10 cm grid), so a policy can be rewarded for the way
around walls. Rooms (goto/world.py) takes flats from a pool, the policies' own worlds say
what happens in them. The home of mujoco_home.py is not made here: it is the test.
"""
import heapq

import numpy as np

BOXES = 40
CELL_M = 0.10
GRID = (68, 58)                         # cells, enough for the largest flat
GOALS = 8                               # places per layout with a field of distances
NEAR_M = 0.05                           # more room than the robot's radius where it starts and goes
STEPS = [(a, b, float(np.hypot(a, b)) * CELL_M) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]


class Layout:

    def __init__(self, rng, robot_r):
        while not self._build(rng, robot_r):
            pass

    def _build(self, rng, robot_r):
        self.half = half = np.array([rng.uniform(1.8, 3.2), rng.uniform(1.6, 2.7)])
        boxes, doors, rooms = [], [], []

        def wall(at, lo, hi, across):
            """A wall at x = at (across: y = at) from lo to hi with one door, sometimes two."""
            gaps = []
            for _ in range(1 + (rng.random() < 0.2)):
                width = rng.uniform(0.7, 1.0)
                if hi - lo < width + 0.3:
                    return False
                middle = rng.uniform(lo + width / 2 + 0.1, hi - width / 2 - 0.1)
                if all(abs(middle - m) > (width + w) / 2 + 0.1 for m, w in gaps):
                    gaps.append((middle, width))
            start = lo
            for middle, width in sorted(gaps) + [(hi + 1.0, 2.0)]:
                end = middle - width / 2
                if end > start:
                    boxes.append((start, at - 0.04, end, at + 0.04) if across else (at - 0.04, start, at + 0.04, end))
                start = middle + width / 2
            doors.extend((m, at) if across else (at, m) for m, _ in gaps)
            return True

        x = rng.uniform(-0.25, 0.25) * half[0]
        if not wall(x, -half[1], half[1], False):
            return False
        for x0, x1 in ((-half[0], x), (x, half[0])):
            if rng.random() < 0.65:
                y = rng.uniform(-0.25, 0.25) * half[1]
                if not wall(y, x0, x1, True):
                    return False
                rooms += [(x0, -half[1], x1, y), (x0, y, x1, half[1])]
            else:
                rooms.append((x0, -half[1], x1, half[1]))
        for x0, y0, x1, y1 in rooms:
            for _ in range(rng.integers(1, 5)):
                kind = rng.choice(["side", "legs", "small"], p=[0.5, 0.3, 0.2])
                w, d = (rng.uniform(0.4, 1.9), rng.uniform(0.25, 0.9)) if kind == "side" else \
                    (rng.uniform(0.35, 1.2), rng.uniform(0.35, 0.8)) if kind == "legs" else rng.uniform(0.08, 0.35, 2)
                if rng.random() < 0.5:
                    w, d = d, w
                if w > x1 - x0 - 0.5 or d > y1 - y0 - 0.5:
                    continue
                a, b = rng.uniform(x0 + 0.04, x1 - 0.04 - w), rng.uniform(y0 + 0.04, y1 - 0.04 - d)
                if kind == "side":                          # along one of the walls
                    side = rng.integers(4)
                    a = (a, a, x0 + 0.04, x1 - 0.04 - w)[side]
                    b = (y0 + 0.04, y1 - 0.04 - d, b, b)[side]
                if any(np.hypot(max(a - p, 0, p - a - w), max(b - q, 0, q - b - d)) < 0.5 for p, q in doors):
                    continue
                boxes += [(a, b, a + w, b + d)] if kind != "legs" else \
                    [(p, q, p + 0.04, q + 0.04) for p in (a, a + w - 0.04) for q in (b, b + d - 0.04)]
        if len(boxes) > BOXES:
            return False
        self.boxes = np.full((BOXES, 4), 50.0)
        self.boxes[:len(boxes)] = boxes

        i, j = np.meshgrid(*(np.arange(k) for k in GRID), indexing="ij")
        px, py = self.at(i, j)
        clear = np.minimum(self.clear(px, py), np.minimum(half[0] - np.abs(px), half[1] - np.abs(py)))
        self.free = clear > robot_r + NEAR_M
        self.cost = np.where(self.free, 1.0, np.where(clear > robot_r, 2.0, np.where(clear > 0.0, 6.0, 60.0)))
        cells = np.argwhere(self.free)
        if len(cells) < 60:
            return False
        reached = self.spread(cells[rng.integers(len(cells))], self.free)
        self.stand = np.argwhere(np.isfinite(reached))      # one connected part, of every room something
        if len(self.stand) < 0.7 * len(cells):
            return False
        sx, sy = self.at(*self.stand.T)
        if not all(((sx > a) & (sx < c) & (sy > b) & (sy < d)).sum() > 12 for a, b, c, d in rooms):
            return False
        self.goals = self.stand[rng.choice(len(self.stand), GOALS, replace=False)]
        self.fields = np.stack([self.spread(g) for g in self.goals]).astype(np.float32)
        return True

    def at(self, i, j):
        """The middle of a cell, m."""
        return (i + 0.5) * CELL_M - GRID[0] * CELL_M / 2, (j + 0.5) * CELL_M - GRID[1] * CELL_M / 2

    def clear(self, x, y):
        """Distance to the nearest box, 0 inside."""
        b = self.boxes
        dx = np.maximum(np.maximum(b[:, 0] - x[..., None], x[..., None] - b[:, 2]), 0.0)
        dy = np.maximum(np.maximum(b[:, 1] - y[..., None], y[..., None] - b[:, 3]), 0.0)
        return np.hypot(dx, dy).min(axis=-1)

    def spread(self, start, only=None):
        """Way in m from start to every cell; only: walk there and nowhere else."""
        far = np.full(GRID, np.inf)
        far[tuple(start)] = 0.0
        heap = [(0.0, int(start[0]), int(start[1]))]
        while heap:
            d, i, j = heapq.heappop(heap)
            if d > far[i, j]:
                continue
            for a, b, step in STEPS:
                p, q = i + a, j + b
                if 0 <= p < GRID[0] and 0 <= q < GRID[1] and (only is None or only[p, q]):
                    new = d + step * (self.cost[p, q] + self.cost[i, j]) / 2
                    if new < far[p, q]:
                        far[p, q] = new
                        heapq.heappush(heap, (new, p, q))
        return far

    def sees(self, a, b, spare=0.0):
        """Is the straight line from a to b free of boxes (spare: this much room on both sides)?"""
        n = max(2, int(np.hypot(*(np.subtract(b, a))) / 0.04))
        t = np.linspace(0, 1, n)
        return bool((self.clear(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])) > spare).all())


def look_up(fields, x, y):
    """Bilinear values of one field per row (n, *GRID) at (x, y)."""
    u = np.clip(x / CELL_M + GRID[0] / 2 - 0.5, 0, GRID[0] - 1.001)
    v = np.clip(y / CELL_M + GRID[1] / 2 - 0.5, 0, GRID[1] - 1.001)
    i, j, k = u.astype(int), v.astype(int), np.arange(len(fields))
    p, q = u - i, v - j
    return ((1 - p) * (1 - q) * fields[k, i, j] + p * (1 - q) * fields[k, i + 1, j]
            + (1 - p) * q * fields[k, i, j + 1] + p * q * fields[k, i + 1, j + 1])


def way_point(fields, x, y, ahead):
    """The point `ahead` m further down the field of each row, as the mapper's route has it."""
    i = np.clip((x / CELL_M + GRID[0] / 2).astype(int), 1, GRID[0] - 2)
    j = np.clip((y / CELL_M + GRID[1] / 2).astype(int), 1, GRID[1] - 2)
    k, done = np.arange(len(fields)), np.zeros(len(fields))
    for _ in range(int(np.max(ahead, initial=0.0) / CELL_M) + 1):
        near = np.stack([fields[k, np.clip(i + a, 0, GRID[0] - 1), np.clip(j + b, 0, GRID[1] - 1)] for a, b, _ in STEPS], axis=1)
        best = near.argmin(axis=1)
        go = (near[k, best] < fields[k, i, j]) & (done < ahead)
        a, b, step = np.array(STEPS)[best].T
        i, j, done = i + (go * a).astype(int), j + (go * b).astype(int), done + go * step
    return (i + 0.5) * CELL_M - GRID[0] * CELL_M / 2, (j + 0.5) * CELL_M - GRID[1] * CELL_M / 2
