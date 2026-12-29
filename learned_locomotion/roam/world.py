"""Rooms to walk around in without a goal, and how much of the floor was visited."""
import numpy as np

from learned_locomotion.goto.world import FAR, START_GAP
from learned_locomotion.route.world import WALL_SLOTS, Homes

KINDS = ("empty", "furnished", "home")      # up to one thing; three to six; two rooms and a door
CELL_M, REACH_M, CELLS = 0.25, 0.20, 28     # floor counts as visited this close to the body's centre


class RoamRooms(Homes):

    def __init__(self, n, rng, hard=None):
        self.visited = np.zeros((n, CELLS, CELLS), bool)
        super().__init__(n, rng, hard)

    def _room(self, i):
        rng = self.rng
        kind = self.hard or rng.choice(KINDS)
        self.visited[i] = False
        if kind == "home":
            while not self._try(i, "door"):
                pass
        else:
            self.half[i] = half = rng.uniform(1.0, 2.2, 2)
            start = rng.uniform(-1, 1, 2) * (half - 0.4)
            self.obst[i], self.obst_r[i] = FAR, 0.05
            self.mapped[i] = True
            for j in WALL_SLOTS + np.arange(rng.integers(0, 2) if kind == "empty" else rng.integers(3, 7)):
                c, r = rng.uniform(-1, 1, 2) * half, rng.uniform(0.04, 0.25)
                if np.hypot(*(c - start)) > r + START_GAP:
                    self.obst[i, j], self.obst_r[i, j] = c, r
            self.pose[i] = (*start, rng.uniform(-np.pi, np.pi))
        self.target[i], self.target_r[i], self.target_h[i] = 0.0, 0.0, 0.0
        self.err[i] = self.err_scale[i] = 0.0

    def _flat(self, i, layout):
        self._enter(i, layout)
        self.visited[i], self.mapped[i] = False, True
        self._place(i, 0.0, 0.0, lambda start, goal: True)
        self.err[i] = self.err_scale[i] = 0.0

    def detect(self):
        no, zero = np.zeros(self.n, bool), np.zeros(self.n)
        return no, zero, zero, no, zero

    def there(self):
        return np.zeros(self.n, bool)

    def visit(self):
        """Mark the floor around the robot; returns the number of new cells per room."""
        centre = (np.arange(CELLS) + 0.5 - CELLS / 2) * CELL_M
        dx, dy = centre - self.pose[:, :1], centre - self.pose[:, 1:2]
        here = dx[:, :, None] ** 2 + dy[:, None, :] ** 2 < REACH_M ** 2
        new = here & ~self.visited
        self.visited |= here
        return new.sum(axis=(1, 2))
