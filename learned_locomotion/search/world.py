"""Something out of view to look for: behind the robot, behind furniture or in the other room."""
import numpy as np

from learned_locomotion.goto.world import Rooms
from learned_locomotion.roam.world import RoamRooms

KINDS = ("same", "other", "hidden")     # turning is enough; behind the door; there and not to be seen from the start
STEADY = 3                          # seen this many times running: found, goto or follow takes over


class SearchRooms(RoamRooms):

    solid_target = True

    def __init__(self, n, rng, hard=None):
        self.streak = np.zeros(n, int)
        super().__init__(n, rng, hard)

    def _room(self, i):
        rng = self.rng
        kind = self.hard or rng.choice(KINDS, p=[0.2, 0.2, 0.6])
        self.visited[i] = False
        self.streak[i] = 0
        while True:
            if not self._try(i, "open" if kind == "same" else "door"):
                continue
            self.target_r[i], self.target_h[i] = rng.uniform(0.05, 0.16), rng.uniform(0.15, 1.6)
            if kind != "hidden" or not self._in_sight(i):
                break
        if kind == "same":                          # not simply in front of the camera
            to = np.arctan2(*(self.target[i] - self.pose[i, :2])[::-1])
            self.pose[i, 2] = to + rng.uniform(1.2, 2 * np.pi - 1.2)
        self.err[i] = self.err_scale[i] = 0.0

    def _flat(self, i, layout):
        rng = self.rng
        self._enter(i, layout)
        self.visited[i], self.streak[i], self.mapped[i] = False, 0, True
        near = rng.random() < 0.25                  # else not to be seen from the start by turning
        self._place(i, rng.uniform(0.05, 0.3), rng.uniform(0.15, 1.6),
                    lambda start, goal: layout.sees(start, goal) == near)
        self.err[i] = self.err_scale[i] = 0.0

    def _in_sight(self, i):
        """Could any part of the target be seen from the start by turning?"""
        rel = self.target[i] - self.pose[i, :2]
        far = np.hypot(*rel)
        half = np.arcsin(min(self.target_r[i] / far, 0.99))
        a = np.arctan2(rel[1], rel[0]) + half * np.linspace(-1, 1, 9)
        way = np.stack([np.cos(a), np.sin(a)], axis=1)
        c = self.obst[i] - self.pose[i, :2]
        along = way @ c.T
        across = np.sqrt(np.maximum((c ** 2).sum(1) - along ** 2, 0))
        blocked = ((across < self.obst_r[i]) & (along > 0) & (along < far)).any(axis=1)
        return bool((~blocked).any())

    def detect(self):
        found = Rooms.detect(self)
        self.streak = np.where(found[0], self.streak + 1, 0)
        self._next_node()                           # only for the reward: the way through the door
        return found

    def there(self):
        return self.streak >= STEADY
