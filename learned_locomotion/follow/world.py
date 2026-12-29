"""A person who walks around the room, stands, and walks on.

People are far faster than the robot (7.7 cm/s), so it can only keep up while
they stroll or stop; the policy has to keep a distance, wait, start again and
look for someone who went out of view.
"""
import numpy as np

from learned_locomotion.goto.world import FAR, ROBOT_R, START_GAP, Rooms

KINDS = ("calm", "brisk", "hidden", "lost")     # strolls; walks fast between stops; fast, with furniture; out of view at first
NEAR_M = 1.0                            # "with the person": at most this far, and roughly facing them
NEAR_RAD = np.radians(45)
PERSON_GAP = 0.25                       # a person does not walk into the robot


class PersonRooms(Rooms):

    moving = True

    def __init__(self, n, rng, hard=None):
        self.goal = np.zeros((n, 2))
        self.speed, self.wait = np.zeros(n), np.zeros(n)
        self.pace, self.stand = np.zeros((n, 2)), np.zeros((n, 2))      # ranges, m/s and s
        super().__init__(n, rng, hard=hard)

    def _room(self, i):
        rng = self.rng
        kind = self.hard or rng.choice(KINDS)
        for _ in range(500):
            half = rng.uniform(1.3, 2.4, 2)
            start = rng.uniform(-1, 1, 2) * (half - 0.4)
            r = rng.uniform(0.09, 0.15)
            person = rng.uniform(-1, 1, 2) * (half - 0.1 - r)
            if not 0.7 + r < np.hypot(*(person - start)) < 2.2:
                continue
            self.obst[i], self.obst_r[i] = FAR, 0.05
            for j in range(rng.integers(2, self.k + 1) if kind in ("hidden", "lost") else rng.integers(0, 3)):
                c, cr = rng.uniform(-1, 1, 2) * half, rng.uniform(0.05, 0.25)
                if np.hypot(*(c - start)) > cr + START_GAP and np.hypot(*(c - person)) > cr + r + 0.1:
                    self.obst[i, j], self.obst_r[i, j] = c, cr
            break
        else:
            raise RuntimeError("no room found")
        self.half[i], self.target[i], self.target_r[i], self.target_h[i] = half, person, r, rng.uniform(1.2, 1.8)
        to = np.arctan2(*(person - start)[::-1])
        self.pose[i] = (*start, to + (rng.uniform(1.2, 2 * np.pi - 1.2) if kind == "lost" else rng.uniform(-0.6, 0.6)))
        self.pace[i] = (0.03, 0.12) if kind == "calm" else (0.3, 0.8)
        self.stand[i] = (2.0, 8.0) if kind == "calm" else (8.0, 25.0)
        self.goal[i], self.wait[i] = person, rng.uniform(1.0, 5.0)

    def _flat(self, i, layout):
        rng = self.rng
        self._enter(i, layout)
        r, lost, calm = rng.uniform(0.09, 0.15), rng.random() < 0.2, rng.random() < 0.6
        self._place(i, r, rng.uniform(1.2, 1.8), lambda start, goal: 0.7 + r < np.hypot(*(goal - start)) < 2.2
                    and layout.sees(start, goal))
        to = np.arctan2(*(self.target[i] - self.pose[i, :2])[::-1])
        self.pose[i, 2] = to + (rng.uniform(1.2, 2 * np.pi - 1.2) if lost else rng.uniform(-0.6, 0.6))
        self.pace[i] = (0.03, 0.12) if calm else (0.3, 0.8)
        self.stand[i] = (2.0, 8.0) if calm else (8.0, 25.0)
        self.goal[i], self.wait[i] = self.target[i], rng.uniform(1.0, 5.0)

    def advance(self, dt):
        way = self.goal - self.target
        far = np.hypot(*way.T)
        self.wait = np.maximum(self.wait - dt, 0.0)
        go = (self.wait == 0.0) & (far > 1e-6)
        step = way / np.maximum(far, 1e-6)[:, None] * np.minimum(self.speed * dt, far)[:, None]
        new = self.target + step
        gap_new, gap = (np.hypot(*(p - self.pose[:, :2]).T) - self.target_r - ROBOT_R for p in (new, self.target))
        met = go & (gap_new < PERSON_GAP) & (gap_new < gap)
        self.target = np.where((go & ~met)[:, None], new, self.target)
        arrived = (np.hypot(*(self.goal - self.target).T) < 1e-6) | met
        for i in np.flatnonzero(arrived & (self.wait == 0.0)):
            self._stroll(i)

    def _stroll(self, i):
        """Stand for a while, then walk to another place in a straight line free of furniture."""
        rng = self.rng
        self.wait[i], self.speed[i] = rng.uniform(*self.stand[i]), rng.uniform(*self.pace[i])
        a, r = self.target[i], self.target_r[i]
        self.goal[i] = a
        for _ in range(10):
            b = rng.uniform(-1, 1, 2) * (self.half[i] - 0.1 - r)
            if self.flat[i]:
                layout = self.layouts[i]
                b = np.array(layout.at(*layout.stand[rng.integers(len(layout.stand))]))
            length = np.hypot(*(b - a))
            if not 0.5 < length < 2.5 or self.flat[i] and not self.layouts[i].sees(a, b, r + 0.03):
                continue
            u = (b - a) / length
            rel = self.obst[i] - a
            along = np.clip(rel @ u, 0, length)
            if (np.hypot(*(rel - along[:, None] * u).T) > self.obst_r[i] + r + 0.03).all():
                self.goal[i] = b
                return

    def with_person(self):
        bearing, dist = self.to_target()
        return (dist < NEAR_M) & (np.abs(bearing) < NEAR_RAD)
