"""The robot is stuck: wedged in a corner, between furniture, or at something its sensors do not see.

The "target" of the contract is here the place where it got stuck, to get away
from. It is not seen but remembered, so it is always reported, a little wrong.
"""
import numpy as np

from learned_locomotion.goto import flats
from learned_locomotion.goto.world import FAR, ROBOT_R, Rooms
from learned_locomotion.route.world import passable

KINDS = ("corner", "furniture", "hidden")
AWAY_M, AHEAD_M = 0.50, 0.35        # free again: this far from there, and this much room ahead


class StuckRooms(Rooms):

    solid_target = False

    def __init__(self, n, rng, hard=None):
        self.hidden = np.zeros((n, 8), bool)        # low things: legs hit them, no sensor sees them
        self.err = np.zeros((n, 2))
        super().__init__(n, rng, 8, hard)

    def _room(self, i):
        kind = self.hard or self.rng.choice(KINDS)
        for _ in range(500):
            if self._try(i, kind):
                return
        raise RuntimeError("no room found")

    def _flat(self, i, layout):
        rng = self.rng
        self._enter(i, layout)
        self.hidden[i] = False
        px, py = layout.at(*(rng.uniform(0, k, 400) for k in flats.GRID))
        clear = np.minimum(layout.clear(px, py), (layout.half - np.abs(np.stack([px, py], axis=1))).min(axis=1)) - ROBOT_R
        inside = (np.abs(px) < layout.half[0]) & (np.abs(py) < layout.half[1])
        stand = np.array(layout.at(*layout.stand.T)).T
        open_ = np.hypot(px[:, None] - stand[:, 0], py[:, None] - stand[:, 1]).min(axis=1) < 0.15     # not walled in
        spots = np.flatnonzero(inside & open_ & (clear > 0.0) & (clear < 0.04))
        if not len(spots):
            self.flat[i], self.boxes[i] = False, FAR
            return self._room(i)
        x, y = px[spots[0]], py[spots[0]]
        a = np.linspace(-np.pi, np.pi, 48)
        wx, wy = x + 0.12 * np.cos(a), y + 0.12 * np.sin(a)
        ahead = a[np.argmin(np.minimum(layout.clear(wx, wy), np.minimum(layout.half[0] - np.abs(wx), layout.half[1] - np.abs(wy))))]
        self._stuck(i, np.array([x, y]), ahead + rng.uniform(-0.7, 0.7))

    def _try(self, i, kind):
        rng = self.rng
        half = rng.uniform(1.0, 2.0, 2)
        centres, radii, hidden = [], [], []

        def beside(xy, bearing, gap):
            r = rng.uniform(0.04, 0.18)
            return xy + (ROBOT_R + gap + r) * np.array([np.cos(bearing), np.sin(bearing)]), r

        if kind == "corner":
            sign = rng.choice([-1.0, 1.0], 2)
            xy = sign * (half - ROBOT_R - rng.uniform(0.0, 0.03, 2))
            yaw = np.arctan2(sign[1], sign[0]) + rng.uniform(-0.7, 0.7)
        else:
            xy, yaw = rng.uniform(-1, 1, 2) * (half - 0.35), rng.uniform(-np.pi, np.pi)
            c, r = beside(xy, yaw + rng.uniform(-0.5, 0.5), rng.uniform(0.0, 0.02))
            centres, radii, hidden = [c], [r], [kind == "hidden"]
            for _ in range(rng.integers(1, 4) if kind == "furniture" else 0):
                c, r = beside(xy, yaw + rng.uniform(-2.2, 2.2), rng.uniform(0.01, 0.10))
                centres.append(c)
                radii.append(r)
                hidden.append(False)
        for _ in range(rng.integers(0, 4)):
            c, r = rng.uniform(-1, 1, 2) * half, rng.uniform(0.04, 0.2)
            if np.hypot(*(c - xy)) > r + ROBOT_R + 0.1:
                centres.append(c)
                radii.append(r)
                hidden.append(False)
        every, every_r = np.full((self.k, 2), FAR), np.full(self.k, 0.05)
        if centres:
            every[:len(centres)], every_r[:len(centres)] = centres, radii
        a = rng.uniform(-np.pi, np.pi, 6)
        goals = xy + rng.uniform(0.6, 0.9, (6, 1)) * np.stack([np.cos(a), np.sin(a)], axis=1)
        inside = [g for g in goals if (np.abs(g) < half - ROBOT_R - 0.05).all()
                  and (np.hypot(*(every - g).T) > every_r + ROBOT_R + 0.05).all()]
        if not inside or not passable(half, every, every_r, xy, inside[0], margin=0.02):
            return False
        self.half[i], self.obst[i], self.obst_r[i] = half, every, every_r
        self.hidden[i] = np.arange(self.k) < 0
        self.hidden[i, :len(hidden)] = hidden
        self._stuck(i, xy, yaw)
        return True

    def _stuck(self, i, xy, yaw):
        self.pose[i] = (*xy, yaw)
        self.target[i] = xy + ROBOT_R * np.array([np.cos(yaw), np.sin(yaw)])
        self.target_r[i] = self.target_h[i] = 0.0
        self.err[i] = self.rng.normal(0, 0.03, 2)

    def cast(self, bearings, with_target=True, everything=False):
        if everything:
            return super().cast(bearings, with_target)
        real, self.obst = self.obst, np.where(self.hidden[..., None], FAR, self.obst)
        try:
            return super().cast(bearings, with_target)
        finally:
            self.obst = real

    def detect(self):
        rel = self.target + self.err - self.pose[:, :2]
        bearing = np.arctan2(rel[:, 1], rel[:, 0]) - self.pose[:, 2]
        yes = np.ones(self.n, bool)
        return yes, (bearing + np.pi) % (2 * np.pi) - np.pi, np.hypot(*rel.T), yes, np.zeros(self.n)

    def away(self):
        return np.hypot(*(self.target - self.pose[:, :2]).T)

    def there(self):
        ahead = self.cast(np.tile(np.radians([-20.0, -10.0, 0.0, 10.0, 20.0]), (self.n, 1)), everything=True).min(axis=1)
        return (self.away() > AWAY_M) & (ahead > AHEAD_M)
