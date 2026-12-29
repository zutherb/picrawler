"""Two rooms joined by a door, furniture the map knows and things it does not.

The same geometry and sensors as goto/world.py (walls between the rooms are
rows of posts), but the target is a point, not a thing: the camera cannot see
it. Where to go comes from the map, once a second, and is as wrong as the
robot's idea of where it is (localize()).
"""
import numpy as np

from learned_locomotion.goto import contract as C, flats
from learned_locomotion.goto.world import FAR, ROBOT_R, START_GAP, Rooms

KINDS = ("open", "door", "new")     # goal in the same room; in the other one; there with something new in the way
WALL_SLOTS, FURNITURE, NEW = 46, 4, 2
POST_R, POST_GAP = 0.05, 0.09
DOOR_FREE = 0.5                     # nothing stands this close to the middle of the door
DOOR_NODE = 0.35                    # way points in front of and behind the door
REPORT_EVERY = 5                    # map/route comes once a second
ARRIVE_M = 0.40                     # services/mapper ARRIVE_CM
THERE_M = 0.60                      # really there, the error of the position included
CELL_M = 0.05
MAP_PULL_S = 20.0                   # how fast wall echoes correct the heading without an IMU


class Homes(Rooms):

    solid_target = False                # the target is a point, not a body

    def __init__(self, n, rng, hard=None):
        slots = WALL_SLOTS + FURNITURE + NEW
        self.mapped = np.zeros((n, slots), bool)            # obstacles the map knows
        self.nodes = np.zeros((n, 3, 2))                    # before the door, behind it, goal
        self.leg = np.zeros(n, int)                         # the node to walk to next
        self.err = np.zeros((n, 3))                         # believed minus true pose
        self.err_scale, self.err_turn = np.zeros((n, 2)), np.zeros(n)
        self.err_yaw = np.zeros(n)                          # share of a turn missed without an IMU
        self.last = np.zeros((n, 3))
        self.count = np.zeros(n, int)
        self.look = np.zeros(n)
        super().__init__(n, rng, slots, hard)

    # --- building ---

    def _room(self, i):
        rng = self.rng
        kind = self.hard or rng.choice(KINDS, p=[0.2, 0.3, 0.5])
        for _ in range(500):
            if self._try(i, kind):
                break
        else:
            raise RuntimeError("no home found")
        self._unsure(i)

    def _unsure(self, i):
        rng = self.rng
        self.err[i] = (*rng.normal(0, 0.05, 2), np.radians(rng.normal(0, 2.0)))
        self.err_scale[i] = rng.normal(0, 0.08, 2)
        self.err_turn[i] = np.radians(rng.normal(0, 0.05))
        self.err_yaw[i] = rng.normal(0, 0.12)
        self.last[i] = self.pose[i]
        self.count[i] = REPORT_EVERY - 1                    # the first look brings a report
        self.look[i] = rng.uniform(0.35, 0.6)

    def _flat(self, i, layout):
        """The map knows the flat; up to two things in it are new."""
        rng = self.rng
        self._enter(i, layout)
        self._place(i, 0.0, 0.0, lambda start, goal: 1.2 < np.hypot(*(goal - start)))
        start = self.pose[i, :2]
        for k in range(rng.integers(0, 3)):
            c, r = np.array(layout.at(*layout.stand[rng.integers(len(layout.stand))])), rng.uniform(0.04, 0.12)
            roomy = layout.clear(*c[:, None])[0] > 2 * ROBOT_R + r + 0.12       # there is a way around it
            if roomy and min(np.hypot(*(c - start)), np.hypot(*(c - self.target[i]))) > r + START_GAP:
                self.obst[i, WALL_SLOTS + FURNITURE + k], self.obst_r[i, WALL_SLOTS + FURNITURE + k] = c, r
        self.mapped[i] = np.arange(self.k) < WALL_SLOTS + FURNITURE
        self.nodes[i], self.leg[i] = self.target[i], 2
        self._unsure(i)

    def _try(self, i, kind):
        rng = self.rng
        half = np.array([rng.uniform(1.5, 2.3), rng.uniform(1.0, 1.7)])
        wall_x, width = rng.uniform(-0.3, 0.3), rng.uniform(0.7, 0.95)
        door = np.array([wall_x, rng.uniform(-1, 1) * (half[1] - width / 2 - 0.15)])
        side = rng.choice([-1.0, 1.0])

        def spot(s):
            depth = half[0] - s * wall_x
            return np.array([wall_x + s * rng.uniform(0.4, depth - 0.4), rng.uniform(-1, 1) * (half[1] - 0.4)])

        start, goal = spot(side), spot(side if kind == "open" else -side)
        if np.hypot(*(goal - start)) < 1.0:
            return False
        before, behind = door + (side * DOOR_NODE, 0), door - (side * DOOR_NODE, 0)

        ys = np.arange(-half[1] + POST_R, half[1], POST_GAP)
        ys = np.append(ys[np.abs(ys - door[1]) > width / 2 + POST_R], door[1] + np.array([-1, 1]) * (width / 2 + POST_R))
        centres, radii = np.full((self.k, 2), FAR), np.full(self.k, POST_R)
        centres[:len(ys)] = np.stack([np.full(len(ys), wall_x), ys], axis=1)

        def fits(c, r):
            return (np.hypot(*(c - start)) > r + START_GAP and np.hypot(*(c - goal)) > r + START_GAP
                    and np.hypot(*(c - door)) > r + DOOR_FREE)

        for j in range(rng.integers(0, FURNITURE + 1)):
            c, r = rng.uniform(-1, 1, 2) * half, rng.uniform(0.04, 0.25)
            if fits(c, r):
                centres[WALL_SLOTS + j], radii[WALL_SLOTS + j] = c, r
        if kind == "new":
            a, b = max(((start, before), (behind, goal)), key=lambda ab: np.hypot(*(ab[1] - ab[0])))
            across = np.array([a[1] - b[1], b[0] - a[0]]) / max(np.hypot(*(b - a)), 1e-6)
            c, r = a + rng.uniform(0.35, 0.65) * (b - a) + across * rng.uniform(-0.08, 0.08), rng.uniform(0.05, 0.12)
            if not fits(c, r):
                return False
            centres[WALL_SLOTS + FURNITURE], radii[WALL_SLOTS + FURNITURE] = c, r
            c, r = rng.uniform(-1, 1, 2) * half, rng.uniform(0.05, 0.12)
            if rng.random() < 0.5 and fits(c, r):
                centres[-1], radii[-1] = c, r
        if not passable(half, centres, radii, start, goal):
            return False
        self.half[i], self.obst[i], self.obst_r[i] = half, centres, radii
        self.mapped[i] = np.arange(self.k) < WALL_SLOTS + FURNITURE
        self.target[i], self.target_r[i], self.target_h[i] = goal, 0.0, 0.0
        self.nodes[i] = (goal, goal, goal) if kind == "open" else (before, behind, goal)
        self.leg[i] = 2 if kind == "open" else 0
        self.pose[i] = (*start, rng.uniform(-np.pi, np.pi))
        return True

    def there(self):
        return np.hypot(*(self.target - self.pose[:, :2]).T) < THERE_M

    # --- where the robot believes to be ---

    def localize(self):
        """One decision later: the position drifts with the way walked, the heading with
        time. Without an IMU the heading comes from the commanded turns and is pulled
        back by what the map recognizes."""
        moved = self.pose - self.last
        turned = (moved[:, 2] + np.pi) % (2 * np.pi) - np.pi
        self.err[:, :2] += self.err_scale * moved[:, :2] + self.rng.normal(0, 0.002, (self.n, 2))
        self.err[:, 2] += np.where(self.imu_ok, self.err_turn * C.DT,
                                   self.err_yaw * turned - self.err[:, 2] * C.DT / MAP_PULL_S)
        self.last = self.pose.copy()

    def believed(self):
        return self.pose + self.err

    def believed_there(self):
        return np.hypot(*(self.target - self.believed()[:, :2]).T) <= ARRIVE_M

    # --- the report, for training (evaluate.py plans on a real grid instead) ---

    def detect(self):
        """map/route in the shape of a detection: (new report, bearing, distance, distance known, box height)."""
        self.localize()
        self._next_node()
        self.count = (self.count + 1) % REPORT_EVERY
        x, y, yaw = self.believed().T
        node = self.nodes[np.arange(self.n), self.leg]
        f = np.flatnonzero(self.flat & (self.count == 0))
        if len(f):
            node = node.copy()
            node[f] = np.stack(flats.way_point(self.fields[f], x[f], y[f], self.look[f]), axis=1)
            close = np.hypot(*(self.target[f] - node[f]).T) < 0.15
            node[f] = np.where(close[:, None], self.target[f], node[f])
        dx, dy = node[:, 0] - x, node[:, 1] - y
        bearing = np.arctan2(dy, dx) - yaw + self.rng.normal(0, 0.05, self.n)
        dist = np.minimum(np.hypot(dx, dy), self.look)
        return (self.count == 0, (bearing + np.pi) % (2 * np.pi) - np.pi, dist, np.ones(self.n, bool), np.zeros(self.n))

    def _next_node(self):
        xy = self.pose[:, :2]
        node = self.nodes[np.arange(self.n), self.leg]
        self.leg = np.where((np.hypot(*(node - xy).T) < 0.2) & (self.leg < 2), self.leg + 1, self.leg)

    def way_left(self):
        """Along the nodes to the goal, m."""
        if self.flat.all():
            return self.flat_way()
        node = self.nodes[np.arange(self.n), self.leg]
        a, b, goal = self.nodes.transpose(1, 0, 2)
        rest = np.where(self.leg == 0, np.hypot(*(b - a).T), 0.0) + np.where(self.leg < 2, np.hypot(*(goal - b).T), 0.0)
        left = np.hypot(*(node - self.pose[:, :2]).T) + rest
        return np.where(self.flat, self.flat_way(), left) if self.flat.any() else left


def passable(half, centres, radii, start, goal, margin=0.04):
    """Is there a way for the robot's whole width from start to goal?"""
    nx, ny = np.ceil(2 * half / CELL_M).astype(int)
    x = (np.arange(nx) + 0.5) * CELL_M - half[0]
    y = (np.arange(ny) + 0.5) * CELL_M - half[1]
    room = ROBOT_R + margin
    d = np.hypot(x[:, None, None] - centres[:, 0], y[None, :, None] - centres[:, 1]) - radii
    free = (d.min(axis=2) > room) & (np.abs(x)[:, None] < half[0] - room) & (np.abs(y) < half[1] - room)

    def cell(p):
        return tuple(np.clip(((p + half) / CELL_M).astype(int), 0, (nx - 1, ny - 1)))

    reached = np.zeros((nx, ny), bool)
    reached[cell(start)] = True
    while not reached[cell(goal)]:
        grown = reached.copy()
        grown[1:] |= reached[:-1]
        grown[:-1] |= reached[1:]
        grown[:, 1:] |= reached[:, :-1]
        grown[:, :-1] |= reached[:, 1:]
        grown &= free | reached
        if (grown == reached).all():
            return False
        reached = grown
    return True
