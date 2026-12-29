"""Fast training environment: many rooms at once, the walking robot replaced by
the response measured in PyBullet (calibrate.py). evaluate.py then walks the
result in PyBullet with the real gait policy."""
import numpy as np

from learned_locomotion import common
from learned_locomotion.goto import contract as C
from learned_locomotion.goto.world import COLUMNS, Rooms

SONAR_KEEP = 5              # median of the last readings, like the body's interlock


class GotoSim:
    """step(action) -> (obs, reward, done, info), rooms that are done start again."""

    world = Rooms
    episode_steps = 450         # 90 s
    imu_missing, sonar_missing, floor_missing = 0.25, 0.25, 0.25      # share of the robots without one
    near_m, near_cost, touch_cost = 0.08, 0.2, 1.0
    floor_lapse_s = None        # so often on average the floor columns stop or come back in the middle (depth_check.py)

    def __init__(self, n=256, seed=0, hard=None, randomize=True):
        self.n, self.rng, self.randomize = n, np.random.default_rng(seed), randomize
        self.rooms = self.world(n, self.rng, hard=hard)
        self.tracker = C.Tracker(n, COLUMNS)
        for name in ("vx_gain", "wz_gain", "wz_bias", "side", "v", "w"):
            setattr(self, name, np.zeros(n))
        self.steps = np.zeros(n, int)
        self.last = np.zeros((n, 2))
        self.sonar = np.full((n, SONAR_KEEP), 3.0)
        self.tick = 0
        self.before = np.zeros(n)
        self._start(np.ones(n, bool))

    def _start(self, mask):
        k, rng, r = int(mask.sum()), self.rng, 1.0 if self.randomize else 0.0
        self.vx_gain[mask] = C.VX_GAIN * (1 + r * rng.uniform(-0.2, 0.15, k))
        self.wz_gain[mask] = 1 + r * rng.uniform(-0.2, 0.2, k)
        self.wz_bias[mask] = r * rng.normal(0, 0.03, k)
        self.side[mask] = r * rng.uniform(-0.01, 0.025, k)
        self.rooms.imu_ok[mask] = rng.random(k) > self.imu_missing * r
        self.rooms.sonar_ok[mask] = rng.random(k) > self.sonar_missing * r
        self.rooms.floor_ok[mask] = rng.random(k) > self.floor_missing * r
        self.v[mask] = self.w[mask] = 0.0
        self.steps[mask] = 0
        self.last[mask] = 0.0
        self.sonar[mask] = 3.0
        self.tracker.reset(mask)
        self._sense(fresh=True)
        self.before = np.where(mask, self._potential(), self.before)

    def _goal(self):
        """(point to walk to next, way left to the target)."""
        r = self.rooms
        left = np.hypot(*(r.target - r.pose[:, :2]).T) - r.target_r
        return r.target, np.where(r.flat, r.flat_way() - r.target_r, left) if r.flat.any() else left

    def _claims(self):
        """Who says now that it has arrived."""
        seen, bearing, dist, dist_ok, _ = self.seen
        return C.arrived(seen, bearing, dist, dist_ok, self.sonar_m, self.rooms.sonar_ok)

    def _facing(self):
        """The target is in view, ahead."""
        return self.seen[0] & (np.abs(self.rooms.to_target()[0]) < 0.6)

    def _progress(self, before, after):
        """Reward for the way walked in one decision."""
        return 4.0 * np.clip(before - after, -0.1, 0.1) - 0.02

    def _bonus(self):
        return 0.01 * self._facing()

    def _success(self, claims, there, timeout):
        return claims & there

    def _potential(self):
        """Way still to go, the detour around an obstacle on the line included."""
        r = self.rooms
        a, (b, left) = r.pose[:, :2], self._goal()
        ab = b - a
        length = np.maximum(np.hypot(ab[:, 0], ab[:, 1]), 1e-6)
        rel = r.obst - a[:, None]
        along = np.clip((rel * ab[:, None]).sum(-1) / length[:, None], 0, length[:, None])
        across = np.hypot(*(rel - along[..., None] * (ab / length[:, None])[:, None]).transpose(2, 0, 1))
        need = np.maximum(r.obst_r + 0.18 - across, 0.0)
        need = np.where((along > 0) & (along < length[:, None]), need, 0.0)
        return left + 1.5 * need.max(axis=1)

    def _sense(self, fresh=False):
        """Read all sensors; fresh: a room was just entered, only refresh the newest floor columns."""
        r = self.rooms
        self.sonar = np.roll(self.sonar, 1, axis=1)
        self.sonar[:, 0] = r.sonar()
        self.sonar_m = np.median(self.sonar[:, :3], axis=1)
        if self.floor_lapse_s and not fresh:
            lapse = self.rng.random(self.n) < C.DT / self.floor_lapse_s
            r.floor_ok = np.where(lapse, self.rng.random(self.n) > self.floor_missing, r.floor_ok)
        self.seen = r.detect()
        self.tracker.saw(*self.seen)
        if fresh or self.tick % C.FLOOR_EVERY == 0:
            self.tracker.saw_floor(*r.floor(), new=not fresh)
        self.tracker.heard(self.sonar_m, r.sonar_ok)
        gyro = self.w + self.rng.normal(0, 0.03, self.n)
        self.gyro = np.where(r.imu_ok, gyro, 0.0)
        self.obs = self.tracker.observe(self.sonar_m, r.sonar_ok, self.gyro, r.imu_ok, r.floor_ok)

    def step(self, action):
        r, cmd = self.rooms, C.command(np.asarray(action, float))
        blind = np.where(r.sonar_ok, 1.0, common.BLIND_VX)
        free = np.where(r.sonar_ok, np.clip((self.sonar_m - common.STOP_DIST)
                                            / (common.SLOW_DIST - common.STOP_DIST), 0, 1), 1.0)
        vx = np.where(cmd[:, 0] > 0, np.minimum(cmd[:, 0], blind) * free, cmd[:, 0])
        touch = np.zeros(self.n, bool)
        for _ in range(4):
            dt = C.DT / 4
            k = dt / 0.2
            self.v += k * (vx * self.vx_gain - self.v)
            self.w += k * (C.yaw_rate(cmd[:, 1]) * self.wz_gain + self.wz_bias - self.w)
            old = r.pose.copy()
            yaw = r.pose[:, 2]
            slide = self.side * np.maximum(vx, 0)
            r.pose[:, 0] += dt * (self.v * np.cos(yaw) + slide * np.sin(yaw))
            r.pose[:, 1] += dt * (self.v * np.sin(yaw) - slide * np.cos(yaw))
            r.pose[:, 2] += dt * self.w
            clear = np.minimum(*r.clearance())
            bad = clear < 0
            touch |= bad
            was = r.pose.copy()
            r.pose[:, :2] = np.where((bad & (clear < self._clear_at(old)))[:, None], old[:, :2], was[:, :2])
        self.steps += 1
        self.tick += 1
        walked = np.stack([vx, cmd[:, 1]], axis=1)
        self.tracker.moved(walked, self.gyro, r.imu_ok)
        reached = self._potential() if r.moving else None       # before the target walks on
        r.advance(C.DT)
        self._sense()

        claims, there = self._claims(), r.there()
        after = self._potential()
        near = np.clip((self.near_m - np.minimum(*r.clearance())) / self.near_m, 0, 1)
        reward = (self._progress(self.before, after if reached is None else reached)
                  - self.near_cost * near - self.touch_cost * touch
                  - 0.01 * np.abs(cmd - self.last).sum(axis=1)
                  + self._bonus()
                  + claims * np.where(there, 5.0, -3.0))
        self.before, self.last = after, cmd
        timeout = self.steps >= self.episode_steps
        done = claims | timeout
        info = {"success": self._success(claims, there, timeout), "touch": touch, "timeout": timeout & ~claims, "steps": self.steps.copy(),
                "final_obs": self.obs.copy()}
        if done.any():
            for i in np.flatnonzero(done):
                r.reset(i)
            self._start(done)
        return self.obs, reward.astype(np.float32), done, info

    def _clear_at(self, pose):
        now, self.rooms.pose = self.rooms.pose, pose
        c = np.minimum(*self.rooms.clearance())
        self.rooms.pose = now
        return c
