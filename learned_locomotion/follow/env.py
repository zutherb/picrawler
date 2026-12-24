"""Fast training environment for following a person, on goto's (goto/env.py). It never "arrives"."""
import numpy as np

from learned_locomotion.follow.world import PersonRooms
from learned_locomotion.goto.env import GotoSim

KEEP_M, CLOSE_M = 0.60, 0.35        # walk up to the first, back off from the second


class FollowSim(GotoSim):

    world = PersonRooms
    episode_steps = 450             # 90 s
    near_m, near_cost, touch_cost = 0.20, 0.5, 2.5      # keeps well off the furniture: people pull it past

    def __init__(self, n=256, *args, **kwargs):
        self.kept = np.zeros(n)
        super().__init__(n, *args, **kwargs)

    def _start(self, mask):
        self.kept[mask] = 0
        super()._start(mask)

    def _goal(self):
        r = self.rooms
        dist = r.to_target()[1]
        return r.target, np.maximum(dist - KEEP_M, 0.0) + 2.0 * np.maximum(CLOSE_M - dist, 0.0)

    def _claims(self):
        return np.zeros(self.n, bool)

    def _bonus(self):
        bearing, dist = self.rooms.to_target()
        near = self.rooms.with_person()
        self.kept += near
        return 0.03 * near + 0.02 * (np.abs(bearing) < 0.35) - 0.1 * np.clip((CLOSE_M - dist) / CLOSE_M, 0, 1)

    def _success(self, claims, there, timeout):
        return timeout & (self.kept > 0.5 * self.steps)
