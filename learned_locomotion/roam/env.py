"""Fast training environment for walking around, on goto's (goto/env.py): new floor is the reward."""
import numpy as np

from learned_locomotion.goto.env import GotoSim
from learned_locomotion.roam.world import RoamRooms


class RoamSim(GotoSim):

    world = RoamRooms
    episode_steps = 600             # 120 s
    near_m, near_cost, touch_cost = 0.10, 0.2, 1.5

    def _claims(self):
        return np.zeros(self.n, bool)

    def _potential(self):
        return np.zeros(self.n)

    def _progress(self, before, after):
        return 0.25 * self.rooms.visit()

    def _bonus(self):
        return 0.0

    def _success(self, claims, there, timeout):
        return timeout & (self.rooms.visited.sum(axis=(1, 2)) >= 30)
