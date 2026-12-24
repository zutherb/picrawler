"""Fast training environment for getting free again, on goto's (goto/env.py)."""
import numpy as np

from learned_locomotion.goto.env import GotoSim
from learned_locomotion.unstick.world import AWAY_M, StuckRooms


class UnstickSim(GotoSim):

    world = StuckRooms
    episode_steps = 200             # 40 s
    near_m, near_cost, touch_cost = 0.05, 0.05, 0.4

    def _claims(self):
        return self.rooms.there()

    def _facing(self):
        return np.zeros(self.n)

    def _potential(self):
        return np.maximum(AWAY_M + 0.1 - self.rooms.away(), 0.0)
