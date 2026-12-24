"""Fast training environment for walking along a route, on goto's (goto/env.py)."""
import numpy as np

from learned_locomotion.goto.env import GotoSim
from learned_locomotion.route.world import Homes


class RouteSim(GotoSim):

    world = Homes
    episode_steps = 700             # 140 s
    near_m, near_cost, touch_cost = 0.10, 0.3, 1.5

    def _claims(self):
        return self.rooms.believed_there()

    def _facing(self):
        return np.zeros(self.n)     # a point of the map cannot be looked at

    def _goal(self):
        r = self.rooms
        return r.nodes[np.arange(self.n), r.leg], r.way_left()
