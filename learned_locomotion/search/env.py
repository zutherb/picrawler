"""Fast training environment for searching, on route's (route/env.py): the way
through the door and new floor are rewarded, the policy sees neither the map nor the target's place."""
from learned_locomotion.route.env import RouteSim
from learned_locomotion.search.world import SearchRooms


class SearchSim(RouteSim):

    world = SearchRooms
    episode_steps = 700             # 140 s
    near_m, near_cost, touch_cost = 0.10, 0.2, 1.5

    def _claims(self):
        return self.rooms.there()

    def _progress(self, before, after):
        return super()._progress(before, after) + 0.08 * self.rooms.visit()
