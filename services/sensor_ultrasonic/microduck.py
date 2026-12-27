"""The Microduck's 8x8 depth sensor (tofd) in place of the ultrasonic sensor; distance.py does the math."""
import time

from services.common.microduck import UP_POLICIES, robot_link, tof_link
from services.common.presence import Absent

from .distance import ahead_cm, grid

FRESH_S = 0.3
GRID_EVERY_S = 0.3


class DuckDepth:

    def __init__(self, state, depth, mono=time.monotonic):
        self.state, self.depth = state, depth       # Latest robot.state and depth frame
        self._mono = mono
        self._frame = None                # read already
        self._grid_at = None

    @classmethod
    def connect(cls, duck_cfg):
        def log(text):
            print("sensor-ultrasonic: " + text, flush=True)
        robot, state = robot_link(duck_cfg, "picrawler-ultrasonic", log=log)
        tof, depth = tof_link(duck_cfg, log=log)
        robot.start()
        tof.start()
        return cls(state, depth)

    def read(self):
        """(cm ahead or None, all zones or None); each frame counts once."""
        state, frame = self.state.get(FRESH_S), self.depth.get(FRESH_S)
        if state is None or frame is None:
            raise Absent("no depth frames from tofd" if state is not None else "no state from robotd")
        if frame is self._frame:
            return None, None
        self._frame = frame
        zones = None
        if self._grid_at is None or self._mono() - self._grid_at >= GRID_EVERY_S:
            zones = grid(frame)
            if zones is not None:
                self._grid_at = self._mono()
        # sitting or getting up, its height is unknown and the floor would look like a wall
        return (ahead_cm(frame, state) if state.get("policy") in UP_POLICIES else None), zones
