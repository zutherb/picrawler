"""Takes the gyro's slow drift out of the map's heading with the compass.

Indoors the field's direction differs from place to place (steel, heating pipes) by far more than the
gyro drifts in minutes, so there is no one "north" to steer to. A reading is compared only with an
earlier one of this session from the same spot, facing the same way: what changed there is drift.
Only readings taken standing, while the servos' currents are steady, and that the IMU service trusts.
"""
import collections
import math
import statistics

WINDOW_S = 4.0                # readings averaged for one look at the compass
MIN_READINGS = 20
MAX_SPREAD_DEG = 4.0          # standard deviation within the window: something moves nearby
SAME_SPOT_CM = 40.0
SAME_WAY_DEG = 40.0
IGNORE_DEG = 3.0              # smaller differences are the compass's own noise
MAX_DEG = 30.0                # larger ones are not drift but a magnet, a moved chair, a wrong position
GAIN = 0.5
MAX_LOOKS = 80


def wrap180(deg):
    return (deg + 180.0) % 360.0 - 180.0


class Compass:

    def __init__(self):
        self.looks = []                       # {"x", "y", "h", "north"}: where north was in the map, seen from there
        self.rejected = 0
        self._window = collections.deque()    # (t, north in the map's frame)

    def feed(self, now, still, pose, mag):
        """pose (x, y, heading); mag: the IMU message's "mag". Returns degrees to add to the heading, or None."""
        heading = mag.get("heading_deg") if isinstance(mag, dict) and mag.get("trusted") is True else None
        if not still or not isinstance(heading, (int, float)):
            self._window.clear()
            return None
        x, y, h = pose
        self._window.append((now, h + heading))          # the compass counts clockwise from north
        if now - self._window[0][0] < WINDOW_S:
            return None
        values = [v for _, v in self._window]
        self._window.clear()
        off = [wrap180(v - values[0]) for v in values]
        if len(off) < MIN_READINGS or statistics.pstdev(off) > MAX_SPREAD_DEG:
            return None
        north = (values[0] + statistics.median(off)) % 360.0
        near = [k for k in self.looks if math.hypot(k["x"] - x, k["y"] - y) <= SAME_SPOT_CM
                and abs(wrap180(k["h"] - h)) <= SAME_WAY_DEG]
        if not near:
            if len(self.looks) < MAX_LOOKS:
                self.looks.append({"x": x, "y": y, "h": h, "north": north})
            return None
        then = min(near, key=lambda k: math.hypot(k["x"] - x, k["y"] - y) + abs(wrap180(k["h"] - h)))
        drift = wrap180(north - then["north"])
        if abs(drift) > MAX_DEG:
            self.rejected += 1
            return None
        return -GAIN * drift if abs(drift) > IGNORE_DEG else None

    def transform(self, f):
        """The map moved into another frame: f(x, y, heading)."""
        for k in self.looks:
            north = f(k["x"], k["y"], k["north"])[2]
            k["x"], k["y"], k["h"] = f(k["x"], k["y"], k["h"])
            k["north"] = north
        self._window.clear()
