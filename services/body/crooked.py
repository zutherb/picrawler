"""A leg that does not hold: the IMU sees the body standing crooked.

A weak servo lets its corner sink. Walking on like that loads the servo
further, and the camera takes the floor for obstacles (on the robot,
2027-01-02: 15 degrees, rooms full of things that were not there).
"""
import math

HOLD_S = 1.5                # a step over an edge or a push is over sooner
FRESH_S = 1.0
PREFIX = "standing crooked"             # the agent recognizes the refusal by it (services/agent/missions.py)
CORNER_SHARE = 0.4          # below this share of the larger angle it is a side, not a corner


def corner(roll, pitch):
    """What hangs: "front right", "rear left", ... or "front", "right" when the lean is along one axis."""
    larger = max(abs(roll), abs(pitch))
    along = "" if abs(pitch) < CORNER_SHARE * larger else "front" if pitch > 0 else "rear"
    side = "" if abs(roll) < CORNER_SHARE * larger else "right" if roll > 0 else "left"
    return (along + " " + side).strip()


class Crooked:
    """feed() the attitude; reason() says why not to walk now, or None. Without an IMU always None.

    max_deg: 0 = off (another robot may lean on purpose)."""

    def __init__(self, max_deg=0.0):
        self.max_deg = max_deg
        self._since = self._last = self._attitude = None

    def feed(self, payload, now):
        roll, pitch = (payload.get(k) if isinstance(payload, dict) else None for k in ("roll", "pitch"))
        if not self.max_deg or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in (roll, pitch)):
            return
        if self._last is not None and now - self._last > FRESH_S:
            self._since = None
        self._last = now
        if math.hypot(roll, pitch) < self.max_deg:
            self._since = None
        elif self._since is None:
            self._since = now
        self._attitude = (roll, pitch)

    def reason(self, now):
        if self._since is None or now - self._last > FRESH_S or self._last - self._since < HOLD_S:
            return None
        roll, pitch = self._attitude
        return "%s (%.0f degrees), %s is low" % (PREFIX, math.hypot(roll, pitch), corner(roll, pitch))
