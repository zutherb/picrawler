"""The camera's depth grid counts only while the ultrasonic sensor confirms it.

MiDaS guesses distances from a picture; on patterned or shiny floors it can see walls that are
not there, or miss real ones. The echo measures, but only straight ahead. So the two are compared
there all the time, and the depth columns (all bearings) reach the learned policies (services/agent)
and the map (services/mapper) only when they agreed lately:

- both see something: within TOLERANCE_CM or TOLERANCE, else a contradiction
- an echo from close by and no depth there, or the other way round: a contradiction
- both see nothing: says nothing about the depth
- no echo sensor: nothing can be checked, so no depth

The vision service pulls the depth's scale toward the echo (echo_anchor). Comparing that would be
comparing the echo with itself in part, so the check takes columns_unanchored, the camera alone.

Trust needs AGREE matches and no more than a quarter contradictions among the last LAST
comparisons, and ends TRUST_S after the last match. The policies are trained to go on without
depth. Straight ahead the echo itself is what the pilot sees (Tracker.heard).
"""
import collections
import math

ECHO_FRESH_S = 0.6
AHEAD_DEG = 13.0            # columns the +-7.5 degree echo can be compared with
NEAR_CM = 110.0             # farther away neither is good enough to contradict the other
TOLERANCE, TOLERANCE_CM = 0.25, 12.0
LAST, AGREE = 8, 3
TRUST_S = 30.0
RANGE_CM = 150.0            # farther away counts as free, as in the policies' training


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def along(bearing_deg, forward_cm):
    """The depth grid's distance straight ahead (as the picture gives it) -> the distance in the direction of its
    column, which is what the map and the learned policies work with. At 45 degrees that is 1.4 times as far."""
    return forward_cm / math.cos(math.radians(bearing_deg))


class DepthCheck:

    def __init__(self):
        self.echo_cm = self.echo_at = None      # None in echo_cm: the sensor hears nothing in range
        self.last = collections.deque(maxlen=LAST)
        self.match_at = None

    def heard(self, cm, now):
        self.echo_cm, self.echo_at = cm if _number(cm) else None, now

    def saw(self, payload, now):
        """The columns of sensor/vision/depth as bands of sensor/vision/floor, or None: not to be trusted."""
        columns = payload.get("columns")
        if payload.get("status") != "ok" or not isinstance(columns, list):
            return None
        columns = [c for c in columns if isinstance(c, dict) and _number(c.get("bearing_deg"))]
        alone = payload.get("columns_unanchored")
        if isinstance(alone, list):
            alone = [c for c in alone if isinstance(c, dict) and _number(c.get("bearing_deg"))]
        else:
            alone = columns
        verdict = self._compare(alone, now)
        if verdict is not None:
            self.last.append(verdict)
            if verdict:
                self.match_at = now
        if not self.trusted(now):
            return None
        bands = []
        for c in columns:
            cm = along(c["bearing_deg"], c["cm"]) if _number(c.get("cm")) else None
            bands.append(dict(c, cm=round(cm, 1) if cm is not None and cm <= RANGE_CM else None))
        return bands

    def trusted(self, now):
        return (self.echo_at is not None and now - self.echo_at <= ECHO_FRESH_S
                and self.match_at is not None and now - self.match_at <= TRUST_S
                and sum(self.last) >= AGREE and self.last.count(False) * 4 <= len(self.last))

    def _compare(self, columns, now):
        """True: they agree, False: they contradict each other, None: nothing to compare."""
        ahead = [c.get("cm") for c in columns if abs(c["bearing_deg"]) <= AHEAD_DEG]
        if not ahead or self.echo_at is None or now - self.echo_at > ECHO_FRESH_S:
            return None
        seen = [cm for cm in ahead if _number(cm)]
        echo = self.echo_cm
        if echo is not None and any(abs(cm - echo) <= max(TOLERANCE_CM, TOLERANCE * echo) for cm in seen):
            return True
        if echo is not None and echo <= NEAR_CM:
            return False
        # the echo is far: a thing beside its cone may stand in one column, not in all of them
        return False if len(seen) == len(ahead) and max(seen) <= NEAR_CM * (1 - TOLERANCE) else None
