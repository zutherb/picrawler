"""Battery voltage of the servo board, smoothed, with charge estimate and levels.

Robot HAT: ADC channel A4 through a 20k/10k divider, V = A4 / 4095 * 3.3 V * 3
(SunFounder docs). A4 is read directly because robot_hat's
get_battery_voltage() is broken in some versions.
Fusion HAT+: its driver is a power_supply device,
/sys/class/power_supply/fusion-hat/voltage_now in microvolts.

The PiCrawler runs on two Li-ion cells in series (2S, 6.0-8.4 V). Walking
makes the voltage sag, so readings are smoothed and a level only changes
after it held for a while.
"""
import collections
import os
import statistics

# A resting pack this far from the smoothed voltage was taken off (or put on) the charger: forget the old readings.
# Without that it showed 70 % at a real 30 % and walked off at full speed (2027-01-02).
JUMP_V = 0.2

# 2S Li-ion, resting voltage -> charge (rough, per cell 3.2-4.2 V)
CURVE = ((8.40, 100), (8.10, 90), (7.90, 80), (7.70, 65), (7.55, 50), (7.45, 40),
         (7.35, 30), (7.25, 20), (7.10, 10), (6.90, 5), (6.40, 0))


def percent(volts):
    return round(charge(volts))


def charge(volts):
    """Resting voltage -> charge in percent, not rounded."""
    if volts >= CURVE[0][0]:
        return 100.0
    for (v_hi, p_hi), (v_lo, p_lo) in zip(CURVE, CURVE[1:]):
        if volts >= v_lo:
            return p_lo + (p_hi - p_lo) * (volts - v_lo) / (v_hi - v_lo)
    return 0.0


class RuntimeEstimator:
    """Learns how fast the charge drops standing and walking, and how long it lasts.

    The voltage sags while the servos work, so only resting readings count
    (idle for rest_after_s). Every every_s the resting charge of the last
    window_s is fitted with a line: its slope is the drain in %/min, with the
    share of that time spent moving (duty). A mostly still window teaches the
    standing drain; a busy one the walking drain (what is left after the
    standing part, per moving minute). Both are smoothed (gain) and kept
    (to_dict / from_dict) so the next run starts with them. minutes_left
    counts down to the critical level.

    A pack just taken off the charger falls by 0.5 V within minutes without
    being used. Counted as drain that gave 10 %/min, and missions were refused
    at 47 % (2027-01-02): nothing is learned while charging and for settle_s
    after, and values learned before that (no METHOD in the file) are dropped."""

    METHOD = 2

    def __init__(self, critical_v=7.0, rest_after_s=5.0, window_s=600.0, every_s=120.0, min_span_s=300.0,
                 gain=0.3, min_points=8, settle_s=300.0):
        self.settle_s = settle_s
        self._charged_at = None
        self.reserve = charge(critical_v)
        self.rest_after_s, self.window_s, self.every_s = rest_after_s, window_s, every_s
        self.min_span_s, self.gain, self.min_points = min_span_s, gain, min_points
        self.standing = None              # %/min
        self.walking = None               # %/min while moving
        self.windows = 0                  # windows learned from
        self.changed = False              # learned something since the last to_dict()
        self._rest = collections.deque()  # (t, charge %)
        self._moved = collections.deque() # (t, seconds moving since the last feed)
        self._last = None                 # (t, moving)
        self._still_since = None
        self._judged = None
        self._charge = None

    def feed(self, volts, moving, now, charging=False):
        """A smoothed voltage, whether the legs move, a monotonic time, whether it is on the charger."""
        if charging:
            self._charged_at = now
        settling = self._charged_at is not None and now - self._charged_at < self.settle_s
        if settling:
            self._rest.clear()
        if self._last is not None:
            dt = min(5.0, max(0.0, now - self._last[0]))
            self._moved.append((now, dt if self._last[1] else 0.0))
        self._last = (now, moving)
        if moving:
            self._still_since = None
        elif self._still_since is None:
            self._still_since = now
        while self._moved and now - self._moved[0][0] > self.window_s:
            self._moved.popleft()
        if volts is None:
            return
        if not moving and now - self._still_since >= self.rest_after_s:
            self._charge = charge(volts)
            if not settling:
                self._rest.append((now, self._charge))
        while self._rest and now - self._rest[0][0] > self.window_s:
            self._rest.popleft()
        if self._judged is None:
            self._judged = now
        if now - self._judged >= self.every_s:
            self._judged = now
            self._learn(now)

    def _learn(self, now):
        points = list(self._rest)
        if len(points) < self.min_points or points[-1][0] - points[0][0] < self.min_span_s:
            return
        n = len(points)
        mt = sum(t for t, _ in points) / n
        mc = sum(c for _, c in points) / n
        var = sum((t - mt) ** 2 for t, _ in points)
        drain = -60.0 * sum((t - mt) * (c - mc) for t, c in points) / var
        if drain < -0.2:                  # charging: start over
            self._rest.clear()
            return
        drain = max(0.0, drain)
        span = now - points[0][0]
        duty = min(1.0, sum(dt for t, dt in self._moved if t >= points[0][0]) / span)
        if duty < 0.1:
            self.standing = drain if self.standing is None else self.standing + self.gain * (drain - self.standing)
        elif duty > 0.3 and self.standing is not None:
            walk = max(self.standing, (drain - (1 - duty) * self.standing) / duty)
            self.walking = walk if self.walking is None else self.walking + self.gain * (walk - self.walking)
        else:
            return
        self.windows += 1
        self.changed = True

    def state(self):
        """{"drain_pct_min": {...}, "minutes_left": {...}} for what is known, else {}."""
        out = {}
        rates = {k: v for k, v in (("standing", self.standing), ("walking", self.walking)) if v is not None}
        if rates:
            out["drain_pct_min"] = {k: round(v, 3) for k, v in rates.items()}
            if self._charge is not None:
                left = max(0.0, self._charge - self.reserve)
                out["minutes_left"] = {k: (round(left / v) if v > 1e-3 else None) for k, v in rates.items()}
        return out

    def to_dict(self):
        self.changed = False
        return {"standing": self.standing, "walking": self.walking, "windows": self.windows, "method": self.METHOD}

    def from_dict(self, data):
        if data.get("method") != self.METHOD:
            return
        for key in ("standing", "walking"):
            v = data.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v < 20:
                setattr(self, key, float(v))
        if isinstance(data.get("windows"), int):
            self.windows = data["windows"]


def adc_to_volts(raw):
    return raw / 4095 * 3.3 * 3


class BatteryMonitor:
    """Feed readings; tells the smoothed voltage, charge and level.

    level: "ok", "low" (warn) or "critical" (sit down). A level must hold
    for `hold_s` before it changes, so a sag while walking does not count.
    load_v: what the walking servos pull the pack down by. It is added back for
    charge and level while the legs move, else a half full pack counted as
    empty after a minute of walking (49 -> 17 %, 2027-01-02).
    """

    def __init__(self, low_v=7.3, critical_v=7.0, hold_s=20.0, window=12, present_min_v=3.0, absent_s=30.0,
                 load_v=0.0):
        self.load_v = load_v
        self.low_v = low_v
        # readings below present_min_v for this long = battery gone; shorter
        # dips (the HAT browning out under servo load, an I2C glitch) keep the last state
        self.absent_s = absent_s
        self.critical_v = critical_v
        self.hold_s = hold_s
        self.present_min_v = present_min_v
        self._readings = collections.deque(maxlen=window)
        self._rested = collections.deque(maxlen=window)     # the same without the load
        self.level = "ok"
        self._candidate = None      # (level, since)
        self._absent_since = None

    def feed(self, volts, now, resting=False):
        """Returns the new level when it changed, else None. resting: no servo moves, so the voltage is the pack's own."""
        if volts is None or volts < self.present_min_v:
            # no battery on A4 (empty, switched off, or powered by USB only)
            if self._absent_since is None:
                self._absent_since = now
            if now - self._absent_since >= self.absent_s:
                self._readings.clear()
                self._rested.clear()
                self._candidate = None
            return None
        self._absent_since = None
        self._readings.append(volts)
        self._rested.append(volts if resting else volts + self.load_v)
        last = list(self._readings)[-3:]
        if resting and len(last) == 3 and max(last) - min(last) < JUMP_V and (
                all(v < self.voltage - JUMP_V for v in last) or all(v > self.voltage + JUMP_V for v in last)):
            self._readings = collections.deque(last, maxlen=self._readings.maxlen)
            self._rested = collections.deque(last, maxlen=self._rested.maxlen)
        raw_level = self._raw_level(self.rested)
        if raw_level == self.level:
            self._candidate = None
            return None
        if self._candidate is None or self._candidate[0] != raw_level:
            self._candidate = (raw_level, now)
            return None
        if now - self._candidate[1] >= self.hold_s:
            self.level, self._candidate = raw_level, None
            return self.level
        return None

    def _raw_level(self, volts):
        if volts < self.critical_v:
            return "critical"
        # a little hysteresis on the way back up
        if volts < self.low_v or (self.level != "ok" and volts < self.low_v + 0.1):
            return "low"
        return "ok"

    @property
    def voltage(self):
        return round(statistics.median(self._readings), 2) if self._readings else None

    @property
    def rested(self):
        """The voltage the pack would have without the walking servos."""
        return round(statistics.median(self._rested), 2) if self._rested else None

    def state(self):
        v = self.voltage
        if v is None:
            return {"present": False}
        return {"present": True, "voltage": v, "percent": percent(self.rested), "level": self.level}


class SagGuard:
    """Eases the walk while the pack gives way under load, before the Pi loses its 5 V.

    Fed about once a second with the raw voltage while the legs move. ease is the share of speed and turn rate the
    walker may use: EASED (a quarter less current in the simulation) from ease_v on, 1 again once the voltage stayed
    RECOVER_V above it for recover_s. feed() returns "eased", "stop" (below stop_v: sit down) or None.
    2027-01-02 the robot went off after 28 s at 6.58 to 7.05 V, with the level still "ok" from the charger.
    """

    EASED, RECOVER_V = 0.5, 0.25

    def __init__(self, ease_v=7.0, stop_v=6.6, recover_s=15.0):
        self.ease_v, self.stop_v, self.recover_s = ease_v, stop_v, recover_s
        self.ease = 1.0
        self._last = collections.deque(maxlen=3)
        self._good_since = None

    def feed(self, volts, moving, now):
        if not moving or volts is None or volts < 3.0:      # no battery, or a failed reading
            self._last.clear()
            return self._recover(moving is False, now)
        self._last.append(volts)
        level = statistics.median(self._last)
        if len(self._last) == 3 and level < self.stop_v:
            self._last.clear()
            self._eased()
            return "stop"
        if len(self._last) >= 2 and max(list(self._last)[-2:]) < self.ease_v:
            return self._eased()
        return self._recover(level > self.ease_v + self.RECOVER_V, now)

    def under_voltage(self):
        """The Pi itself saw its 5 V dip."""
        return self._eased()

    def _eased(self):
        self._good_since = None
        before, self.ease = self.ease, self.EASED
        return "eased" if before == 1.0 else None

    def _recover(self, good, now):
        if not good or self.ease == 1.0:
            self._good_since = None
        elif self._good_since is None:
            self._good_since = now
        elif now - self._good_since >= self.recover_s:
            self.ease = 1.0
        return None


class HatBattery:
    def __init__(self, channel="A4"):
        from robot_hat import ADC
        self._adc = ADC(channel)

    def read(self):
        return adc_to_volts(self._adc.read())


class FusionBattery:
    def __init__(self, path="/sys/class/power_supply/fusion-hat/voltage_now"):
        self.path = path

    def charging(self):
        """On the charger, full or not; False when the driver does not say."""
        try:
            with open(os.path.join(os.path.dirname(self.path), "status")) as f:
                return f.read().strip().lower() in ("charging", "full", "not charging")
        except OSError:
            return False

    def read(self):
        with open(self.path) as f:
            value = float(f.read().strip())
        # microvolts by the power_supply convention; millivolts in early drivers
        return value / 1e6 if value > 100000 else value / 1000


def make_battery(board, channel="A4"):
    from picrawler.board import FUSION_HAT
    return FusionBattery() if board == FUSION_HAT else HatBattery(channel)


class FakeBattery:
    """Slowly discharging pack for --fake runs."""

    def __init__(self, clock):
        self._clock = clock
        self._t0 = clock()

    def read(self):
        return max(6.5, 8.2 - (self._clock() - self._t0) / 600)
