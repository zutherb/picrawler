"""`picrawler test imu`: is the IMU alive, mounted the way the config says, and is its compass usable?

Works on sensor/imu/attitude from the broker, nothing is stopped and no servo moves: you tilt and turn the
robot by hand. The judges are pure functions (tests/test_cli.py). Axes as in services/sensor_imu/attitude.py:
pitch > 0 nose down, roll > 0 right side down, yaw > 0 to the left.
"""
import queue
import time

from . import logic

TOPIC, STATUS = "sensor/imu/attitude", "sensor/imu/status"
LEVEL_DEG = 5.0             # robot on a level floor
TILT_DEG, HOLD_S = 15.0, 0.7
TURN_DEG = 60.0
MIN_HZ, SILENT_S = 10.0, 2.0
WAIT_S = 30.0


def judge_rate(times):
    """times: arrival of every message (s)."""
    if len(times) < 2:
        return "bad", "no readings: is the IMU plugged in? picrawler logs imu"
    span = times[-1] - times[0]
    hz, gap = (len(times) - 1) / max(span, 1e-3), max(b - a for a, b in zip(times, times[1:]))
    if hz < MIN_HZ or gap > 0.5:
        return "warn", "%.0f readings/s, longest gap %.1f s: failed reads, see picrawler logs imu" % (hz, gap)
    return "ok", "%.0f readings/s" % hz


def judge_level(msgs):
    roll, pitch = (sum(m[k] for m in msgs) / len(msgs) for k in ("roll", "pitch"))
    text = "roll %+.1f, pitch %+.1f deg" % (roll, pitch)
    if max(abs(roll), abs(pitch)) > LEVEL_DEG:
        return "warn", text + ": not level, or roll_offset_deg / pitch_offset_deg are off"
    if all(m["roll"] == msgs[0]["roll"] and m.get("accel") == msgs[0].get("accel") for m in msgs):
        return "bad", text + ", the same value every time: it hangs, take its 3.3 V away for 10 s"
    return "ok", text


def judge_tilt(msg, axis, level=None):
    """axis "pitch": the nose was lowered, "roll": the right side. Both must read positive."""
    level = level or {"roll": 0.0, "pitch": 0.0}
    got = {k: msg[k] - level[k] for k in ("roll", "pitch")}
    other = "roll" if axis == "pitch" else "pitch"
    text = "roll %+.0f, pitch %+.0f deg" % (got["roll"], got["pitch"])
    if abs(got[axis]) < 1.5 * abs(got[other]):
        return "bad", text + ": %s should have moved, check mount_yaw_deg (it seems turned sideways)" % axis
    if got[axis] < 0:
        return "bad", text + ": wrong sign, check mount_yaw_deg (180 off?) and upside_down"
    return "ok", text


def judge_turn(deg):
    if deg > 0:
        return "ok", "%+.0f deg" % deg
    return "bad", "%+.0f deg: turning left has to count up, check upside_down" % deg


def judge_compass(mag):
    if not mag:
        return "warn", "no compass readings"
    text = "heading %.0f deg, field %.0f uT, dip %.0f deg" % (mag["heading_deg"], mag["field_ut"], mag["dip_deg"])
    if mag.get("trusted"):
        return "ok", text
    return "warn", text + ": not the earth's field (about 49 uT, 66 deg); a magnet nearby, or mag_offset_ut is off"


class Readings:
    """The attitude messages as they come in, from the MQTT thread."""

    def __init__(self, session):
        self.queue, self.status = queue.Queue(), None
        session.handlers.append(self._on_message)

    def _on_message(self, suffix, payload, retain):
        if suffix == STATUS and isinstance(payload, dict):
            self.status = payload
        elif suffix == TOPIC and not retain and isinstance(payload, dict) and "roll" in payload and "pitch" in payload:
            self.queue.put((time.monotonic(), payload))

    def collect(self, seconds):
        """[(time, message)] of the next seconds; old ones are dropped."""
        while not self.queue.empty():
            self.queue.get_nowait()
        out, until = [], time.monotonic() + seconds
        while time.monotonic() < until:
            try:
                out.append(self.queue.get(timeout=max(0.01, until - time.monotonic())))
            except queue.Empty:
                break
        return out

    def until(self, done, seconds=WAIT_S):
        """Feed done(time, message) until it returns something; None when nothing came of it."""
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            try:
                found = done(*self.queue.get(timeout=SILENT_S))
            except queue.Empty:
                return None
            if found is not None:
                return found
        return None


def held_tilt(level):
    """done() for Readings.until: the message once the robot was held tilted for HOLD_S."""
    since = [None]

    def done(t, msg):
        if max(abs(msg["roll"] - level["roll"]), abs(msg["pitch"] - level["pitch"])) < TILT_DEG:
            since[0] = None
        elif since[0] is None:
            since[0] = t
        elif t - since[0] >= HOLD_S:
            return msg
        return None
    return done


def turned():
    """done() for Readings.until: the degrees turned, counted over the jump at 180."""
    state = {"last": None, "sum": 0.0}

    def done(t, msg):
        if state["last"] is not None:
            state["sum"] += (msg["yaw"] - state["last"] + 180.0) % 360.0 - 180.0
        state["last"] = msg["yaw"]
        return state["sum"] if abs(state["sum"]) >= TURN_DEG else None
    return done


def run(session, out=print):
    """Returns True when nothing is bad."""
    readings, levels = Readings(session), []

    def report(name, verdict):
        levels.append(verdict[0])
        out("  %s  %-10s %s" % (logic.paint("%-4s" % verdict[0], verdict[0]), name, verdict[1]))

    out("The servos stay as they are; switch nothing on while you hold the robot. Ctrl+C ends the test.")
    out("\n1. Put the robot on a level floor and let go.")
    time.sleep(3.0)
    seen = readings.collect(3.0)
    report("readings", judge_rate([t for t, _ in seen]))
    if len(seen) < 2:
        status = (session.facts.latest.get(STATUS) or [None])[0] if hasattr(session.facts, "latest") else None
        out("  status: %s" % (readings.status or status or "nothing heard from the service"))
        return False
    msgs = [m for _, m in seen]
    report("level", judge_level(msgs))
    level = {k: sum(m[k] for m in msgs) / len(msgs) for k in ("roll", "pitch")}
    report("compass", judge_compass(msgs[-1].get("mag")))
    for number, text, axis in ((2, "Lower the NOSE (lift the rear) by about 30 degrees and hold it.", "pitch"),
                               (3, "Level again, then lower the RIGHT side by about 30 degrees and hold it.", "roll")):
        out("\n%d. %s" % (number, text))
        msg = readings.until(held_tilt(level))
        report("nose down" if axis == "pitch" else "right down",
               judge_tilt(msg, axis, level) if msg else ("bad", "no tilt seen within %d s" % WAIT_S))
        out("   Back to level.")
        readings.until(lambda t, m: True if max(abs(m[k] - level[k]) for k in level) < TILT_DEG / 2 else None)
    out("\n4. On the floor, turn the robot to the LEFT (seen from above) by a quarter turn.")
    deg = readings.until(turned())
    report("turn left", judge_turn(deg) if deg is not None else ("bad", "no turn seen within %d s" % WAIT_S))
    good = "bad" not in levels
    out("\n%s" % ("IMU fine." if good and "warn" not in levels else "IMU usable, see the warnings." if good else "IMU NOT right, see above."))
    return good
