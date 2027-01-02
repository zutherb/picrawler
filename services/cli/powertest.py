"""`picrawler test power`: what the vision card (Hailo or Coral) and the camera take, from the battery's current sensor.

The sensor only sees the whole robot, so three states are compared, several times in turn:
  rest    picrawler-vision stopped
  cpu     the same with two busy processor cores: how much more the battery gives per watt the Pi measures itself
  vision  picrawler-vision at work, kept awake by watching its stream
What is left of "vision" after taking off the processor's share is the card and the camera. The robot sits and does
not move. No servo moves here; the vision service is started again at the end, whatever happens.
"""
import contextlib
import subprocess
import sys
import threading
import time
import urllib.request

from . import batterylog

READING, MOTION, VISION = "sensor/current/reading", "state/motion", "sensor/vision/status"
UNIT = "picrawler-vision.service"
STREAM = "http://127.0.0.1:8081/stream.mjpg"
# 5 V converter of the Fusion HAT+, a Richtek RT6206AH: 94 % at 1 to 2 A (curve in DS6206A-03, for 12 V in)
CONVERTER = 0.94
SETTLE_S, VISION_WAIT_S = 6.0, 60.0
BURN = "while True: pass"
MIN_CPU_W = 0.3             # less difference than this says nothing about the Pi's share


class Refused(Exception):
    """The measurement would be worth nothing; the text says why."""


def mean(values):
    return sum(values) / len(values)


def card_watts(rest, cpu, vision):
    """(watts on the 5 V side, battery watts per Pi watt) of one round; each state is (battery W, Pi W)."""
    if cpu[1] - rest[1] < MIN_CPU_W:
        raise Refused("two busy cores made no difference to the Pi's own reading")
    share = (cpu[0] - rest[0]) / (cpu[1] - rest[1])
    return CONVERTER * (vision[0] - rest[0] - share * (vision[1] - rest[1])), share


def verdict(rounds, name):
    """Lines of the result; rounds: [{"rest": (battery W, Pi W), "cpu": ..., "vision": ...}]."""
    found = [card_watts(r["rest"], r["cpu"], r["vision"]) for r in rounds]
    watts = [w for w, _ in found]
    lines = ["whole robot, vision off   %5.2f W from the battery" % mean([r["rest"][0] for r in rounds]),
             "whole robot, vision on    %5.2f W" % mean([r["vision"][0] for r in rounds]),
             "%-25s %5.2f W at 5 V (rounds %.2f to %.2f)" % (name + " and camera", mean(watts), min(watts), max(watts))]
    if max(watts) - min(watts) > 0.5:
        lines.append("The rounds differ a lot: did something else start or move? Measure again.")
    lines.append("Working against resting: what the card takes while idle is in both and does not show here.")
    return lines


class Bench:
    """The robot's side; tests replace it."""

    def __init__(self, session):
        self.session, self._lock, self._readings = session, threading.Lock(), []
        session.handlers.append(self._on_message)

    def _on_message(self, suffix, payload, retain):
        if suffix == READING and not retain:
            with self._lock:
                self._readings.append(payload)

    def fact(self, suffix):
        return self.session.facts.get(suffix) or {}

    def sleep(self, seconds):
        time.sleep(seconds)

    def active(self):
        return subprocess.call(["systemctl", "is-active", "-q", UNIT]) == 0

    def service(self, verb):
        if subprocess.call(["sudo", "systemctl", verb, UNIT]) != 0:
            raise Refused("could not %s %s" % (verb, UNIT))

    def measure(self, seconds):
        """(battery W, Pi W) over some seconds."""
        with self._lock:
            del self._readings[:]
        pi, end = [], time.monotonic() + seconds
        while time.monotonic() < end:
            watts = batterylog.read_pmic()[0]
            if watts is not None:
                pi.append(watts)
            time.sleep(1.0)
        with self._lock:
            readings = list(self._readings)
        return check(readings, pi, self.fact(MOTION))

    @contextlib.contextmanager
    def busy_cores(self, n=2):
        burning = [subprocess.Popen([sys.executable, "-c", BURN]) for _ in range(n)]
        try:
            yield
        finally:
            for p in burning:
                p.kill()
                p.wait()

    @contextlib.contextmanager
    def watching(self):
        """A viewer of the stream: without one the networks rest while nothing moves."""
        done = threading.Event()

        def read():
            while not done.is_set():
                try:
                    with urllib.request.urlopen(STREAM, timeout=5) as stream:
                        while not done.is_set() and stream.read(16384):
                            pass
                except OSError:
                    done.wait(1.0)
        thread = threading.Thread(target=read, daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join(6.0)


def check(readings, pi, motion):
    if not readings:
        raise Refused("no readings of the battery current: picrawler current")
    if any(r.get("w") is None for r in readings):
        raise Refused("no battery voltage: connect the module's V+ or VBS pin (docs/wiring.md)")
    if mean([r["a"] for r in readings]) <= 0:
        raise Refused("the battery is being charged: unplug the charger")
    if not pi:
        raise Refused("the Pi's own power reading is missing (vcgencmd pmic_read_adc, Pi 5 only)")
    if motion.get("status") == "running":
        raise Refused("the robot moved: let it sit and keep the agent quiet")
    return mean([r["w"] for r in readings]), mean(pi)


def wait_for_vision(bench):
    waited = 0.0
    while waited < VISION_WAIT_S:
        status = bench.fact(VISION)
        if status.get("status") == "online" and not status.get("resting") and (status.get("inferences_hz") or 0) > 0:
            return status
        bench.sleep(1.0)
        waited += 1.0
    raise Refused("vision did not get to work within %d s: picrawler logs vision" % VISION_WAIT_S)


def run(bench, rounds=3, seconds=20.0, out=print):
    """Returns the rounds measured."""
    if not bench.active():
        raise Refused("%s does not run" % UNIT)
    out("The robot must sit, charger unplugged. Stop it with Ctrl+C. About %d minutes."
        % max(1, round(rounds * (3 * seconds + 3 * SETTLE_S + 15) / 60)))
    bench.measure(2.0)                      # refuses before anything is stopped
    done, name = [], "vision card"
    try:
        for i in range(rounds):
            r = {}
            bench.service("stop")
            bench.sleep(SETTLE_S)
            r["rest"] = bench.measure(seconds)
            with bench.busy_cores():
                bench.sleep(SETTLE_S)
                r["cpu"] = bench.measure(seconds)
            bench.service("start")
            with bench.watching():
                name = wait_for_vision(bench).get("accelerator") or name
                bench.sleep(SETTLE_S)
                r["vision"] = bench.measure(seconds)
            done.append(r)
            out("round %d: battery / Pi  " % (i + 1) + "  ".join("%s %.2f / %.2f W" % (k, *r[k]) for k in ("rest", "cpu", "vision")))
    finally:
        bench.service("start")              # no change when it runs
    out("")
    for line in verdict(done, name):
        out(line)
    return done
