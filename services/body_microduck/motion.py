"""The Microduck's motion for our MotionExecutor: actions as frames sent to robotd.

robotd walks, balances and gets up by itself (50 Hz, its own policies). Here
an action is a generator of messages at TICK_S, so the executor's stop,
priorities and watchdog work as on the crawler: it checks for a stop between
frames. A twist expires in robotd after 0.5 s ([safety] deadman_ms), so the
duck also stops when this process hangs or dies.

Speeds: the walking policy ignores small commands. Measured with the duck's
own simulator (velstand policy v12, 2026-12-26; not on a real duck yet):

    forward   0.15 m/s from a stand: nothing; 0.25: walks; 0.30: 0.14 m/s real
    backward  0.30: nothing; 0.40: 0.08 m/s real
    turning   1.0 rad/s: 10 degrees, then back; 1.5: about 35 degrees/s real
"""
import dataclasses
import math
import time

from picrawler.executor import MotionExecutor, Priority
from services.body.drive import DRIVE, Drive

from .rpc import DuckError

TICK_S = 0.05
STATE_HZ = 20
STATE_STALE_S = 0.5
START_S = 0.6                 # a start from a stand needs more speed than walking on
UP_TIMEOUT_S = 15.0           # torque on, home pose, rise: 5 s in the simulator
SIT_TIMEOUT_S = 6.0
SIT_DOWN_S = 2.0              # "sitting" is true from the start of the way down
TOGGLE_AGAIN_S = 1.0
POSTURE_POLL_S = 0.2
MAX_COAST_SHARE = 0.3         # a single step ends before it is at speed
UP_POLICIES = ("walk", "stand")          # robot.state "policy" while it is on its feet and free
LOOK_S = 1.5
AHEAD = (0.5, 0.0, 0.1)       # a point in the trunk frame (m): x forward, y left, z up
LOOKS = {"look left": (0.35, 0.35, 0.1), "look right": (0.35, -0.35, 0.1),
         "look up": (0.5, 0.0, 0.35), "look down": (0.3, 0.0, -0.1)}
EMOTIONS = {"nod": "yes", "shake head": "no", "excited": "excited"}
EMOTION_S = 3.0
WALKS = {"forward": (1, 0), "backward": (-1, 0), "turn left": (0, 1), "turn right": (0, -1)}
ACTIONS = ("stand", "sit", *WALKS, *LOOKS, *EMOTIONS)


@dataclasses.dataclass(frozen=True)
class Speeds:
    """Commands to robotd (m/s, rad/s), and what a step of our actions means."""
    forward: float = 0.30
    forward_start: float = 0.25           # slowest start from a stand
    forward_min: float = 0.15             # slowest walking on
    backward: float = 0.45
    backward_min: float = 0.40
    turn: float = 1.8
    turn_min: float = 1.5                 # on the spot; while walking any rate works
    step_cm: float = 4.5                  # like a crawler step
    step_deg: float = 25.0                # like a crawler turning step (services/agent/missions.py)
    coast_cm: float = 3.5                 # it walks on this far after a stop
    coast_deg: float = 4.0

    def twist(self, vx, wz, walking=True):
        """Shares of the full speed (-1..1) -> (vx, vyaw) the gait really follows."""
        if abs(vx) < 0.05:
            vx = 0.0
        if abs(wz) < 0.05:
            wz = 0.0
        if vx > 0:
            speed = max(self.forward * vx, self.forward_min if walking else self.forward_start)
        elif vx < 0:
            speed = -max(self.backward * -vx, self.backward_min)
        else:
            speed = 0.0
        turn = self.turn * wz
        if turn and not speed:
            turn = math.copysign(max(abs(turn), self.turn_min), turn)
        return speed, turn


@dataclasses.dataclass(frozen=True)
class Send:
    """One frame: a notification for robotd; none just waits a tick."""
    method: str = None
    params: dict = None


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Duck:
    """What the MotionExecutor needs of a robot, and of a walker (services/body/walker.py)."""

    def __init__(self, link, state, speeds=Speeds(), client="picrawler", mono=time.monotonic, sleep=time.sleep):
        self.link = link                  # DuckLink to robotd
        self._state = state               # Latest robot.state
        self.speeds = speeds
        self.client = client
        self._mono = mono
        self._sleep = sleep
        self.drive = Drive(mono)
        self.sensors = None               # robotd reads the duck's sensors itself
        self.gait = "duck"                # not a gait of ours: the crawler's policies must not drive

    # --- what stands in the way ---

    def not_ready(self):
        """Why the duck must not be moved now, or None."""
        state = self._state.get(STATE_STALE_S)
        if state is None:
            return "the duck's motion daemon does not answer"
        safety, move = state.get("safety") or {}, state.get("move") or {}
        if safety.get("fallen"):
            return "the duck fell over"
        if safety.get("picked_up"):
            return "the duck is being held"
        if state.get("autonomous"):
            return "the duck is moving on its own (robotctl autonomous off)"
        if state.get("soccer") or state.get("follow"):
            return "the duck is busy with its own game"
        source = move.get("source")
        if source not in (None, self.client) and "deadman" not in (move.get("limited_by") or ()):
            return "%s is driving the duck" % source
        return None

    def _now(self):
        reason = self.not_ready()
        if reason is not None:
            raise DuckError(reason)
        return self._state.get(math.inf)

    # --- the executor's side ---

    @property
    def step_list(self):
        return {"sit": self._sit()}

    def do_step(self, frame, speed=None):
        if frame.method is not None:
            self.link.notify(frame.method, frame.params)
        self._sleep(TICK_S)

    def halt(self):
        """Zero the speed at once, whoever set it; never raises."""
        try:
            self.link.cast("robot.stop")
            state = self._state.get(STATE_STALE_S)
            if state is not None and state.get("autonomous"):
                self.link.cast("robot.autonomous", {"active": False})    # it would walk on by itself
        except DuckError as e:
            print("body: could not stop the duck: %s" % e, flush=True)

    # --- the walker's side ---

    def select(self, gait):
        return None if gait == self.gait else "the duck walks with its own policies"

    def state(self):
        return {"gait": self.gait, "gaits": [self.gait], "actions": sorted(WALKS), "error": None, "model": "robotd"}

    def handles(self, name):
        return name in ACTIONS or name == DRIVE

    def frames(self, cmd):
        """The frames of one command."""
        if cmd.name == "sit":
            yield from self._sit()
            return
        self._now()
        yield from self._up()
        if cmd.name in LOOKS:
            yield from self._look(LOOKS[cmd.name])
        elif cmd.name in EMOTIONS:
            self.link.intent("robot.do", {"skill": EMOTIONS[cmd.name]})
            yield from self._wait(EMOTION_S)
        elif cmd.name != "stand":
            try:
                yield from self._driven() if cmd.name == DRIVE else self._walk(cmd)
            finally:                      # also when stopped: the executor drops the generator
                self.halt()

    def _wait(self, seconds):
        until = self._mono() + seconds
        while self._mono() < until:
            yield Send()

    def _until(self, done, timeout_s, what):
        until = self._mono() + timeout_s
        while not done():
            if self._mono() > until:
                raise DuckError("the duck did not %s" % what)
            yield from self._wait(POSTURE_POLL_S)

    def _posture(self):
        return self.link.request("robot.policies") or {}

    def _is_up(self):
        return self._now().get("policy") in UP_POLICIES

    def _up(self):
        """On its feet with the policy driving. Sitting and standing up is one toggle, so ask first."""
        if self._is_up():
            return
        self.link.intent("robot.enable", {"on": True})
        # torque on, home pose; found seated, it goes to its seat (or rises by itself)
        yield from self._until(lambda: self._posture().get("homed", True), UP_TIMEOUT_S, "reach its home pose")
        asked = None

        def risen():
            nonlocal asked
            if self._is_up():
                return True
            # accepted but dropped while it is still sitting down: "sitting" stays true, ask again
            if self._posture().get("sitting") and (asked is None or self._mono() - asked > TOGGLE_AGAIN_S):
                asked = self._mono()
                self.link.intent("robot.do", {"skill": "sit_toggle"})
            return False

        yield from self._until(risen, UP_TIMEOUT_S, "stand up")

    def _sit(self):
        """Only from its feet: limp or down it is sat already, or cannot."""
        self.halt()
        state = self._state.get(STATE_STALE_S)
        if state is None or state.get("policy") not in UP_POLICIES or self._posture().get("sitting"):
            return
        self.link.intent("robot.do", {"skill": "sit_toggle"})
        yield from self._until(lambda: self._posture().get("sitting"), SIT_TIMEOUT_S, "sit down")
        yield from self._wait(SIT_DOWN_S)

    def _look(self, point):
        for x, y, z in (point, AHEAD):
            self.link.request("robot.look", {"x": x, "y": y, "z": z})
            yield from self._wait(LOOK_S if (x, y, z) != AHEAD else 0.5)

    @staticmethod
    def _move(vx, vyaw):
        return Send("robot.move", {"vx": round(vx, 3), "vy": 0.0, "vyaw": round(vyaw, 3)})

    def _odometry(self):
        odom = self._now()["odom"]
        return odom["position"][0], odom["position"][1], odom["yaw"]

    def _walk(self, cmd):
        """Walk or turn `steps` steps by the duck's own odometry."""
        ahead, left = WALKS[cmd.name]
        share = max(0.0, min(1.0, cmd.speed / 100.0))
        x0, y0, yaw = self._odometry()
        cos, sin = math.cos(yaw), math.sin(yaw)
        turned = 0.0
        goal = cmd.steps * (self.speeds.step_cm / 100.0 if ahead else math.radians(self.speeds.step_deg))
        coast = self.speeds.coast_cm / 100.0 if ahead else math.radians(self.speeds.coast_deg)
        stop_at = goal - min(coast, goal * MAX_COAST_SHARE)
        start = self._mono()
        give_up = start + 4.0 + goal / (0.05 if ahead else math.radians(12.0))       # a third of the real speed
        last = yaw
        while True:
            x, y, yaw = self._odometry()
            turned += wrap(yaw - last)
            last = yaw
            done = ahead * ((x - x0) * cos + (y - y0) * sin) if ahead else left * turned
            if done >= stop_at:
                return
            if self._mono() > give_up:
                raise DuckError("the duck did not get there: %s" % (
                    "%.0f of %.0f cm" % (done * 100, goal * 100) if ahead
                    else "%.0f of %.0f degrees" % (math.degrees(done), math.degrees(goal))))
            yield self._move(*self.speeds.twist(ahead * share, left * share,
                                                walking=self._mono() - start > START_S))

    def _driven(self):
        since = None                      # when it began to walk forward
        for vx, wz in self.drive.commands():
            self._now()
            now = self._mono()
            since = (since if since is not None else now) if vx > 0 else None
            speed, turn = self.speeds.twist(vx, wz, walking=since is not None and now - since > START_S)
            full = self.speeds.forward if speed > 0 else self.speeds.backward
            self.drive.walked = (speed / full, turn / self.speeds.turn)
            yield self._move(speed, turn)


class DuckExecutor(MotionExecutor):
    """A stop reaches the duck at once, not with the next frame, and also while nothing of ours runs."""

    def __init__(self, duck, **kwargs):
        super().__init__(duck, walker=duck, **kwargs)
        self._duck = duck

    def stop(self, priority=Priority.SAFETY, sit=False, speed=40):
        super().stop(priority, sit=sit, speed=speed)
        self._duck.halt()
