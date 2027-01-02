"""Policy gait: walking actions from the trained RL policy instead of SunFounder's frames.

The gait is chosen at run time by the retained config/gait topic
({"gait": "auto"}, "classic", "policy", "trot" or "climb"). With "policy", the actions in
ACTIONS are played by PolicyWalker: CPG trot plus the policy's foot offsets
(learned_locomotion/common.py), 50 Hz, half a gait cycle (0.6 s, each pair of legs
swings or pushes once) per step; the speed rises and falls gently at both ends; "trot"
is the same CPG without the network; "climb" walks the classic frames, slower and
closer to obstacles, over a low edge (adapter.py). "auto" is "policy", and the arbiter
adds the action "climb" when the stick keeps pushing at an edge; without a model
it is classic. Everything
else (stand, sit, wave, ...) stays classic. The MotionExecutor runs the
frames like any other action, so stop, priorities, the watchdog and the
obstacle interlock work unchanged.

"drive" is the open-ended walk of manual control or a policy above the gait (cmd/drive): speed
and turn rate come from Drive and may change at every control step; it ends
by itself when no update came for DRIVE_STALE_S.

Sensors are optional, each one on its own: the policy was trained with
any subset missing (observation ok flags). Missing ultrasonic caps forward
speed (common.BLIND_VX); with an IMU a straight walk holds its heading
(common.heading_hold).
"""
import itertools
import os
import threading
import time

import numpy as np

from learned_locomotion import common

from .drive import DRIVE, DRIVE_STALE_S, Drive, gait_vx, magnitude  # noqa: F401 (DRIVE_STALE_S: part of this module's contract)
from .drive import MOVES as ACTIONS

GAITS = ("auto", "classic", "policy", "trot", "climb")
LEARNED = ("auto", "policy")      # with the network
STEP_TICKS = int(round(0.5 / (common.GAIT_HZ * common.DT)))      # 31 control steps per step, about 4 cm like a classic one
SERVO_SPEED = 100           # robot_hat servo_move: one interpolation step, the loop sets the pace
REST = (0.0, 0.0)           # (vx, wz)
SETTLE_SPEED = 20           # into and out of the stance; at 60 the current peak is half as high again
IMU_STALE_S = 0.3
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                             "learned_locomotion", "policies", "gait_policy_int8.tflite")


def summary(name, walked):
    """What was asked of the legs and whether the 50 Hz were kept, to compare with a video."""
    at, vx, wz = np.array(walked).T
    step = np.diff(at) * 1000
    return "%s %.1f s: control step mean %.1f ms, p95 %.1f (%.0f wanted), vx mean %.2f, wz mean %.2f, |wz| %.2f" % (
        name, at[-1] - at[0], step.mean(), np.percentile(step, 95), common.DT * 1000, vx.mean(), wz.mean(),
        np.abs(wz).mean())


class TflitePolicy:
    """The int8 model on the CPU (ai_edge_litert, as in services/vision)."""

    def __init__(self, path):
        from ai_edge_litert.interpreter import Interpreter
        self.interpreter = Interpreter(model_path=path, num_threads=1)
        self.interpreter.allocate_tensors()
        self.inp = self.interpreter.get_input_details()[0]
        self.out = self.interpreter.get_output_details()[0]
        if tuple(self.inp["shape"]) != (1, common.OBS_DIM) or tuple(self.out["shape"]) != (1, common.ACT_DIM):
            raise ValueError("%s is %s -> %s, the contract is (1, %d) -> (1, %d)"
                             % (path, self.inp["shape"], self.out["shape"], common.OBS_DIM, common.ACT_DIM))

    def __call__(self, obs):
        scale, zero = self.inp["quantization"]
        self.interpreter.set_tensor(self.inp["index"], common.quantize(obs.reshape(1, -1), scale, zero))
        self.interpreter.invoke()
        scale, zero = self.out["quantization"]
        return common.dequantize(self.interpreter.get_tensor(self.out["index"]), scale, zero).reshape(-1)


class Sensors:
    """Latest IMU message and the body's ultrasonic median; thread-safe."""

    def __init__(self, ultrasonic_cm=lambda: None, mono=time.monotonic):
        self._ultrasonic_cm = ultrasonic_cm
        self._mono = mono
        self._lock = threading.Lock()
        self._imu = None

    def feed_imu(self, msg):
        imu, yaw = common.imu_from_message(msg) if isinstance(msg, dict) else (None, None)
        if imu is not None:
            with self._lock:
                self._imu = (self._mono(), imu, yaw)

    def imu(self):
        """((roll, pitch, gx, gy, gz), yaw) if fresh, else (None, None)."""
        with self._lock:
            entry = self._imu
        if entry is None or self._mono() - entry[0] > IMU_STALE_S:
            return None, None
        return entry[1], entry[2]

    def obstacle(self):
        cm = self._ultrasonic_cm()
        return None if cm is None else float(min(1.0, max(0.0, cm / 100.0 / common.OBSTACLE_RANGE_M)))


class PolicyWalker:
    """Frames for the walking actions while the gait is "auto", "policy" or "trot"."""

    def __init__(self, sensors, model_path=DEFAULT_MODEL, load=TflitePolicy, sleep=time.sleep,
                 clock=time.monotonic, log=print):
        self.sensors = sensors
        self.log = log
        self.model_path = model_path
        self._load = load
        self._sleep = sleep
        self._clock = clock
        self.drive = Drive(clock)
        self.ease = 1.0             # share of every command while the battery sags (battery.SagGuard)
        self.gait = "classic"
        self.policy = None
        self.error = None

    def select(self, gait):
        """Switch the gait; returns None or why the network is not possible."""
        if gait not in GAITS:
            return "unknown gait %r" % (gait,)
        if gait in LEARNED and self.policy is None:
            try:
                self.policy = self._load(self.model_path)
                self.error = None
            except Exception as e:           # missing model or runtime: stay classic
                self.error = "%s: %s" % (type(e).__name__, e)
                self.gait = "classic"
                return self.error
        self.gait = gait
        return None

    def state(self):
        return {"gait": self.gait, "gaits": list(GAITS), "actions": sorted(ACTIONS), "error": self.error,
                "model": os.path.basename(self.model_path)}

    def handles(self, name):
        able = self.gait == "trot" or (self.gait in LEARNED and self.policy is not None)
        return able and (name in ACTIONS or name == DRIVE)

    def frames(self, cmd):
        """Yield (frame, speed) at 50 Hz; the executor checks for a stop between frames."""
        walked = []                 # (clock, vx, wz) per control step
        try:
            yield from self._frames(cmd, walked)
        finally:                    # also when stopped: the executor drops the generator
            if len(walked) > STEP_TICKS:
                self.log("body: %s gait " % self.gait + summary(cmd.name, walked))

    def _frames(self, cmd, walked):
        policy = None if self.gait == "trot" else self.policy
        if cmd.name == DRIVE:
            commands, straight = self.drive.commands(), False
        else:
            vx_full, wz_full = ACTIONS[cmd.name]
            scale = magnitude(cmd.speed)
            commands = itertools.repeat((gait_vx(vx_full * scale), wz_full * scale), cmd.steps * STEP_TICKS)
            straight = wz_full == 0.0
        stance = common.foot_targets(0.0, 0.0, 0.0, np.zeros(common.ACT_DIM))
        _, target = self.sensors.imu() if straight else (None, None)           # heading at the command
        yield stance, SETTLE_SPEED
        last = prev = np.zeros(common.ACT_DIM, np.float32)
        filtered = np.zeros(common.ACT_DIM, np.float32)
        next_tick = self._clock()
        used = REST
        slowing = itertools.takewhile(lambda _: used != REST, itertools.repeat(REST))
        for step, (vx_cmd, wz_cmd) in enumerate(itertools.chain(commands, slowing)):
            phase = common.phase_at(step)
            imu, yaw = self.sensors.imu()
            obstacle = self.sensors.obstacle()
            if cmd.name == DRIVE:                         # manual control goes straight, then turns, in one drive
                if vx_cmd == 0.0 or wz_cmd != 0.0:
                    target = None
                elif target is None:
                    target = yaw
            if (vx_cmd, wz_cmd) == REST:
                target = None                                 # coming to rest, not steering
            wanted = common.effective_vx(vx_cmd, obstacle), common.heading_hold(wz_cmd, target, yaw)
            vx, wz = used = common.ramp(used, tuple(self.ease * w for w in wanted))
            self.drive.walked = (vx, wz)
            walked.append((self._clock(), vx, wz))
            if policy is not None:
                obs = common.build_observation(phase, vx, wz, imu, None, obstacle, last, prev)
                action = np.clip(policy(obs), -1.0, 1.0)
                filtered = common.smooth(action, filtered)
                prev, last = last, action
            yield common.foot_targets(phase, vx, wz, filtered), SERVO_SPEED
            next_tick += common.DT
            pause = next_tick - self._clock()
            if pause > 0:
                self._sleep(pause)
            else:
                next_tick = self._clock()                     # late: do not try to catch up
        yield stance, SETTLE_SPEED
