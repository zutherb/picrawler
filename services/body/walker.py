"""Policy gait: walking actions from the trained RL policy instead of SunFounder's frames.

The gait is chosen at run time by the retained config/gait topic
({"gait": "classic"}, "policy" or "trot"). With "policy", the actions in
ACTIONS are played by PolicyWalker: CPG trot plus the policy's foot offsets
(learned_locomotion/common.py), 50 Hz, one gait cycle (0.5 s) per step; "trot"
is the same CPG with longer strides and no network. Everything
else (stand, sit, wave, ...) stays classic. The MotionExecutor runs the
frames like any other action, so stop, priorities, the watchdog and the
obstacle interlock work unchanged.

"drive" is the open-ended walk of a policy above the gait (cmd/drive): speed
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

GAITS = ("classic", "policy", "trot")
# action name -> (vx_cmd, wz_cmd) at full speed
ACTIONS = {"forward": (1.0, 0.0), "backward": (-0.5, 0.0), "turn left": (0.0, 1.0), "turn right": (0.0, -1.0)}
DRIVE = "drive"
DRIVE_STALE_S = 0.5         # updates come every 0.2 s; two may get lost
CYCLE_TICKS = int(round(1.0 / (common.GAIT_HZ * common.DT)))     # 25 control steps per step
SERVO_SPEED = 100           # robot_hat servo_move: one interpolation step, the loop sets the pace
SETTLE_SPEED = 60           # into and out of the stance
IMU_STALE_S = 0.3
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                             "learned_locomotion", "policies", "gait_policy_int8.tflite")


def magnitude(speed):
    """cmd/action speed (0-100) -> command scale: 50 walks at 0.75, 75 and up at full speed."""
    return float(np.clip(0.25 + speed / 100.0, 0.3, 1.0))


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


class Drive:
    """Latest speed and turn rate of cmd/drive; set by the MQTT thread, read by the executor's."""

    def __init__(self, mono=time.monotonic):
        self._mono = mono
        self._now = (0.0, 0.0, None)
        self.walked = (0.0, 0.0)                    # after the slowdown before an obstacle

    def set(self, vx, wz):
        self._now = (vx, wz, self._mono())

    @property
    def command(self):
        return self._now[:2]

    def no_forward(self):
        """Something is close ahead: only turning and walking back until the next update."""
        vx, wz, at = self._now
        self._now = (min(vx, 0.0), wz, at)

    def commands(self):
        """(vx, wz) for every control step, until the updates stop."""
        while True:
            vx, wz, at = self._now
            if at is None or self._mono() - at > DRIVE_STALE_S:
                return
            yield vx, wz


class PolicyWalker:
    """Frames for the walking actions while the gait is "policy" or "trot"."""

    def __init__(self, sensors, model_path=DEFAULT_MODEL, load=TflitePolicy, sleep=time.sleep,
                 clock=time.monotonic, log=print):
        self.sensors = sensors
        self.log = log
        self.model_path = model_path
        self._load = load
        self._sleep = sleep
        self._clock = clock
        self.drive = Drive(clock)
        self.gait = "classic"
        self.policy = None
        self.error = None

    def select(self, gait):
        """Switch the gait; returns None or why "policy" is not possible."""
        if gait not in GAITS:
            return "unknown gait %r" % (gait,)
        if gait == "policy" and self.policy is None:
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
        able = self.gait == "trot" or (self.gait == "policy" and self.policy is not None)
        return able and (name in ACTIONS or name == DRIVE)

    def frames(self, cmd):
        """Yield (frame, speed) at 50 Hz; the executor checks for a stop between frames."""
        walked = []                 # (clock, vx, wz) per control step
        try:
            yield from self._frames(cmd, walked)
        finally:                    # also when stopped: the executor drops the generator
            if len(walked) > CYCLE_TICKS:
                self.log("body: %s gait " % self.gait + summary(cmd.name, walked))

    def _frames(self, cmd, walked):
        policy, stride = (None, common.TROT_STRIDE_MM) if self.gait == "trot" else (self.policy, None)
        if cmd.name == DRIVE:
            commands, straight = self.drive.commands(), False
        else:
            vx_full, wz_full = ACTIONS[cmd.name]
            scale = magnitude(cmd.speed)
            commands = itertools.repeat((vx_full * scale, wz_full * scale), cmd.steps * CYCLE_TICKS)
            straight = wz_full == 0.0
        stance = common.foot_targets(0.0, 0.0, 0.0, np.zeros(common.ACT_DIM))
        _, target = self.sensors.imu() if straight else (None, None)           # heading at the command
        yield stance, SETTLE_SPEED
        last = prev = np.zeros(common.ACT_DIM, np.float32)
        filtered = np.zeros(common.ACT_DIM, np.float32)
        next_tick = self._clock()
        for step, (vx_cmd, wz_cmd) in enumerate(commands):
            phase = common.phase_at(step)
            imu, yaw = self.sensors.imu()
            obstacle = self.sensors.obstacle()
            vx = common.effective_vx(vx_cmd, obstacle)
            wz = common.heading_hold(wz_cmd, target, yaw)
            self.drive.walked = (vx, wz)
            walked.append((self._clock(), vx, wz))
            if policy is not None:
                obs = common.build_observation(phase, vx, wz, imu, None, obstacle, last, prev)
                action = np.clip(policy(obs), -1.0, 1.0)
                filtered = 0.7 * action + 0.3 * filtered      # as in sim_env.step
                prev, last = last, action
            yield common.foot_targets(phase, vx, wz, filtered, stride), SERVO_SPEED
            next_tick += common.DT
            pause = next_tick - self._clock()
            if pause > 0:
                self._sleep(pause)
            else:
                next_tick = self._clock()                     # late: do not try to catch up
        yield stance, SETTLE_SPEED
