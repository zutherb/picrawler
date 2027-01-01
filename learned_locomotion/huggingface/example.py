"""PiCrawler policies without a robot: python example.py   (needs numpy and ai-edge-litert)

1. The gait: one second forward, printed as servo angles.
2. A policy above it: an object is seen ahead to the left, goto says how to walk.
The robot's own loops: services/body/walker.py and services/agent/pilot.py in
https://github.com/zutherb/picrawler
"""
import os

from ai_edge_litert.interpreter import Interpreter

from learned_locomotion import common
from learned_locomotion.goto import contract

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class Gait:
    """Command in, 4 x 3 servo angles out (degrees; per leg knee, thigh, hip), every 0.02 s."""

    def __init__(self, path=os.path.join(HERE, "gait_policy_int8.tflite")):
        self.net = Interpreter(model_path=path, num_threads=1)
        self.net.allocate_tensors()
        self.inp, self.out = self.net.get_input_details()[0], self.net.get_output_details()[0]
        self.step, self.used = 0, (0.0, 0.0)
        self.last = self.prev = self.filtered = np.zeros(common.ACT_DIM, np.float32)

    def __call__(self, vx, wz, imu=None, vision=None, obstacle=None):
        """vx, wz: -1 .. 1 of full speed; sensors as in common.build_observation, None = missing.

        Without an obstacle distance the speed forward is capped at common.BLIND_VX.
        """
        self.used = common.ramp(self.used, (common.effective_vx(vx, obstacle), wz))
        phase = common.phase_at(self.step)
        obs = common.build_observation(phase, *self.used, imu, vision, obstacle, self.last, self.prev)
        self.net.set_tensor(self.inp["index"], common.quantize(obs.reshape(1, -1), *self.inp["quantization"]))
        self.net.invoke()
        raw = common.dequantize(self.net.get_tensor(self.out["index"]), *self.out["quantization"])
        action = np.clip(raw.reshape(-1), -1.0, 1.0)
        self.filtered = common.smooth(action, self.filtered)
        self.prev, self.last, self.step = self.last, action, self.step + 1
        return common.servo_angles(common.foot_targets(phase, *self.used, self.filtered))


def towards(name, bearing_deg, distance_m, free_ahead_m):
    """(vx, wz) a policy above the gait answers to one sighting; only ultrasonic, no IMU, no floor columns."""
    policy = contract.Policy(os.path.join(HERE, name + ".npz"))
    yes, no = np.array([True]), np.array([False])
    tracker = contract.Tracker(1, 1)
    tracker.saw(yes, np.radians([bearing_deg]), np.array([distance_m]), yes, np.array([0.3]))
    tracker.saw_floor(np.zeros((1, 1)), np.full((1, 1), np.nan))
    tracker.heard(np.array([free_ahead_m]), yes)
    obs = tracker.observe(np.array([free_ahead_m]), yes, np.zeros(1), no, no)
    return policy(obs)[0]


if __name__ == "__main__":
    gait = Gait()
    print("gait, forward; servo angles of the right front leg [knee, thigh, hip]")
    for i in range(50):
        angles = gait(1.0, 0.0, obstacle=1.0)
        if i % 10 == 9:
            print("  %.1f s  %s" % ((i + 1) * common.DT, np.round(angles[0], 1)))
    for bearing in (30, 0, -30):
        vx, wz = towards("goto", bearing, 1.0, 1.4)
        print("goto, object 1 m away at %+d deg (+ = left): speed %+.2f, turn %+.2f" % (bearing, vx, wz))
