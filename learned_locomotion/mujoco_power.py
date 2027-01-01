"""Electric power of the 12 servos in MuJoCo, walking on the floor or held in the air.

    VENV/bin/python -m learned_locomotion.mujoco_power [policy|trot|classic ...]     (VENV: see mujoco_sim.py)

Same formula as sim_env._power: heat of the torque plus the work done. Gear
friction and the current a servo needs just to turn are NOT in it: measured on
the robot, v9 in the air takes several times more (hardware/compute_board/
simulate_power.py, "walking in the air").
"""
import sys
import time

import mujoco
import numpy as np

from learned_locomotion import common, mujoco_sim

STALL_NM, STALL_W = 0.5, 10.0             # as in sim_env.py, which needs PyBullet to import
AIR_Z, SECONDS = 0.30, 20


class Crawler(mujoco_sim.Crawler):
    """Notes the power of every physics step; held: the body does not move, the feet touch nothing."""
    held = False

    def step(self, targets):
        self.watts = []
        plain = mujoco.mj_step

        def counted(model, data):
            torque, speed = data.qfrc_applied[self.dofs], data.qvel[self.dofs]
            self.watts.append(float(np.sum(STALL_W * (torque / STALL_NM) ** 2 + np.maximum(torque * speed, 0.0))))
            plain(model, data)
            if self.held:
                data.qpos[:7], data.qvel[:6] = (0, 0, AIR_Z, 1, 0, 0, 0), 0

        mujoco_sim.mujoco.mj_step = counted
        try:
            super().step(targets)
        finally:
            mujoco_sim.mujoco.mj_step = plain


def power(gait, air, seconds=SECONDS):
    """Watts of every physics step while walking forward."""
    sim = mujoco_sim.Sim(gait)
    sim.crawler = crawler = Crawler()
    sim.classic.clock = sim.classic.bank._clock = lambda: crawler.data.time
    for name in ("sill", "box"):
        crawler.model.geom(name).pos[1] = 50.0
    crawler.held = air
    if air:
        crawler.data.qpos[2] = AIR_Z
    watts = []
    for command, steps in (((0.0, 0.0), int(2 / common.DT)), ((1.0, 0.0), int(seconds / common.DT))):
        sim.set(gait, command)
        watts = []
        for _ in range(steps):
            sim.step()
            watts += crawler.watts
            time.sleep(0.002 if gait == "classic" else 0)          # its thread needs a turn
    sim.classic.ended = True
    return np.array(watts)


if __name__ == "__main__":
    for gait in sys.argv[1:] or mujoco_sim.GAITS:
        for air in (True, False):
            w = power(gait, air)
            print("%-8s %-5s mean %4.2f W  p95 %4.2f  max %4.2f" % (gait, "air" if air else "floor", w.mean(), np.percentile(w, 95), w.max()), flush=True)
