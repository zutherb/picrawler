"""Current peaks of the servos from sitting to walking and back, with the robot's own code in MuJoCo.

    VENV/bin/python -m learned_locomotion.mujoco_peaks [--model FILE.tflite] [--stiffness 0.5] [--force 0.2]

Picrawler, its servo bank, the MotionExecutor and services/body/walker.py run as on the robot, only their clock is the simulation's.
Current: supply.py. The defaults are soft, weak servos: with them v9 is about as slow as on the robot's parquet.
"""
import argparse

import mujoco
import numpy as np

from learned_locomotion import common, mujoco_sim, supply
from picrawler import Picrawler, board
from picrawler.executor import Command, MotionExecutor
from services.body import walker

PARTS = ("stand up", "stand", "walk: start", "walk: on", "walk: end", "sit down")


class Robot:
    """The servo bank's sleep moves the simulation on; the servos get a new pulse every 20 ms, as on the robot."""

    def __init__(self, stiffness, force, model=None, gait="policy"):
        mujoco_sim.STIFFNESS_NM_RAD, mujoco_sim.SERVO_NM = stiffness, force
        self.sim = mujoco_sim.Crawler()
        for name in ("sill", "box"):
            self.sim.model.geom(name).pos[1] = 50.0
        self.force, self.left, self.now = force, 0.0, 0.0
        self.amps, self.part, self.during, self.log = 0.0, None, None, {}
        memory = mujoco_sim.Memory()
        angles = Picrawler.sitting_angles()
        self.bank = board.ServoBank(memory, 12, memory, init_angles=angles, sleep=lambda s: None)
        self.crawler = Picrawler(servos=self.bank)
        self.sim.data.qpos[2] = 0.045
        self.sim.data.qpos[self.sim.qpos] = self.targets().ravel()
        self.sim.aim = self.targets()
        self.sim.queue.extend([self.targets()] * self.sim.queue.maxlen)
        self.bank._sleep, self.bank._clock = self.sleep, lambda: self.now
        self.sleep(1.0)
        self.walker = walker.PolicyWalker(walker.Sensors(lambda: 100.0, mono=lambda: self.now), model or walker.DEFAULT_MODEL,
                                          sleep=self.sleep, clock=lambda: self.now, log=lambda *_: None)
        error = self.walker.select(gait)
        assert error is None, error
        self.executor = MotionExecutor(self.crawler, walker=self.walker, clock=lambda: self.now)

    def targets(self):
        return common.joint_angles(np.array(self.bank.servo_positions, np.float64).reshape(4, 3))

    def sleep(self, seconds):
        self.now += seconds
        self.left += seconds
        while self.left > common.DT - 1e-9:
            self.left -= common.DT
            self.step()

    def step(self):
        plain, data, dofs = mujoco.mj_step, self.sim.data, self.sim.dofs

        def counted(model, d):
            push = np.clip(mujoco_sim.STIFFNESS_NM_RAD * (self.sim.aim.ravel() - data.qpos[self.sim.qpos]), -self.force, self.force)
            self.amps = supply.smoothed(self.amps, supply.amps(push, self.force, data.qvel[dofs], mujoco_sim.SERVO_RAD_S), model.opt.timestep)
            if self.during:
                self.part = self.during()
            if self.part:
                self.log.setdefault(self.part, []).append(self.amps)
            plain(model, d)

        mujoco_sim.mujoco.mj_step = counted
        try:
            self.sim.step(self.targets())
        finally:
            mujoco_sim.mujoco.mj_step = plain

    def action(self, name, speed, steps=1):
        self.executor._execute(Command("action", name=name, steps=steps, speed=speed), 0)      # here, not in its thread

    def walk(self, name, steps, speed=100):
        began, last = self.now, steps * walker.STEP_TICKS * common.DT
        self.during = lambda: ("walk: start" if self.now - began < 2.0 else "walk: on" if self.now - began < last else "walk: end")
        self.action(name, speed, steps)
        self.during = None


def whole(robot, speed, steps=12):
    """Sitting, standing up, standing, walking, sitting; returns {part: amperes of every millisecond}, cm/s."""
    robot.part = "stand up"
    robot.action("stand", speed)
    robot.sleep(0.3)
    robot.part = "stand"
    robot.sleep(1.0)
    start, t = robot.sim.data.qpos[:2].copy(), robot.now
    robot.walk("forward", steps)
    way = 100 * float(np.linalg.norm(robot.sim.data.qpos[:2] - start)) / (robot.now - t)
    robot.part = "sit down"
    robot.action("sit", speed)
    robot.sleep(0.5)
    return robot.log, way


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model")
    parser.add_argument("--stiffness", type=float, default=0.5, help="Nm/rad")
    parser.add_argument("--force", type=float, default=0.2, help="largest torque of a servo, Nm")
    parser.add_argument("--speed", type=int, nargs="+", default=[50, 80], help="of standing up and sitting down")
    args = parser.parse_args()
    for speed in args.speed:
        robot = Robot(args.stiffness, args.force, args.model)
        log, way = whole(robot, speed)
        print("speed %d, %.1f cm/s%s" % (speed, way, ", FELL" if robot.sim.fallen() else ""))
        for part in PARTS:
            a = np.array(log[part])
            print("  %-12s %5.1f s  mean %4.2f A  99 %% %4.2f  highest %4.2f  over 3 A %4.0f ms" % (part, len(a) / 1000, a.mean(), np.percentile(a, 99), a.max(), (a > 3).sum()), flush=True)


if __name__ == "__main__":
    main()
