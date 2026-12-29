"""The gait's training environment. Not in tests/: CI has no PyBullet and allows no skips.

    python -m unittest learned_locomotion.test_sim_env
"""
import unittest
from unittest import mock

import numpy as np

from learned_locomotion import common, sim_env


class GroundTest(unittest.TestCase):

    def walk(self, terrain, energy_cost=0.0, steps=100):
        env = sim_env.PiCrawlerVisionEnv(terrain="mixed", obstacles=False, energy_cost=energy_cost)
        env.terrain = terrain
        env._sample_command = lambda: setattr(env, "cmd", (0.8, 0.0))
        env.sensor_modes = {s: "ok" for s in ("imu", "vision", "ultrasonic")}
        env.reset(seed=1)
        rewards, watts, fell = 0.0, [], False
        for _ in range(steps):
            _, reward, done, _, _ = env.step(np.zeros(common.ACT_DIM, np.float32))
            rewards, fell = rewards + reward, fell or done
            watts.append(env.watts)
        grounds = len(env.ground)
        env.close()
        return rewards, watts, fell, grounds

    def test_plain_trot_stands_on_every_ground(self):
        for terrain, least in (("flat", 1), ("rough", 2), ("sills", 2)):
            with mock.patch.object(common, "LIFT_MM", common.TROT_LIFT_MM):      # as walker.py runs it
                _, _, fell, grounds = self.walk(terrain)
            self.assertFalse(fell, terrain)
            self.assertGreaterEqual(grounds, least, terrain)

    def test_servo_power_costs_reward_only_when_asked(self):
        free, watts, _, _ = self.walk("flat")
        paid, _, _, _ = self.walk("flat", energy_cost=0.1)
        self.assertTrue(0.5 < np.mean(watts) < 40.0)
        self.assertAlmostEqual(free - paid, 0.1 * sum(watts), places=3)


if __name__ == "__main__":
    unittest.main()
