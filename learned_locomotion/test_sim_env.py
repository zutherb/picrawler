"""The gait's training environment. Not in tests/: CI has no PyBullet and allows no skips.

    python -m unittest learned_locomotion.test_sim_env
"""
import unittest

import numpy as np

from learned_locomotion import common, sim_env


class GroundTest(unittest.TestCase):

    def walk(self, terrain, energy_cost=0.0, steps=100, turning_loss=0.0, **costs):
        env = sim_env.PiCrawlerVisionEnv(terrain="mixed", obstacles=False, energy_cost=energy_cost,
                                         turning_loss=turning_loss, **costs)
        env.terrain = terrain
        env._sample_command = lambda: setattr(env, "cmd", (0.8, 0.0))
        env.sensor_modes = {s: "ok" for s in ("imu", "vision", "ultrasonic")}
        env.reset(seed=1)
        rewards, watts, fell = 0.0, [], False
        self.peaks, self.loads = [], []
        for _ in range(steps):
            _, reward, done, _, _ = env.step(np.zeros(common.ACT_DIM, np.float32))
            rewards, fell = rewards + reward, fell or done
            watts.append(env.watts)
            self.peaks.append(env.peak)
            self.loads.append(env.load)
        grounds = len(env.ground)
        env.close()
        return rewards, watts, fell, grounds

    def test_plain_trot_stands_on_every_ground(self):
        for terrain, least in (("flat", 1), ("rough", 2), ("sills", 2)):
            _, _, fell, grounds = self.walk(terrain)
            self.assertFalse(fell, terrain)
            self.assertGreaterEqual(grounds, least, terrain)

    def test_servo_power_costs_reward_only_when_asked(self):
        free, watts, _, _ = self.walk("flat")
        paid, _, _, _ = self.walk("flat", energy_cost=0.1)
        self.assertTrue(0.5 < np.mean(watts) < 40.0)
        self.assertAlmostEqual(free - paid, 0.1 * sum(watts), places=3)

    def test_turning_takes_power_only_when_asked(self):
        _, plain, _, _ = self.walk("flat")
        _, real, _, _ = self.walk("flat", turning_loss=0.4)
        self.assertGreater(np.mean(real), np.mean(plain) + 1.0)

    def test_peaks_and_load_cost_reward_only_when_asked(self):
        free, _, _, _ = self.walk("flat")
        paid, _, _, _ = self.walk("flat", peak_cost=0.5, load_cost=0.3)
        above = sum(max(0.0, a - sim_env.PEAK_FREE_A) for a in self.peaks)
        self.assertTrue(0.5 < max(self.peaks) < 12.5)
        self.assertGreater(above, 0.0)
        self.assertAlmostEqual(free - paid, 0.5 * above + 0.3 * sum(self.loads), places=3)

    def test_a_supply_with_resistance_makes_the_servos_weaker(self):
        env = sim_env.PiCrawlerVisionEnv(seed=1, obstacles=False)
        far, strongest = np.full(12, 3.0), []
        for env.ohm in (0.0, 0.5):
            env.amps = 3.0
            env._drive(far)
            strongest.append(np.abs(env.torque).max())
        env.close()
        self.assertAlmostEqual(strongest[1] / strongest[0], 0.7, delta=0.05)      # 1.5 V of 5 are lost


if __name__ == "__main__":
    unittest.main()
