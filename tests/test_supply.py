import unittest

try:
    import numpy as np

    from learned_locomotion import supply
except ImportError:
    np = None


@unittest.skipUnless(np, "numpy not installed")
class SupplyTest(unittest.TestCase):

    def amps(self, push, speed):
        return supply.amps(np.full(12, push), 0.2, np.full(12, speed), 6.0)

    def test_twelve_servos_starting_at_once_take_their_stall_current(self):
        self.assertAlmostEqual(self.amps(0.5, 0.0), 12 * supply.STALL_A)      # a large error asks for no more than all
        self.assertAlmostEqual(self.amps(-0.5, 0.0), 12 * supply.STALL_A)

    def test_holding_takes_little_and_turning_reduces_the_motor_current(self):
        self.assertLess(self.amps(0.04, 0.0), 0.05 * self.amps(0.2, 0.0))
        motor = self.amps(0.2, 3.0) - 12 * supply.TURNING_A * 3.0
        self.assertAlmostEqual(motor, 12 * supply.STALL_A / 2)

    def test_capacitors_hide_a_millisecond_but_not_ten(self):
        amps = supply.smoothed(0.0, 5.0, 0.001)
        self.assertAlmostEqual(amps, 1.0)
        for _ in range(9):
            amps = supply.smoothed(amps, 5.0, 0.001)
        self.assertGreater(amps, 4.0)


if __name__ == "__main__":
    unittest.main()
