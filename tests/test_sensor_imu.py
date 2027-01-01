"""IMU node math: quaternion -> body attitude, mounting, offsets."""
import math
import unittest

from services.sensor_imu import recovery
from services.sensor_imu.bno08x import Bno08x, FakeImu, candidates, find_imu
from services.sensor_imu.attitude import (Attitude, BumpDetector, axis_angle, compass, conjugate, euler_deg,
                                          mount_quaternion, multiply, rotate, tilt_deg, wrap180)


def zyx(roll, pitch, yaw):
    return multiply(multiply(axis_angle("z", yaw), axis_angle("y", pitch)), axis_angle("x", roll))


class AttitudeTest(unittest.TestCase):

    def assertAngles(self, msg, roll, pitch, yaw=None, places=0):
        self.assertAlmostEqual(msg["roll"], roll, places)
        self.assertAlmostEqual(msg["pitch"], pitch, places)
        if yaw is not None:
            self.assertAlmostEqual(msg["yaw"], yaw, places)

    def test_euler_round_trip(self):
        for angles in ((0, 0, 0), (10, -20, 30), (-45, 30, 170), (5, 5, -90)):
            for got, want in zip(euler_deg(zyx(*angles)), angles):
                self.assertAlmostEqual(got, want, 6)

    def test_level_and_identity(self):
        msg = Attitude().message((0, 0, 0, 1))
        self.assertEqual((msg["roll"], msg["pitch"], msg["yaw"], msg["tilt"]), (0, 0, 0, 0))

    def test_unnormalized_quaternion(self):
        q = tuple(2 * c for c in zyx(10, 0, 0))
        self.assertAngles(Attitude().message(q), 10, 0, 0)

    def test_tilt(self):
        self.assertAlmostEqual(tilt_deg(0, 0), 0)
        self.assertAlmostEqual(tilt_deg(30, 0), 30)
        self.assertAlmostEqual(tilt_deg(180, 0), 180)       # on its back
        self.assertAlmostEqual(Attitude().message(zyx(0, 40, 77))["tilt"], 40, 0)

    def test_offsets_level_the_robot(self):
        att = Attitude(roll_offset_deg=2, pitch_offset_deg=-3)
        msg = att.message(zyx(2, -3, 0))
        self.assertAngles(msg, 0, 0)
        self.assertEqual(msg["tilt"], 0)

    def test_board_turned_90_left(self):
        # Board x arrow points to the robot's left: when the robot rolls
        # right side down, the board sees a pitch about its own axes.
        att = Attitude(mount_yaw_deg=90)
        mount = axis_angle("z", 90)
        body = zyx(15, 0, 0)
        q_sensor = multiply(body, mount)
        self.assertAngles(att.message(q_sensor), 15, 0, 0)
        board = euler_deg(q_sensor)          # what the raw board would report
        self.assertNotAlmostEqual(board[0], 15, 0)

    def test_board_upside_down(self):
        att = Attitude(upside_down=True)
        body = zyx(0, 20, 0)
        q_sensor = multiply(body, att.mount)
        self.assertAngles(att.message(q_sensor), 0, 20, 0)

    def test_vectors_in_body_axes(self):
        att = Attitude(mount_yaw_deg=90)
        # board x = robot left: a yaw rate about board z stays z, a board-x
        # acceleration is a sideways (y) one for the robot
        msg = att.message(att.mount, gyro_rad_s=(0, 0, math.radians(30)), accel_m_s2=(1.0, 0, 9.81))
        self.assertEqual(msg["gyro"], [0, 0, 30])
        self.assertAlmostEqual(msg["accel"][0], 0, 2)
        self.assertAlmostEqual(msg["accel"][1], 1.0, 2)
        self.assertAlmostEqual(msg["accel"][2], 9.81, 2)

    def test_wrap(self):
        self.assertEqual([wrap180(d) for d in (0, 180, 190, -190, 360)], [0, -180, -170, 170, 0])

    def test_bad_quaternion(self):
        with self.assertRaises(ValueError):
            Attitude().message((0, 0, 0, 0))

    def test_fake_imu(self):
        quat, gyro, accel, mag, accuracy = FakeImu().read()
        msg = Attitude().message(quat, gyro, accel, mag, accuracy)
        self.assertLess(abs(msg["roll"]), 5)
        self.assertLess(abs(msg["pitch"]), 5)
        self.assertEqual(len(msg["gyro"]), 3)
        self.assertAlmostEqual(msg["mag"]["dip_deg"], 66, 0)
        self.assertEqual(msg["mag"]["accuracy"], 2)


def earth(north_deg, field=49.0, dip=66.0):
    """The earth's field in the gyro frame, north at north_deg counter-clockwise from x."""
    n, d = math.radians(north_deg), math.radians(dip)
    return (field * math.cos(d) * math.cos(n), field * math.cos(d) * math.sin(n), -field * math.sin(d))


class BumpTest(unittest.TestCase):

    def test_a_jolt_beyond_the_gait_shaking(self):
        bump = BumpDetector()
        shaking = [0.3 + 0.8 * math.sin(i * 1.3) for i in range(60)]    # walking, on a slight slope
        self.assertEqual(max(bump.feed(a) for a in shaking), 0.0)
        jolt = bump.feed(0.3 - 9.0)
        self.assertGreater(jolt, 4.0)
        self.assertEqual(bump.feed(0.3 + 0.8 * math.sin(61 * 1.3)), 0.0)

    def test_attitude_message_carries_it(self):
        msg = Attitude().message((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (0.0, 0.0, 9.81))
        self.assertEqual(msg["bump_ms2"], 0.0)


class CompassTest(unittest.TestCase):

    def check(self, out, heading, north, field=49.0, dip=66.0):
        self.assertAlmostEqual(out["heading_deg"], heading, 0)
        self.assertAlmostEqual(out["north_deg"], north, 0)
        self.assertAlmostEqual(out["field_ut"], field, 0)
        self.assertAlmostEqual(out["dip_deg"], dip, 0)

    def test_heading_is_clockwise_from_north(self):
        q = zyx(0, 0, 40)                                # turned 40 deg left of the start heading
        self.check(compass(q, rotate(conjugate(q), earth(10))), heading=330, north=10)

    def test_tilt_compensated(self):
        q = zyx(15, -10, 40)
        self.check(compass(q, rotate(conjugate(q), earth(10))), heading=330, north=10)

    def test_message_with_a_turned_mount(self):
        body = zyx(5, 3, -20)
        sensor = multiply(body, mount_quaternion(90))
        msg = Attitude(mount_yaw_deg=90).message(sensor, mag_ut=rotate(conjugate(sensor), earth(200)), mag_accuracy=3)
        self.check(msg["mag"], heading=220, north=200)
        self.assertEqual(msg["mag"]["accuracy"], 3)
        self.assertNotIn("mag", Attitude().message(sensor, mag_ut=(0.0, 0.0, 0.0)))


class MagOffsetTest(unittest.TestCase):

    def test_the_robots_own_magnets_are_taken_out(self):
        north, down, own = 20.0, -45.0, (40.0, -36.0, -9.0)
        for yaw in (0, 90, 200):
            q = axis_angle("z", yaw)
            chip = rotate(conjugate(q), (north, 0.0, down))
            measured = [c + o for c, o in zip(chip, own)]
            good = Attitude(mag_offset_ut=own).message(q, mag_ut=measured)["mag"]
            self.assertAlmostEqual(wrap180(good["north_deg"]), 0.0, 0)
            self.assertIs(good["trusted"], True)
            self.assertIs(Attitude().message(q, mag_ut=measured)["mag"]["trusted"], False)


class DetectionTest(unittest.TestCase):

    def test_candidates(self):
        self.assertEqual(candidates({}), [(1, 0x4A), (1, 0x4B)])
        self.assertEqual(candidates({"bus": [1, 3], "address": "0x4B"}), [(1, 0x4B), (3, 0x4B)])
        self.assertEqual(candidates({"bus": 3, "address": "AUTO"}), [(3, 0x4A), (3, 0x4B)])

    def test_find_first_that_answers(self):
        seen = []

        def probe(bus, address):
            seen.append((bus, address))
            return address == 0x4B
        self.assertEqual(find_imu({}, probe), (1, 0x4B))
        self.assertEqual(seen, [(1, 0x4A), (1, 0x4B)])
        self.assertIsNone(find_imu({}, lambda bus, address: None))    # no bus at all
        self.assertIsNone(find_imu({}, lambda bus, address: False))


class FakePins:
    """pinctrl for a bus whose chip lets go of SDA after some clocks."""

    def __init__(self, sda, scl, clocks):
        self.sda, self.scl, self.clocks = sda, scl, clocks
        self.function = {sda: "a3", scl: "a3"}
        self.driven = set()                 # pins pulled low by us

    def __call__(self, verb, pin, *how):
        if verb == "get":
            low = pin in self.driven or (pin == self.sda and self.clocks > 0)
            return "%d: %s    pu | %s // GPIO%d = X\n" % (pin, self.function[pin], "lo" if low else "hi", pin)
        self.function[pin] = how[0]
        if how[0] == "op":
            self.driven.add(pin)
        elif pin in self.driven:
            self.driven.remove(pin)
            self.clocks -= pin == self.scl
        return ""


class RecoveryTest(unittest.TestCase):

    def free(self, pins, bus=1):
        return recovery.free(bus, pins, lambda s: None, lambda path: True)

    def test_clocks_a_blocked_bus_free(self):
        for bus, (sda, scl) in recovery.BUS_PINS.items():
            pins = FakePins(sda, scl, 7)
            self.assertIs(self.free(pins, bus), True)
            self.assertEqual(pins.function, {sda: "a3", scl: "a3"})      # back to the controller
            self.assertFalse(pins.driven)

    def test_leaves_a_healthy_bus_alone(self):
        pins = FakePins(2, 3, 0)
        self.assertIsNone(self.free(pins))
        self.assertEqual(pins.function, {2: "a3", 3: "a3"})
        self.assertIsNone(self.free(pins, bus=9))

    def test_says_when_it_did_not_help(self):
        pins = FakePins(2, 3, 1000)
        self.assertIs(self.free(pins), False)
        self.assertEqual(pins.function, {2: "a3", 3: "a3"})

    def test_keeps_off_the_pins_without_the_bus(self):
        pins = FakePins(27, 22, 7)
        self.assertIsNone(recovery.free(3, pins, lambda s: None, lambda path: False))
        self.assertEqual(pins.clocks, 7)

    def test_without_pinctrl(self):
        def missing(*args):
            raise FileNotFoundError("pinctrl")
        self.assertIsNone(self.free(missing))

    def test_open_tries_every_bus_once(self):
        asked = []
        self.assertFalse(Bno08x({"bus": [3, 1]}, free=asked.append).free_buses())
        self.assertEqual(asked, [3, 1])


if __name__ == "__main__":
    unittest.main()
