"""IMU node math: quaternion -> body attitude, mounting, offsets."""
import math
import unittest

from services.sensor_imu.__main__ import FakeImu, candidates, find_imu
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


if __name__ == "__main__":
    unittest.main()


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
