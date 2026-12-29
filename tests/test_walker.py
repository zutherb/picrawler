import math
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from picrawler.executor import Command
    from learned_locomotion import common
    from services.body import walker as W


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class RecordingPolicy:
    def __init__(self, path=None):
        self.obs = []

    def __call__(self, obs):
        self.obs.append(obs.copy())
        return np.zeros(common.ACT_DIM, np.float32)


@unittest.skipIf(np is None, "numpy not installed")
class PolicyWalkerTest(unittest.TestCase):

    def make(self, ultrasonic=lambda: None):
        self.clock = Clock()
        self.policy = RecordingPolicy()
        self.sensors = W.Sensors(ultrasonic, mono=self.clock)
        walker = W.PolicyWalker(self.sensors, load=lambda path: self.policy, sleep=self.clock.sleep, clock=self.clock)
        self.assertIsNone(walker.select("policy"))
        return walker

    def test_classic_until_selected_and_only_walking_actions(self):
        walker = W.PolicyWalker(W.Sensors(), load=RecordingPolicy)
        self.assertFalse(walker.handles("forward"))
        walker.select("policy")
        self.assertTrue(walker.handles("forward"))
        self.assertTrue(walker.handles("turn left"))
        self.assertFalse(walker.handles("wave"))
        walker.select("classic")
        self.assertFalse(walker.handles("forward"))

    def test_trot_needs_no_model(self):
        def reach(walker):
            y = [frame[0][1] for frame, _ in walker.frames(Command("action", name="forward", steps=2, speed=80))]
            return max(y) - min(y)
        self.make()
        trot = W.PolicyWalker(W.Sensors(lambda: 100.0), load=lambda path: self.fail("model loaded"),
                              sleep=self.clock.sleep, clock=self.clock, log=lambda text: None)
        self.assertIsNone(trot.select("trot"))
        self.assertTrue(trot.handles("turn left") and trot.handles(W.DRIVE))
        self.assertAlmostEqual(reach(trot), common.STRIDE_MM, delta=1.0)

    def test_missing_model_stays_classic(self):
        def broken(path):
            raise FileNotFoundError(path)
        walker = W.PolicyWalker(W.Sensors(), load=broken)
        self.assertIn("FileNotFoundError", walker.select("policy"))
        self.assertEqual(walker.gait, "classic")
        self.assertEqual(walker.state()["error"], walker.error)
        self.assertIsNotNone(walker.select("fast"))

    def test_one_cycle_per_step_at_50_hz_between_two_stances(self):
        walker = self.make()
        start = self.clock()
        frames = list(walker.frames(Command("action", name="forward", steps=2, speed=80)))
        self.assertEqual(len(frames), 2 * W.CYCLE_TICKS + 2)
        self.assertEqual(frames[0][1], W.SETTLE_SPEED)
        self.assertEqual(frames[-1][0], frames[0][0])
        self.assertTrue(all(speed == W.SERVO_SPEED for _, speed in frames[1:-1]))
        self.assertAlmostEqual(self.clock() - start, 2 * W.CYCLE_TICKS * common.DT, places=6)
        lifted = [max(leg[2] for leg in frame) > frames[0][0][0][2] + 5 for frame, _ in frames[1:-1]]
        self.assertTrue(any(lifted))                    # the trot lifts feet

    def test_without_ultrasonic_forward_is_capped_and_flags_are_off(self):
        walker = self.make()
        list(walker.frames(Command("action", name="forward", steps=1, speed=100)))
        obs = self.policy.obs[0]
        self.assertAlmostEqual(obs[2], common.BLIND_VX)
        self.assertEqual((obs[9], obs[13], obs[15]), (0.0, 0.0, 0.0))

    def test_ultrasonic_and_imu_enter_the_observation(self):
        walker = self.make(ultrasonic=lambda: 50.0)
        self.sensors.feed_imu({"roll": 10.0, "pitch": -5.0, "yaw": 0.0, "gyro": [0.0, 0.0, 0.0]})
        list(walker.frames(Command("action", name="forward", steps=1, speed=100)))
        obs = self.policy.obs[0]
        self.assertAlmostEqual(obs[14], 0.5)
        self.assertEqual((obs[9], obs[15]), (1.0, 1.0))
        self.assertAlmostEqual(obs[4], math.radians(10) / common.IMU_ANGLE_SCALE, places=5)
        self.assertAlmostEqual(obs[5], math.radians(5) / common.IMU_ANGLE_SCALE, places=5)   # nose up

    def test_stale_imu_counts_as_missing(self):
        walker = self.make()
        self.sensors.feed_imu({"roll": 0.0, "pitch": 0.0, "yaw": 0.0})
        self.clock.t += 1.0
        list(walker.frames(Command("action", name="forward", steps=1, speed=100)))
        self.assertEqual(self.policy.obs[0][9], 0.0)

    def test_heading_hold_steers_back_on_a_straight_walk(self):
        walker = self.make()
        self.sensors.feed_imu({"roll": 0.0, "pitch": 0.0, "yaw": 0.0})
        frames = walker.frames(Command("action", name="forward", steps=1, speed=100))
        next(frames)                                     # stance; target heading taken here
        self.sensors.feed_imu({"roll": 0.0, "pitch": 0.0, "yaw": 10.0})   # drifted left
        next(frames)
        self.assertLess(self.policy.obs[-1][3], 0.0)     # turns right

    def test_drive_follows_the_updates_and_ends_without_them(self):
        walker = self.make(ultrasonic=lambda: 100.0)
        walker.drive.set(0.5, 0.0)
        frames = walker.frames(Command("action", name="drive"))
        next(frames)
        next(frames)
        self.assertAlmostEqual(self.policy.obs[-1][2], 0.5)
        walker.drive.set(0.0, -0.7)
        next(frames)
        self.assertAlmostEqual(self.policy.obs[-1][3], -0.7, places=5)
        start = self.clock()
        rest = list(frames)
        self.assertAlmostEqual(self.clock() - start, W.DRIVE_STALE_S, delta=0.05)
        self.assertEqual(rest[-1][1], W.SETTLE_SPEED)                   # back into the stance

    def test_drive_stands_as_soon_as_it_is_finished(self):
        walker = self.make()
        walker.drive.set(1.0, 0.0)
        frames = walker.frames(Command("action", name="drive"))
        for _ in range(5):
            next(frames)
        walker.drive.finish()
        rest = list(frames)
        self.assertEqual((len(rest), rest[0][1]), (1, W.SETTLE_SPEED))

    def test_drive_straight_holds_the_heading_until_it_turns(self):
        walker = self.make()
        def yaw(deg):
            self.sensors.feed_imu({"roll": 0.0, "pitch": 0.0, "yaw": deg, "gyro": [0.0, 0.0, 0.0]})
        def walked(vx, wz, deg):
            yaw(deg)
            walker.drive.set(vx, wz)
            next(frames)
            return walker.drive.walked[1]
        frames = walker.frames(Command("action", name="drive"))
        walker.drive.set(1.0, 0.0)
        next(frames)
        self.assertEqual(walked(1.0, 0.0, 0), 0.0)
        self.assertNotEqual(walked(1.0, 0.0, 10), 0.0)
        self.assertEqual(walked(0.0, 1.0, 10), 1.0)
        self.assertEqual(walked(1.0, 0.0, 40), 0.0)              # the new heading

    def test_drive_without_forward_speed(self):
        drive = W.Drive(Clock())
        drive.set(0.8, 0.3)
        drive.no_forward()
        self.assertEqual(drive.command, (0.0, 0.3))

    def test_the_log_says_what_was_walked(self):
        line = W.summary("drive", [(0.03 * i, -0.5, 1.0) for i in range(50)])
        self.assertIn("mean 30.0 ms", line)
        self.assertIn("vx mean -0.50, wz mean 1.00", line)

    def test_speed_scales_the_command(self):
        self.assertEqual(W.magnitude(100), 1.0)
        self.assertAlmostEqual(W.magnitude(50), 0.75)
        self.assertEqual(W.magnitude(0), 0.3)


@unittest.skipIf(np is None, "numpy not installed")
class ImuConversionTest(unittest.TestCase):

    def test_axes_and_signs(self):
        imu, yaw = common.imu_from_message({"roll": 10.0, "pitch": 20.0, "yaw": 30.0, "gyro": [1.0, 2.0, 3.0]})
        r = math.radians
        np.testing.assert_allclose(imu, [r(10), -r(20), -r(2), r(1), r(3)])
        self.assertAlmostEqual(yaw, r(30))
        self.assertEqual(common.imu_from_message({"yaw": 1.0}), (None, None))

    def test_heading_hold_only_without_a_turn_command(self):
        self.assertEqual(common.heading_hold(0.5, 0.0, 1.0), 0.5)
        self.assertEqual(common.heading_hold(0.0, None, 1.0), 0.0)
        self.assertGreater(common.heading_hold(0.0, 0.2, 0.0), 0.0)
        self.assertEqual(common.heading_hold(0.0, 3.0, -3.0), common.heading_hold(0.0, 3.0, -3.0 + 2 * math.pi))
        self.assertLessEqual(abs(common.heading_hold(0.0, 3.0, 0.0)), common.HEADING_MAX_WZ)
