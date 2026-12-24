import os
import shutil
import tempfile
import unittest

from picrawler import board


class Recorder:
    """A servo driver that remembers what was written."""

    def __init__(self):
        self.writes = []

    def write(self, index, angle):
        self.writes.append((index, round(angle, 3)))


class Clock:
    def __init__(self):
        self.t = 0.0
        self.slept = []

    def sleep(self, s):
        self.slept.append(s)
        self.t += s

    def now(self):
        return self.t


class DetectTest(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.dt = os.path.join(self.root, "device-tree")
        self.sysfs = os.path.join(self.root, "fusion_sysfs")
        os.makedirs(self.dt)

    def hat(self, product_id=None, uuid=None):
        folder = os.path.join(self.dt, "hat")
        os.makedirs(folder, exist_ok=True)
        if product_id:
            with open(os.path.join(folder, "product_id"), "wb") as f:
                f.write(product_id.encode() + b"\0")
        if uuid:
            with open(os.path.join(folder, "uuid"), "wb") as f:
                f.write(uuid.encode() + b"\0")

    def detect(self, present=()):
        return board.detect(device_tree=self.dt, fusion_sysfs=self.sysfs, probe=lambda a: a in present)

    def test_fusion_from_eeprom_with_driver(self):
        self.hat("0x0774")
        os.makedirs(self.sysfs)
        found = self.detect()
        self.assertEqual((found.board, found.how, found.note), ("fusion_hat", "HAT EEPROM", ""))

    def test_fusion_from_eeprom_without_driver_warns(self):
        self.hat(uuid="9daeea78-0000-0774-000a-582369ac3e02")
        found = self.detect()
        self.assertEqual(found.board, "fusion_hat")
        self.assertIn("driver not loaded", found.note)

    def test_robot_hat_v5_from_eeprom(self):
        self.hat("0x076e")
        self.assertEqual(self.detect().board, "robot_hat")

    def test_driver_sysfs_without_eeprom(self):
        os.makedirs(self.sysfs)
        self.assertEqual(self.detect().how, "driver sysfs")

    def test_i2c_probe(self):
        self.assertEqual(self.detect(present=(0x14,)).board, "robot_hat")       # Robot HAT v4, no EEPROM
        found = self.detect(present=(0x17,))
        self.assertEqual(found.board, "fusion_hat")
        self.assertIn("driver not loaded", found.note)

    def test_nothing_found_says_why(self):
        found = self.detect()
        self.assertIsNone(found.board)
        self.assertIn("battery", found.describe())
        no_bus = board.detect(device_tree=self.dt, fusion_sysfs=self.sysfs, probe=lambda a: None)
        self.assertIn("not available", no_bus.describe())

    def test_resolve(self):
        self.assertEqual(board.resolve("fusion_hat").how, "config")
        with self.assertRaises(board.BoardError):
            board.resolve("pca9685")
        with self.assertRaises(board.BoardError) as e:
            board.resolve("auto", device_tree=self.dt, fusion_sysfs=self.sysfs, probe=lambda a: False)
        self.assertIn("no servo board", str(e.exception))

    def test_digital_pins_are_the_same_gpios(self):
        self.assertEqual([board.digital_pin(p) for p in ("D0", "d1", "D2", "D3", 5, "6")], [17, 4, 27, 22, 5, 6])
        with self.assertRaises(ValueError):
            board.digital_pin("A4")


class OffsetStoreTest(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.path = os.path.join(self.root, "sub", ".picrawler.config")

    def test_reads_robot_hat_file_and_keeps_other_lines(self):
        os.makedirs(os.path.dirname(self.path))
        with open(self.path, "w") as f:
            f.write("# robot-hat config\nother = 1\npicrawler_servo_offset_list = [1.0, -2.5, 0, 0, 0, 0, "
                    "0, 0, 0, 0, 0, 3]\n")
        store = board.OffsetStore(self.path, "picrawler", 12)
        self.assertEqual(store.load()[:2], [1.0, -2.5])
        self.assertEqual(store.load()[11], 3.0)
        store.save([0.5] * 12)
        with open(self.path) as f:
            text = f.read()
        self.assertIn("other = 1", text)
        self.assertEqual(store.load(), [0.5] * 12)

    def test_missing_or_broken_file_means_zero(self):
        store = board.OffsetStore(self.path, "picrawler", 12)
        self.assertEqual(store.load(), [0.0] * 12)
        store.save([1] * 12)                                    # creates the folder
        self.assertEqual(store.load(), [1.0] * 12)
        self.assertEqual(board.OffsetStore(self.path, "picrawler", 3).load(), [0.0] * 3)   # wrong length


class ServoBankTest(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.store = board.OffsetStore(os.path.join(self.root, "offsets"), "picrawler", 3)
        self.store.save([2, 0, -4])
        self.driver = Recorder()
        self.clock = Clock()

    def bank(self, **kw):
        return board.ServoBank(self.driver, 3, self.store, direction=[1, -1, -1], sleep=self.clock.sleep,
                               clock=self.clock.now, **kw)

    def test_start_one_servo_at_a_time_with_offset_and_direction(self):
        self.bank(init_angles=[10, 10, 10])
        self.assertEqual(self.driver.writes, [(0, 12), (1, -10), (2, -6)])
        self.assertEqual(self.clock.slept, [0.15] * 3)

    def test_move_interpolates_like_robot_hat(self):
        bank = self.bank()
        self.driver.writes.clear()
        bank.servo_move([20, -10, 0], speed=100)               # -9.9*100+1000 = 10 ms -> 428 deg/s limit
        steps = len(self.driver.writes) // 3
        self.assertEqual(steps, int(20 / 428 * 1000 / 10))     # 4 steps of 10 ms
        self.assertEqual([round(p, 6) for p in bank.servo_positions], [20, -10, 0])
        self.assertEqual(self.driver.writes[-3:], [(0, 22), (1, 10), (2, 4)])

    def test_slow_move_takes_its_time(self):
        bank = self.bank()
        self.driver.writes.clear()
        bank.servo_move([10, 0, 0], speed=0)                   # 1000 ms
        self.assertEqual(len(self.driver.writes) // 3, 100)
        self.assertAlmostEqual(self.clock.t, 0.45 + 1.0, places=6)

    def test_no_move_waits_one_step(self):
        bank = self.bank()
        self.driver.writes.clear()
        bank.servo_move([0, 0, 0])
        self.assertEqual(self.driver.writes, [])

    def test_offsets_are_clamped_and_saved(self):
        bank = self.bank()
        bank.set_offset([30, -1, -25])
        self.assertEqual(bank.offset, [20, -1, -20])
        self.assertEqual(self.store.load(), [20.0, -1.0, -20.0])


class FusionHatServosTest(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        for ch in range(12):
            os.makedirs(os.path.join(self.root, "pwm", "pwm%d" % ch))

    def read(self, ch, name):
        with open(os.path.join(self.root, "pwm", "pwm%d" % ch, name)) as f:
            return f.read()

    def test_enables_50_hz_and_writes_pulse_widths(self):
        servos = board.FusionHatServos([9, 10, 11], root=self.root)
        self.assertEqual((self.read(9, "enable"), self.read(9, "period")), ("1", "20000"))
        servos.write(0, 0)
        servos.write(1, -90)
        servos.write(2, 120)                                   # clamped
        self.assertEqual([self.read(c, "duty_cycle") for c in (9, 10, 11)], ["1500", "500", "2500"])

    def test_missing_driver_is_a_board_error(self):
        with self.assertRaises(board.BoardError):
            board.FusionHatServos([0], root=os.path.join(self.root, "nothing"))


class SittingStartTest(unittest.TestCase):

    def test_a_restart_begins_in_the_pose_the_body_ended_in(self):
        from picrawler import Picrawler
        from services.body import pose
        from tests.fake_board import FakeServos
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "body", "pose.json")
            self.assertIsNone(pose.load(path))
            for walk in (None, "forward", "turn left"):      # sits in one of two mirrored poses
                servos = FakeServos()
                crawler = Picrawler(servos=servos)
                if walk:
                    crawler.do_action(walk, 1, 50)
                crawler.do_action("sit", 1, 50)
                self.assertTrue(pose.save(path, servos.servo_positions, crawler.stand_position))
                angles, stand_position = pose.load(path)
                self.assertEqual(stand_position, crawler.stand_position)
                for ended, starts in zip(servos.servo_positions, angles, strict=True):
                    self.assertAlmostEqual(ended, starts, places=2)
                if stand_position == 0:                      # the default without a file
                    for ended, starts in zip(servos.servo_positions, Picrawler.sitting_angles(), strict=True):
                        self.assertAlmostEqual(ended, starts, places=2)

    def test_a_broken_pose_file_is_ignored(self):
        from services.body import pose
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "pose.json")
            for text in ("", "[]", '{"angles": [1, 2], "stand_position": 0}',
                         '{"angles": [%s], "stand_position": 0}' % ", ".join(["200"] * 12)):
                with open(path, "w", encoding="utf-8") as f:
                    f.write(text)
                self.assertIsNone(pose.load(path), text)
            self.assertFalse(pose.save(path, [0] * 12, 0, require_mount=folder))


class PicrawlerOnABankTest(unittest.TestCase):

    def test_crawler_drives_the_bank_and_sets_direction(self):
        from picrawler import Picrawler
        from tests.fake_board import FakeServos
        servos = FakeServos(12)
        crawler = Picrawler(servos=servos)
        self.assertEqual(servos.direction[2], -1)
        crawler.do_step("stand", speed=60)
        self.assertTrue(servos.moves)
        self.assertIs(crawler.servo_positions, servos.servo_positions)   # old attributes still reachable
        crawler.set_offset([1] * 12)
        self.assertEqual(servos.offset, [1] * 12)


class FusionServicesTest(unittest.TestCase):
    """The Fusion HAT+ paths of the services, against a fake sysfs."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)

    def put(self, name, value):
        with open(os.path.join(self.root, name), "w") as f:
            f.write(value)

    def get(self, name):
        with open(os.path.join(self.root, name)) as f:
            return f.read()

    def test_usr_button_and_led(self):
        from services.sensor_hat.__main__ import FusionHat
        hat = FusionHat(pressed_level=0, root=self.root)
        self.put("button", "0\n")
        self.assertEqual(hat.levels(), {"usr": 1})
        self.put("button", "1\n")
        self.assertEqual(hat.levels(), {"usr": 0})       # pressed reads like a pulled-up GPIO
        hat.led(True)
        self.assertEqual(self.get("led"), "1")
        hat.close()
        self.assertEqual(self.get("led"), "0")

    def test_battery_in_microvolts(self):
        from services.body.battery import FusionBattery
        self.put("voltage_now", "7935000\n")
        self.assertAlmostEqual(FusionBattery(os.path.join(self.root, "voltage_now")).read(), 7.935)
        self.put("voltage_now", "7935\n")                # millivolts (early drivers)
        self.assertAlmostEqual(FusionBattery(os.path.join(self.root, "voltage_now")).read(), 7.935)

    def test_speaker_switch(self):
        from services.voice.__main__ import enable_board_speaker
        self.assertTrue(enable_board_speaker("fusion_hat", fusion_root=self.root))
        self.assertEqual(self.get("speaker"), "1")


if __name__ == "__main__":
    unittest.main()
