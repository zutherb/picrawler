import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

from services.cli import powertest as pt
from services.cli.__main__ import parser


class Robot:
    """3 W Pi, 2.5 W card, converter 94 %, the Pi's own regulators 88 %."""

    def __init__(self, works=True):
        self.on, self.cores, self.seen, self.works, self.calls = True, 0, 0, works, []

    def active(self):
        return self.on

    def service(self, verb):
        self.on = verb == "start"
        self.calls.append(verb)

    def sleep(self, seconds):
        pass

    def fact(self, suffix):
        awake = self.on and self.seen and self.works
        return {"status": "online", "resting": not awake, "inferences_hz": 30.0 if awake else 0.0, "accelerator": "Hailo-10H"}

    def measure(self, seconds):
        pi = 3.0 + 1.0 * self.cores + (1.2 if self.on else 0.0)
        return (pi / 0.88 + (2.5 if self.on else 0.0) + 1.0) / 0.94, pi

    @contextlib.contextmanager
    def busy_cores(self, n=2):
        self.cores = n
        yield
        self.cores = 0

    @contextlib.contextmanager
    def watching(self):
        self.seen = 1
        yield
        self.seen = 0


class PowerTest(unittest.TestCase):

    def test_finds_the_card_behind_the_processor(self):
        robot, lines = Robot(), []
        rounds = pt.run(robot, rounds=2, out=lines.append)
        for r in rounds:
            self.assertAlmostEqual(pt.card_watts(r["rest"], r["cpu"], r["vision"])[0], 2.5)
        self.assertIn("Hailo-10H and camera       2.50 W", "\n".join(lines))
        self.assertTrue(robot.on)

    def test_vision_comes_back_when_the_test_fails(self):
        robot = Robot(works=False)
        with self.assertRaises(pt.Refused):
            pt.run(robot, out=lambda line: None)
        self.assertEqual((robot.on, robot.calls[-1]), (True, "start"))

    def test_refuses_what_says_nothing(self):
        good = {"a": 0.8, "w": 6.0}
        self.assertEqual(pt.check([good, dict(good, w=8.0)], [3.0, 4.0], {}), (7.0, 3.5))
        for readings, pi, motion in (([], [3.0], {}), ([dict(good, w=None)], [3.0], {}), ([dict(good, a=-1.0)], [3.0], {}),
                                     ([good], [], {}), ([good], [3.0], {"status": "running"})):
            with self.assertRaises(pt.Refused):
                pt.check(readings, pi, motion)
        with self.assertRaises(pt.Refused):
            pt.card_watts((6.0, 3.0), (6.1, 3.1), (9.0, 4.0))

    def test_the_real_bench_reads_sensor_and_pi(self):
        session = SimpleNamespace(handlers=[], facts=SimpleNamespace(get=lambda suffix: None))
        bench = pt.Bench(session)

        def second(_):
            session.handlers[0](pt.READING, {"a": 0.8, "w": 6.0}, False)
        with mock.patch.object(pt.batterylog, "_vcgencmd", return_value="A_A current(0)=2.0A\nA_V volt(1)=1.5V"), \
                mock.patch.object(pt.time, "sleep", second), mock.patch.object(pt.time, "monotonic", side_effect=[0, 0, 1, 2, 3]):
            self.assertEqual(bench.measure(2.5), (6.0, 3.0))

    def test_command(self):
        args = parser().parse_args(["test", "power", "--rounds", "2"])
        self.assertEqual((args.what, args.rounds), ("power", 2))


if __name__ == "__main__":
    unittest.main()
