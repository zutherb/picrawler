import threading
import unittest
from unittest import mock

from tests import fake_board

fake_board.install()

from picrawler import MoveList, Picrawler  # noqa: E402
from picrawler.executor import POSE_SPEED, Command, MotionExecutor, Priority  # noqa: E402


class GatedCrawler:
    """Wraps a Picrawler so each frame blocks until the test releases it."""

    def __init__(self):
        with mock.patch("time.sleep"):
            self.real = Picrawler()
        self.step_list = self.real.step_list
        self.frames = []
        self.entered = threading.Semaphore(0)
        self.release = threading.Semaphore(0)
        self.fail = False

    @property
    def folded(self):
        return self.real.folded

    @property
    def current_coord(self):
        return self.real.current_coord

    def iter_action(self, name, steps=1):
        return self.real.iter_action(name, steps)

    def do_step(self, frame, speed=50):
        self.entered.release()
        self.release.acquire()
        if self.fail:
            raise RuntimeError("servo bus error")
        self.frames.append((frame, speed))
        return self.real.do_step(frame, speed)

    def current_step_all_leg_value(self):
        return self.real.current_step_all_leg_value()

    def wait_frame(self):
        assert self.entered.acquire(timeout=2), "no frame started"

    def run_frames(self, n):
        for _ in range(n):
            self.release.release()


class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class ExecutorTest(unittest.TestCase):

    def setUp(self):
        self.crawler = GatedCrawler()
        self.clock = FakeClock()
        self.states = []
        self.ex = MotionExecutor(self.crawler, on_state=self.states.append, queue_max=3,
                                 lockout_s=1.0, clock=self.clock)
        quiet = mock.patch("picrawler.executor.traceback.print_exc")
        quiet.start()
        self.addCleanup(quiet.stop)
        self.ex.start()

    def tearDown(self):
        self.crawler.run_frames(100)
        self.ex.shutdown(sit=False, timeout=2)

    def finish(self):
        self.crawler.run_frames(100)
        self.assertTrue(self.ex.wait_idle(2))

    def test_runs_all_frames_of_an_action_in_order(self):
        expected = list(self.make_reference().iter_action("forward", 2))
        self.assertTrue(self.ex.submit(Command("action", "forward", steps=2, speed=70, id="a")))
        self.finish()
        self.assertEqual([f for f, _ in self.crawler.frames], expected)
        speeds = [s for _, s in self.crawler.frames]
        self.assertEqual(sorted(set(speeds)), [POSE_SPEED, 70])       # it stands up first
        self.assertEqual(speeds, sorted(speeds))
        self.assertEqual(self.ex.state.status, "idle")
        self.assertIn("running", [s.status for s in self.states])

    def test_same_priority_is_queued(self):
        self.ex.submit(Command("frame", frame=[[50, 50, -50]] * 4, id="1"))
        self.ex.submit(Command("frame", frame=[[60, 40, -50]] * 4, id="2"))
        self.finish()
        self.assertEqual([f for f, _ in self.crawler.frames], [[[50, 50, -50]] * 4, [[60, 40, -50]] * 4])

    def test_queue_limit(self):
        self.ex.submit(Command("action", "forward", id="running"))
        self.crawler.wait_frame()
        results = [self.ex.submit(Command("action", "forward", id=str(i))) for i in range(4)]
        self.assertEqual(results, [True, True, True, False])

    def test_higher_priority_preempts_between_frames_and_drops_lower(self):
        self.ex.submit(Command("action", "forward", steps=3, id="goal"))
        self.ex.submit(Command("action", "backward", id="goal2"))
        self.crawler.wait_frame()
        self.assertTrue(self.ex.submit(Command("action", "wave", priority=Priority.REFLEX, id="reflex")))
        self.crawler.run_frames(1)           # finish the frame that was in progress
        self.crawler.wait_frame()            # next frame already belongs to the reflex
        self.assertEqual(self.ex.state.command_id, "reflex")
        self.finish()
        ran = [s.command_id for s in self.states if s.status == "running"]
        self.assertEqual(sorted(set(ran)), ["goal", "reflex"])
        self.assertNotIn("goal2", [s.command_id for s in self.states])

    def test_stop_aborts_and_locks_out_lower_priorities(self):
        self.ex.submit(Command("action", "forward", steps=5, id="goal"))
        self.crawler.wait_frame()
        self.ex.stop()
        self.crawler.run_frames(1)
        self.assertTrue(self.ex.wait_idle(2))
        self.assertEqual(len(self.crawler.frames), 1)
        self.assertIn("stopping", [s.status for s in self.states])

        self.assertFalse(self.ex.submit(Command("action", "forward", id="too-early")))
        self.assertFalse(self.ex.submit(Command("action", "wave", priority=Priority.REFLEX)))
        self.clock.t += 1.1
        self.assertTrue(self.ex.submit(Command("action", "forward", id="later")))

    def test_lower_priority_rejected_while_higher_runs(self):
        self.ex.submit(Command("action", "wave", priority=Priority.REFLEX))
        self.crawler.wait_frame()
        self.assertFalse(self.ex.submit(Command("action", "forward")))

    def test_stop_with_sit(self):
        self.ex.stop(sit=True)
        self.finish()
        self.assertEqual([f for f, _ in self.crawler.frames], self.crawler.step_list["sit"])

    def test_error_is_reported_and_worker_survives(self):
        self.crawler.fail = True
        self.ex.submit(Command("action", "forward", id="bad"))
        self.ex.submit(Command("action", "forward", id="dropped"))
        self.crawler.run_frames(1)
        self.assertTrue(self.ex.wait_idle(2))
        errors = [s for s in self.states if s.status == "error"]
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0].command_id, "bad")
        self.assertIn("servo bus error", errors[0].error)

        self.crawler.fail = False
        self.assertTrue(self.ex.submit(Command("frame", frame=[[50, 50, -50]] * 4)))
        self.finish()
        self.assertEqual(len(self.crawler.frames), 1)

    def test_unknown_action_is_an_error_not_a_crash(self):
        self.ex.submit(Command("action", "__import__", id="x"))
        self.assertTrue(self.ex.wait_idle(2))
        self.assertTrue(any(s.status == "error" and "KeyError" in s.error for s in self.states))

    def test_shutdown_sits_and_reports_offline(self):
        self.ex.submit(Command("action", "forward", steps=5))
        self.crawler.wait_frame()
        self.crawler.run_frames(100)
        self.ex.shutdown(sit=True, timeout=2)
        self.assertEqual(self.crawler.frames[-len(self.crawler.step_list["sit"]):],
                         [(f, POSE_SPEED) for f in self.crawler.step_list["sit"]])
        self.assertEqual(self.ex.state.status, "offline")
        self.assertFalse(self.ex.submit(Command("action", "forward")))

    def test_shutdown_folds_after_sitting(self):
        self.ex.submit(Command("action", "forward", steps=5))
        self.crawler.wait_frame()
        self.crawler.run_frames(100)
        self.ex.shutdown(sit=True, fold=True, timeout=2)
        steps = self.crawler.step_list["sit"] + self.crawler.step_list["fold"]
        self.assertEqual([f for f, _ in self.crawler.frames[-len(steps):]], steps)
        self.assertEqual(self.ex.state.status, "offline")

    def test_fold_is_slow_whatever_was_asked_for(self):
        self.ex.submit(Command("action", "fold", speed=90))
        self.finish()
        self.assertTrue(self.crawler.frames)
        self.assertEqual({speed for _, speed in self.crawler.frames}, {40})

    def test_policy_gait_stands_up_first_after_fold(self):
        stance = [[45, 45, -50]] * 4

        class Walker:
            def handles(self, name):
                return name == "forward"

            def frames(self, cmd):
                yield stance, 70

        self.ex._walker = Walker()
        self.ex.submit(Command("action", "fold"))
        self.finish()
        folded = len(self.crawler.frames)
        self.ex.submit(Command("action", "forward"))
        self.finish()
        after = [f for f, _ in self.crawler.frames[folded:]]
        self.assertEqual(after, MoveList()["stand"] + [stance])
        self.ex.submit(Command("action", "forward"))
        self.finish()
        self.assertEqual(len(self.crawler.frames), folded + len(after) + 1)      # only once

    def test_legs_and_finished_command_reported(self):
        self.ex.submit(Command("frame", frame=[[50, 50, -50]] * 4, id="f"))
        self.finish()
        self.assertEqual(self.ex.state.legs, [[50, 50, -50]] * 4)
        self.assertEqual((self.ex.state.status, self.ex.state.command_id), ("idle", "f"))

    @staticmethod
    def make_reference():
        with mock.patch("time.sleep"):
            return Picrawler()


class IterActionTest(unittest.TestCase):

    def setUp(self):
        with mock.patch("time.sleep"):
            self.a = Picrawler()
            self.b = Picrawler()

    def test_do_action_matches_iter_action(self):
        frames = list(self.a.iter_action("forward", 3))
        self.b.do_action("forward", 3, 60)
        self.assertEqual(len(self.b.moves), len(frames))
        self.assertEqual(self.a.stand_position, self.b.stand_position)

    def test_unknown_name_raises_immediately(self):
        with self.assertRaises(KeyError):
            self.a.iter_action("_private")
        with self.assertRaises(KeyError):
            self.a.iter_action("nope")


if __name__ == "__main__":
    unittest.main()


class PoseTest(unittest.TestCase):
    """Lifting and lowering the body takes the most current: slowly, and no crouch in between."""

    def run_commands(self, *commands):
        crawler = GatedCrawler()
        crawler.run_frames(500)
        ex = MotionExecutor(crawler)
        ex.start()
        try:
            for cmd in commands:
                crawler.frames.clear()
                self.assertTrue(ex.submit(cmd))
                self.assertTrue(ex.wait_idle(2))
        finally:
            ex.shutdown(sit=False, timeout=2)
        return crawler.frames

    def test_stands_up_slowly(self):
        frames = self.run_commands(Command("action", "stand", speed=90))
        self.assertEqual([frame[0][2] for frame, _ in frames], [MoveList.Z_DEFAULT * part for part in (0.35, 0.55, 0.75, 0.9, 1.0)])
        self.assertEqual({speed for _, speed in frames}, {POSE_SPEED})

    def test_a_gait_from_sitting_is_slow_until_the_body_is_up(self):
        frames = self.run_commands(Command("action", "forward", speed=80))
        self.assertEqual({speed for _, speed in frames[:5]}, {POSE_SPEED})
        self.assertEqual({speed for _, speed in frames[5:]}, {80})

    def test_standing_again_does_not_crouch(self):
        frames = self.run_commands(Command("action", "forward"), Command("action", "stand"))
        self.assertEqual(len(frames), 1)
        self.assertEqual([foot[2] for foot in frames[0][0]], [MoveList.Z_DEFAULT] * 4)

    def test_sits_down_straight_before_the_legs_turn(self):
        for sit in (Command("sit", speed=80), Command("action", "sit", speed=80)):
            frames = self.run_commands(Command("action", "stand"), sit)
            self.assertEqual(len(frames), 2)
            self.assertEqual({speed for _, speed in frames}, {POSE_SPEED})
            self.assertEqual([foot[:2] for foot in frames[0][0]], [foot[:2] for foot in MoveList()["stand"][-1]])
            self.assertEqual([foot[2] for foot in frames[0][0]], [MoveList.Z_UP] * 4)


class ListWalker:
    """Frames with their own speed for "forward" only."""

    def __init__(self, crawler):
        with mock.patch("time.sleep"):
            crawler.real.do_action("stand")
        self.frame = crawler.real.current_step_all_leg_value()

    def handles(self, name):
        return name == "forward"

    def frames(self, cmd):
        for _ in range(3):
            yield self.frame, 100


class IsUpTest(unittest.TestCase):

    def test_knows_whether_it_stands(self):
        crawler = GatedCrawler()
        crawler.run_frames(500)
        ex = MotionExecutor(crawler)
        ex.start()
        try:
            for name, up in (("stand", True), ("sit", False), ("stand", True), ("fold", False)):
                ex.submit(Command("action", name=name))
                self.assertTrue(ex.wait_idle(10))
                self.assertEqual(ex.is_up(), up, name)
        finally:
            ex.shutdown(sit=False)


class WalkerTest(unittest.TestCase):

    def test_walker_frames_replace_the_gait_with_their_own_speed(self):
        crawler = GatedCrawler()
        executor = MotionExecutor(crawler, walker=ListWalker(crawler))
        executor.start()
        try:
            executor.submit(Command("action", name="forward", steps=1, speed=40))
            for _ in range(3):
                crawler.wait_frame()
                crawler.release.release()
            self.assertTrue(executor.wait_idle(timeout=2))
            self.assertEqual([speed for _, speed in crawler.frames], [100, 100, 100])
        finally:
            executor.shutdown(sit=False)
