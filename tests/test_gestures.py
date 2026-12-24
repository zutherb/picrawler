import math
import time
import unittest
from unittest import mock

from services.arbiter.arbiter import Arbiter
from services.arbiter.gestures import LEFT_UP, RIGHT_UP, WAVE, Gestures, turns

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None


def person(wrist=(0.38, 0.7), elbow=(0.38, 0.55), score=0.8, shift=0.0):
    """17 COCO keypoints, shoulders 0.16 wide; the right arm is given."""
    points = [[0.5, 0.2], [0.52, 0.18], [0.48, 0.18], [0.54, 0.2], [0.46, 0.2], [0.58, 0.4], [0.42, 0.4],
              [0.62, 0.55], list(elbow), [0.62, 0.7], list(wrist), [0.55, 0.75], [0.45, 0.75],
              [0.55, 0.9], [0.45, 0.9], [0.55, 1.0], [0.45, 1.0]]
    return [[x + shift, y, score] for x, y in points]


def arm_up(t):
    return person(wrist=(0.4, 0.08), elbow=(0.4, 0.25))


def mirrored(points):
    """The same pose with the other arm: x mirrored and left/right swapped."""
    flipped = [[1 - x, y, score] for x, y, score in points]
    return [flipped[0]] + [flipped[i + 1 if i % 2 else i - 1] for i in range(1, 17)]


def left_up(t):
    return mirrored(arm_up(t))


def both_up(t):
    right, left = arm_up(t), left_up(t)
    return [left[i] if i in (7, 9) else p for i, p in enumerate(right)]


def waving(t, top=0.3, width=0.05):
    return person(wrist=(0.36 + width * math.sin(2 * math.pi * 1.5 * t), top), elbow=(0.36, 0.45))


def watch(tracker, pose, seconds, start=0.0, hz=10):
    """All gestures found while `pose(t)` is shown."""
    found = []
    for i in range(int(seconds * hz)):
        gesture = tracker.feed(pose(i / hz), start + i / hz)
        if gesture:
            found.append((gesture, round(i / hz, 1)))
    return found


class GesturesTest(unittest.TestCase):

    def test_arm_up_is_found_once(self):
        found = watch(Gestures(), arm_up, 5)
        self.assertEqual([g for g, _ in found], [RIGHT_UP])
        self.assertLessEqual(found[0][1], 0.8)

    def test_left_and_right_are_the_persons_own(self):
        self.assertEqual([g for g, _ in watch(Gestures(), left_up, 3)], [LEFT_UP])

    def test_both_arms_up_mean_nothing_even_when_one_comes_down_first(self):
        tracker = Gestures()
        self.assertEqual(watch(tracker, both_up, 2), [])
        self.assertEqual(watch(tracker, left_up, 2, start=2), [])
        self.assertEqual(watch(tracker, lambda t: person(), 0.5, start=4), [])
        self.assertEqual([g for g, _ in watch(tracker, left_up, 2, start=4.5)], [LEFT_UP])

    def test_the_second_arm_a_little_later_is_still_both(self):
        self.assertEqual(watch(Gestures(), lambda t: arm_up(t) if t < 0.3 else both_up(t), 2), [])

    def test_waving_beside_and_above_the_head(self):
        for top in (0.3, 0.05):
            self.assertEqual([g for g, _ in watch(Gestures(), lambda t, top=top: waving(t, top), 4)], [WAVE], top)

    def test_the_hand_has_to_come_down_before_the_next_gesture(self):
        tracker = Gestures()
        self.assertEqual(len(watch(tracker, arm_up, 2)), 1)
        self.assertEqual(watch(tracker, waving, 2, start=2), [])
        self.assertEqual(watch(tracker, lambda t: person(), 0.5, start=4), [])
        self.assertEqual([g for g, _ in watch(tracker, waving, 2, start=4.5)], [WAVE])

    def test_ignores_everyday_movement(self):
        cases = {
            "arms down": lambda t: person(),
            "hand at the chin": lambda t: person(wrist=(0.46, 0.3), elbow=(0.4, 0.5)),
            "arms swing": lambda t: person(wrist=(0.38 + 0.06 * math.sin(8 * t), 0.7)),
            "unsure points": lambda t: [[x, y, 0.1] for x, y, _ in arm_up(t)],
            "a small tremor": lambda t: waving(t, width=0.01),
            "nobody": lambda t: [],
        }
        for name, pose in cases.items():
            self.assertEqual(watch(Gestures(), pose, 4), [], name)

    def test_short_reach_up_is_no_gesture(self):
        self.assertEqual(watch(Gestures(), lambda t: arm_up(t) if t < 0.4 else person(), 2), [])

    def test_single_lost_frames_do_not_end_a_wave(self):
        lost = iter(range(1000))
        self.assertEqual([g for g, _ in watch(
            Gestures(), lambda t: waving(t) if next(lost) % 5 else [[0, 0, 0.0]] * 17, 4)], [WAVE])

    def test_a_gap_starts_over(self):
        tracker = Gestures()
        self.assertEqual(watch(tracker, arm_up, 0.5), [])
        self.assertIsNone(tracker.feed(arm_up(0), 3.0))

    def test_malformed_input(self):
        for bad in (None, "x", [1] * 17, [[0.1, 0.2]] * 17, [[0.1, 0.2, "a"]] * 17, [[0.1, 0.2, True]] * 17):
            self.assertIsNone(Gestures().feed(bad, 0.0))

    def test_turns(self):
        self.assertEqual(turns([0, 1, 0, 1, 0], 0.5), 3)
        self.assertEqual(turns([0, 1, 2, 3], 0.5), 0)
        self.assertEqual(turns([0, 0.1, 0, 0.1], 0.5), 0)


class GestureGoalsTest(unittest.TestCase):

    def setUp(self):
        self.sent, self.now = [], 100.0
        self.arbiter = Arbiter(lambda *m: self.sent.append(m), {}, wall=lambda: 1e9, mono=lambda: self.now)
        self.arbiter.on_message("status", {"status": "online"})

    def show(self, pose, seconds):
        for i in range(int(seconds * 10)):
            self.arbiter.on_message("sensor/vision/pose", {"score": 0.8, "keypoints": pose(i / 10)})
            self.arbiter.tick()
            self.now += 0.1

    def actions(self):
        return [(p["name"], p["priority"]) for t, p, *_ in self.sent if t == "cmd/action"]

    def finish(self):
        cmd = [p for t, p, *_ in self.sent if t == "cmd/action"][-1]
        self.arbiter.on_message("state/motion", {"status": "idle", "command_id": cmd["id"]})

    def test_stands_up_and_waves_back(self):
        self.show(arm_up, 2)
        self.assertEqual(self.actions(), [("stand", "goal")])
        self.finish()
        self.show(lambda t: person(), 2)
        self.show(waving, 2)
        self.assertEqual(self.actions(), [("stand", "goal"), ("wave", "goal")])
        self.assertEqual([p["gesture"] for t, p, *_ in self.sent if t == "arbiter/gesture"], [RIGHT_UP, WAVE])

    def test_left_arm_sits_down(self):
        self.show(left_up, 2)
        self.assertEqual(self.actions(), [("sit", "goal")])

    def test_not_while_it_moves_or_somebody_else_drives(self):
        self.arbiter.on_message("state/motion", {"status": "running", "name": "forward", "command_id": "x"})
        self.show(arm_up, 2)
        self.arbiter.on_message("state/motion", {"status": "idle", "command_id": "x"})
        self.arbiter.on_message("agent/status", {"status": "online", "busy": True})
        self.show(arm_up, 2)
        self.assertEqual(self.actions(), [])

    def test_reported_without_a_movement_while_the_body_is_off(self):
        self.arbiter.on_message("status", {"status": "offline"})
        self.show(arm_up, 2)
        self.assertEqual(self.actions(), [])
        found = [p for t, p, *_ in self.sent if t == "arbiter/gesture"]
        self.assertEqual([(p["gesture"], p["action"], p["reason"]) for p in found], [(RIGHT_UP, None, "body is off")])
        self.arbiter.on_message("status", {"status": "online"})
        self.show(arm_up, 2)                              # the hand is still up: not made up for now
        self.assertEqual(self.actions(), [])
        self.show(lambda t: person(), 2)
        self.show(arm_up, 2)
        self.assertEqual(self.actions(), [("stand", "goal")])

    def test_off(self):
        self.arbiter.gestures.enabled = False
        self.show(arm_up, 2)
        self.assertEqual(self.actions(), [])

    def test_an_old_retained_pose_is_ignored(self):
        for _ in range(20):
            self.arbiter.on_message("sensor/vision/pose", {"keypoints": arm_up(0)}, True)
            self.now += 0.1
        self.assertEqual(self.actions(), [])


class FakeBus:
    def __init__(self):
        self.sent, self.status = [], []

    def publish(self, suffix, payload, qos=0, retain=False):
        self.sent.append((suffix, payload))

    def publish_status(self, status, **extra):
        self.status.append(extra)


@unittest.skipIf(np is None, "numpy not installed")
class PoseTest(unittest.TestCase):

    def vision(self, pose_factory=None, mode="off", **pose_cfg):
        from services.vision.__main__ import Vision
        from services.vision.camera import FrameBuffer
        from services.vision.inference import FakeDetector
        return Vision(FakeBus(), None, FrameBuffer(), FakeDetector, {"mode": mode}, {"enabled": False},
                      pose_factory=pose_factory, pose_cfg=pose_cfg)

    def poses(self, vision):
        return sum(t == "sensor/vision/pose" for t, _ in vision.bus.sent)

    def test_looks_for_poses_by_itself_while_a_person_is_seen(self):
        from services.vision.pose import FakePose
        vision, clock = self.vision(FakePose, mode="detect"), [1000.0]
        vision.set_mode("detect")
        with mock.patch.object(time, "monotonic", side_effect=lambda: clock[0]):
            vision.follow_person(None, [])
            self.assertEqual(self.poses(vision), 0)
            self.assertIsNone(vision.bus.status[-1]["pose_ms"])
            vision.follow_person(None, [[0.3, 0.1, 0.7, 1.0]])
            vision.follow_person(None, [[0.3, 0.1, 0.7, 1.0]])     # same moment: rate_hz
            self.assertEqual(self.poses(vision), 1)
            clock[0] += 2                                          # lost for a moment
            vision.follow_person(None, [])
            self.assertEqual(self.poses(vision), 2)
            vision.publish_status()
            self.assertEqual(vision.bus.status[-1]["pose_ms"], 7.0)
            clock[0] += 2                                          # gone
            vision.follow_person(None, [])
            self.assertEqual(self.poses(vision), 2)
            vision.publish_status()
            self.assertIsNone(vision.bus.status[-1]["pose_ms"])

    def test_poses_get_every_frame_while_the_others_take_turns(self):
        from services.vision.pose import FakePose
        vision, now = self.vision(FakePose, mode="detect"), 1000.0
        vision.set_mode("detect")
        self.assertEqual([vision.turn(now + i / 15) for i in range(5)], [(True, True)] * 5)    # nobody there
        turns, last_faces, last_objects = [], 0, 0
        for i in range(150):                                   # 10 s with a person
            now = 1010 + i / 15
            vision._person_at = now
            turns.append(vision.turn(now))
            if turns[-1][0]:
                self.assertTrue(i < 1 or now - last_faces < 0.3)      # blur holds a face for 0.5 s
                last_faces = now
            if turns[-1][1]:
                self.assertTrue(i < 1 or now - last_objects < 0.6)
                last_objects = now
        self.assertTrue(45 <= sum(f for f, _ in turns) <= 70)
        self.assertTrue(25 <= sum(o for _, o in turns) <= 45)
        self.assertLessEqual(sum(f and o for f, o in turns[1:]), 5)

    def test_everybody_stays_blurred_while_poses_are_looked_for(self):
        from services.vision.pose import FakePose
        vision = self.vision(FakePose, mode="detect")
        vision.set_mode("detect")
        people = [[0.0, 0.1, 0.2, 1.0], [0.4, 0.1, 0.6, 1.0]]
        vision.blur.update([], time.monotonic())
        vision.blur.update_people(people, time.monotonic())        # as detect_objects() does
        vision.follow_person(None, people)
        action, boxes = vision.blur.plan(time.monotonic())
        self.assertEqual((action, len(boxes)), ("blur", 3))        # the head from the pose and both people

    def test_automatic_search_can_be_off_or_without_a_model(self):
        from services.vision.pose import FakePose, make_pose
        for factory, cfg in ((FakePose, {"auto": False}), (None, {}), (lambda: make_pose("x.hef", 1.0), {})):
            vision = self.vision(factory, mode="detect", **cfg)
            self.assertTrue(vision.set_mode("detect"))
            vision.follow_person(None, [[0.3, 0.1, 0.7, 1.0]])
            self.assertEqual(self.poses(vision), 0)
            self.assertIsNotNone(vision.detector)

    def test_keypoints_back_in_the_camera_frame(self):
        from services.vision.pose import to_keypoints
        from services.vision.privacy import Letterbox
        box = Letterbox(16 / 9, (192, 192))          # 108 rows of picture, 42 black above and below
        rows = np.array([[0.5, 0.25, 0.9], [42 / 192, 0.0, 0.5], [150 / 192, 1.0, 0.5]], np.float32)
        self.assertEqual(to_keypoints(rows, box), [[0.25, 0.5, 0.9], [0.0, 0.0, 0.5], [1.0, 1.0, 0.5]])

    def test_the_cut_out_person_maps_back_into_the_frame(self):
        from services.vision.pose import Crop, to_keypoints
        # 16:9 picture squeezed to 300 x 300, a white dot at (0.3, 0.6)
        rgb = np.zeros((300, 300, 3), np.uint8)
        rgb[178:183, 88:93] = 255
        crop = Crop([0.2, 0.3, 0.4, 0.9], 16 / 9, (256, 256))
        view = crop(rgb)
        self.assertEqual(view.shape, (256, 256, 3))
        ys, xs = np.nonzero(view[..., 0])
        x, y, _ = to_keypoints([[(ys.mean() + 0.5) / 256, (xs.mean() + 0.5) / 256, 0.9]], crop)[0]
        self.assertAlmostEqual(x, 90.5 / 300, delta=0.004)
        self.assertAlmostEqual(y, 180.5 / 300, delta=0.004)
        # true proportions: 5 x 5 squeezed pixels are 16:9 wide
        self.assertAlmostEqual((np.ptp(xs) + 1) / (np.ptp(ys) + 1), 16 / 9, delta=0.2)

    def test_outside_the_frame_is_black(self):
        from services.vision.pose import Crop
        view = Crop([0.0, 0.0, 0.2, 0.5], 1.0, (64, 64))(np.full((300, 300, 3), 200, np.uint8))
        self.assertEqual((view[0, 0, 0], view[40, 40, 0]), (0, 200))

    def test_follows_one_person(self):
        from services.vision.pose import choose_person
        small, large = [0.1, 0.4, 0.2, 0.9], [0.5, 0.1, 0.9, 1.0]
        self.assertEqual(choose_person([small, large]), large)
        self.assertEqual(choose_person([large, small], last=[0.11, 0.42, 0.22, 0.9]), small)
        self.assertEqual(choose_person([], last=small), small)
        self.assertEqual(choose_person([large], last=small), large)

    def test_the_followed_box_goes_to_the_network(self):
        boxes = []
        pose = mock.Mock(backend="x", tpu=True, estimate=lambda rgb, box: (boxes.append(box), (person(), 5.0))[1])
        vision, clock = self.vision(lambda: pose, mode="detect"), [1000.0]
        vision.set_mode("detect")
        with mock.patch.object(time, "monotonic", side_effect=lambda: clock[0]):
            for people in ([[0.1, 0.4, 0.2, 0.9]], [[0.5, 0.1, 0.9, 1.0], [0.1, 0.4, 0.21, 0.9]], []):
                vision.follow_person(None, people)
                clock[0] += 0.1
            clock[0] += 5                                          # gone: start over with the largest
            vision.follow_person(None, [[0.5, 0.1, 0.9, 1.0], [0.1, 0.4, 0.21, 0.9]])
        self.assertEqual(boxes, [[0.1, 0.4, 0.2, 0.9], [0.1, 0.4, 0.21, 0.9], [0.1, 0.4, 0.21, 0.9],
                                 [0.5, 0.1, 0.9, 1.0]])

    def test_head_is_blurred_in_pose_mode(self):
        from services.vision.pose import FakePose, head_box
        x0, y0, x1, y1 = head_box(person(), 16 / 9)
        for x, y, _ in person()[:5]:
            self.assertTrue(x0 < x < x1 and y0 < y < y1)
        self.assertIsNone(head_box([[0.5, 0.5, 0.1]] * 17, 16 / 9))
        vision = self.vision(FakePose)
        self.assertTrue(vision.set_mode("pose"))
        with mock.patch.object(vision.blur, "update_heads") as update:
            vision.publish_pose(None)
        self.assertEqual(len(update.call_args[0][0]), 1)

    def test_publishes_poses_and_says_so(self):
        from services.vision.pose import FakePose
        vision = self.vision(FakePose, mode="detect")
        self.assertTrue(vision.set_mode("pose"))
        vision.publish_pose(None)
        topic, payload = vision.bus.sent[-1]
        self.assertEqual((topic, len(payload["keypoints"])), ("sensor/vision/pose", 17))
        self.assertGreater(payload["score"], 0.5)
        self.assertEqual((vision.bus.status[-1]["mode"], vision.bus.status[-1]["tpu"]), ("pose", True))

    def test_nobody_there(self):
        vision = self.vision(lambda: mock.Mock(backend="x", tpu=True, estimate=lambda rgb, box: ([[0.5, 0.5, 0.1]] * 17, 5.0)))
        vision.set_mode("pose")
        vision.publish_pose(None)
        self.assertEqual((vision.bus.sent[-1][1]["score"], vision.bus.sent[-1][1]["keypoints"]), (0.0, []))

    def test_without_a_model_the_mode_stays(self):
        from services.vision.pose import make_pose
        for factory, text in ((None, "no pose model configured"), (lambda: make_pose("x.hef", 1.0), "hailo")):
            vision = self.vision(factory, mode="detect")
            self.assertTrue(vision.set_mode("detect"))
            self.assertFalse(vision.set_mode("pose"))
            self.assertEqual(vision.mode, "detect")
            self.assertIn(text, vision.error)

    def test_fake_person_is_understood(self):
        from services.vision.pose import FakePose
        clock = [1000.0]
        with mock.patch.object(time, "monotonic", side_effect=lambda: clock[0]):
            fake, tracker, found = FakePose(), Gestures(), []
            for _ in range(200):
                found.append(tracker.feed(fake.estimate(None)[0], clock[0]))
                clock[0] += 0.1
        self.assertEqual([g for g in found if g], [RIGHT_UP, WAVE])


if __name__ == "__main__":
    unittest.main()
