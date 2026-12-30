import unittest

from picrawler import MoveList
from picrawler.kinematics import clamp_coord, leg_servo_angles, limit_angle

GAITS = ["stand", "sit", "forward", "backward", "turn left", "turn right",
         "turn left angle", "turn right angle", "wave", "push up", "dance",
         "look left", "look right", "look up", "look down", "nod", "shake head", "excited"]


class GaitsTest(unittest.TestCase):

    def test_every_gait_yields_four_leg_frames(self):
        moves = MoveList()
        for name in GAITS:
            frames = moves[name]
            self.assertTrue(frames, name)
            for frame in frames:
                self.assertEqual(len(frame), 4, name)
                for coord in frame:
                    self.assertEqual(len(coord), 3, name)

    def test_walking_gait_prepends_stand_when_sitting(self):
        moves = MoveList()
        self.assertTrue(moves.is_sit())
        with_stand = len(moves["forward"])
        self.assertTrue(moves.is_stand())
        self.assertGreater(with_stand, len(moves["forward"]))

    def test_fold_ends_in_the_calibration_pose_without_dragging_a_hip(self):
        moves = MoveList()
        before = moves["sit"][-1]
        self.assertFalse(moves.ready_state)
        frames = moves["fold"]
        self.assertEqual(frames[-1], [[60, 0, -30]] * 4)
        self.assertTrue(moves.is_sit())
        for frame in frames:
            for old, new in zip(before, frame):
                a, b = leg_servo_angles(old), leg_servo_angles(new)
                self.assertFalse(limit_angle(b)[0], new)
                self.assertGreater(b[0], -70)                    # the knee never folds further than when calibrating
                if abs(a[2] - b[2]) > 1:
                    self.assertGreater(min(old[2], new[2]), -20)  # a hip only turns with its foot up
            self.assertLessEqual(sum(leg[2] > -20 for leg in frame), 1)
            before = frame

    def test_stand_position_swaps_legs(self):
        moves = MoveList()
        moves["stand"]
        first = moves["forward"]
        moves.stand_position = 1
        swapped = moves["forward"]
        self.assertEqual([[f[1], f[0], f[3], f[2]] for f in first], swapped)

    def test_reactions_are_reachable_and_end_standing(self):
        for position in (0, 1):
            moves = MoveList()
            moves["stand"]
            moves.stand_position = position
            stand = moves["stand"][-1]
            for name in ("nod", "shake head", "excited"):
                frames = moves[name]
                self.assertEqual(frames[-1], stand, name)
                for frame in frames:
                    for coord in frame:
                        self.assertEqual([round(v, 6) for v in clamp_coord(coord)], coord, (name, coord))
                        limited, _ = limit_angle(leg_servo_angles(coord))
                        self.assertFalse(limited, (name, coord))
                self.assertTrue(moves.is_stand(), name)

    def test_dance_is_short_and_even(self):
        # every frame takes about 0.3 s at speed 70, whatever its distance
        moves = MoveList()
        list(moves["stand"])
        frames = moves["dance"]
        self.assertLess(len(frames), 110)
        angles = [[a for leg in f for a in limit_angle(leg_servo_angles(leg))[1]] for f in frames]
        jumps = [max(abs(p - q) for p, q in zip(a, b)) for a, b in zip(angles, angles[1:])]
        self.assertLess(max(jumps), 60)

    def test_lookup_rejects_non_gait_names(self):
        moves = MoveList()
        for name in ["__class__", "_x", "nope", "__import__('os')"]:
            with self.assertRaises(AttributeError):
                moves[name]


if __name__ == "__main__":
    unittest.main()
