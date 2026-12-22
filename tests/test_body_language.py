import unittest

from services.agent.body_language import (BECKON, FALL, POINT, POSTURE, SITTING, STANDING, BodyLanguage,
                                          point_target)

FPS = 10.0


def person(**moved):
    """A person facing the camera (aspect 1), shoulders 0.1 apart; moved: index -> (x, y)."""
    pts = {0: (0.5, 0.2), 1: (0.49, 0.19), 2: (0.51, 0.19), 3: (0.48, 0.2), 4: (0.52, 0.2),
           5: (0.55, 0.3), 6: (0.45, 0.3), 7: (0.57, 0.42), 8: (0.43, 0.42), 9: (0.58, 0.52),
           10: (0.42, 0.52), 11: (0.53, 0.55), 12: (0.47, 0.55), 13: (0.53, 0.72), 14: (0.47, 0.72),
           15: (0.53, 0.9), 16: (0.47, 0.9)}
    for key, value in moved.items():
        pts[int(key[1:])] = value
    return [[x, y, 0.9] for x, y in (pts[i] for i in range(17))]


def play(body, frames, start=0.0, **kw):
    events = []
    for i, keypoints in enumerate(frames):
        events += body.feed(keypoints, start + i / FPS, aspect=1.0, **kw)
    return events


POINTING_LEFT_ARM_OUT = person(k7=(0.65, 0.3), k9=(0.75, 0.3))       # on the camera's right, level


class PointTest(unittest.TestCase):

    def test_held_arm_points_and_gives_a_floor_target(self):
        body = BodyLanguage()
        events = play(body, [POINTING_LEFT_ARM_OUT] * 15, person={"bearing_deg": 0.0, "floor_cm": 200.0})
        points = [e for e in events if e["event"] == POINT]
        self.assertEqual(len(points), 1)                      # once, until the arm comes down
        self.assertEqual(points[0]["side"], "right")
        self.assertAlmostEqual(points[0]["bearing_deg"], -56.3, places=1)
        self.assertAlmostEqual(points[0]["distance_cm"], 360.6, places=1)

    def test_a_short_glance_or_a_hanging_arm_is_no_pointing(self):
        self.assertEqual(play(BodyLanguage(), [POINTING_LEFT_ARM_OUT] * 5), [])
        self.assertFalse([e for e in play(BodyLanguage(), [person()] * 20) if e["event"] == POINT])

    def test_again_after_the_arm_came_down(self):
        body = BodyLanguage()
        frames = [POINTING_LEFT_ARM_OUT] * 15 + [person()] * 3 + [POINTING_LEFT_ARM_OUT] * 15
        self.assertEqual(len([e for e in play(body, frames) if e["event"] == POINT]), 2)

    def test_without_a_floor_position_only_the_side(self):
        event = play(BodyLanguage(), [POINTING_LEFT_ARM_OUT] * 15)[0]
        self.assertNotIn("bearing_deg", event)

    def test_pointing_down_shows_a_closer_spot(self):
        far = point_target({"bearing_deg": 0.0, "floor_cm": 100.0}, "left", 5.0)
        near = point_target({"bearing_deg": 0.0, "floor_cm": 100.0}, "left", 60.0)
        self.assertGreater(far[1], near[1])
        self.assertGreater(near[0], 0)                       # to the robot's left
        self.assertIsNone(point_target(None, "left", 10.0))


class BeckonTest(unittest.TestCase):

    def test_forearm_folding_in_and_out(self):
        out = person()
        folded = person(k10=(0.47, 0.36))
        frames = [out, out, folded, folded] * 5
        events = play(BodyLanguage(), frames)
        self.assertEqual([e["event"] for e in events].count(BECKON), 1)
        self.assertEqual(events[0]["arm"], "right")

    def test_a_still_arm_does_not_beckon(self):
        events = play(BodyLanguage(), [person(k10=(0.47, 0.36))] * 20)
        self.assertFalse([e for e in events if e["event"] == BECKON])


LYING = person(k0=(0.2, 0.8), k1=(0.19, 0.79), k2=(0.19, 0.81), k5=(0.3, 0.75), k6=(0.3, 0.85),
               k7=(0.4, 0.75), k8=(0.4, 0.85), k9=(0.48, 0.75), k10=(0.48, 0.85), k11=(0.55, 0.77),
               k12=(0.55, 0.83), k13=(0.7, 0.77), k14=(0.7, 0.83), k15=(0.85, 0.77), k16=(0.85, 0.83))


class FallTest(unittest.TestCase):

    def test_upright_then_lying_is_a_fall(self):
        events = play(BodyLanguage(), [person()] * 10 + [LYING] * 20)
        self.assertEqual([e["event"] for e in events if e["event"] == FALL], [FALL])

    def test_lying_from_the_start_is_no_fall(self):
        self.assertFalse([e for e in play(BodyLanguage(), [LYING] * 30) if e["event"] == FALL])

    def test_a_moment_on_the_floor_is_no_fall(self):
        events = play(BodyLanguage(), [person()] * 10 + [LYING] * 5 + [person()] * 10)
        self.assertFalse([e for e in events if e["event"] == FALL])


class PostureTest(unittest.TestCase):

    def test_sitting_down_and_standing_up(self):
        sitting = person(k13=(0.55, 0.6), k14=(0.45, 0.6), k15=(0.55, 0.8), k16=(0.45, 0.8))
        events = play(BodyLanguage(), [person()] * 15 + [sitting] * 15 + [person()] * 15)
        changes = [(e["posture"], e["was"]) for e in events if e["event"] == POSTURE]
        self.assertEqual(changes, [(STANDING, None), (SITTING, STANDING), (STANDING, SITTING)])


class FacingTest(unittest.TestCase):

    def test_facing_while_the_face_is_seen(self):
        body = BodyLanguage()
        play(body, [person()])
        self.assertTrue(body.facing(0.5))
        self.assertFalse(body.facing(5.0))
        turned = person()
        for i in (0, 1, 2):
            turned[i][2] = 0.1
        other = BodyLanguage()
        play(other, [turned])
        self.assertFalse(other.facing(0.0))


if __name__ == "__main__":
    unittest.main()
