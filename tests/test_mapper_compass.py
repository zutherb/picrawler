"""The map's heading corrected by the compass: same spot, same way, standing."""
import unittest

from services.mapper.compass import Compass, wrap180
from services.mapper.logic import WorldMapper


def look(compass, pose, north=300.0, seconds=5.0, t=0.0, drift=0.0, still=True, **mag):
    """Stands for a while; north is where the compass sees it, drift what the map's heading is off."""
    x, y, h = pose
    turns = []
    for i in range(int(seconds * 20)):
        msg = dict({"heading_deg": (north - h) % 360.0, "trusted": True}, **mag)
        turn = compass.feed(t + i / 20.0, still, (x, y, h + drift), msg)
        if turn is not None:
            turns.append(turn)
            drift += turn
    return turns


class CompassTest(unittest.TestCase):

    def test_drift_since_the_last_look_is_taken_out(self):
        c = Compass()
        self.assertEqual(look(c, (0, 0, 0)), [])
        turns = look(c, (10, 5, 10), t=100.0, drift=12.0, seconds=30.0)
        self.assertAlmostEqual(turns[0], -6.0)
        self.assertLess(abs(12.0 + sum(turns)), 3.1)

    def test_another_place_has_its_own_north(self):
        c = Compass()
        look(c, (0, 0, 0))
        self.assertEqual(look(c, (200, 0, 0), north=325.0, t=100.0), [])
        self.assertEqual(look(c, (0, 0, 180), north=320.0, t=200.0), [])
        self.assertEqual(len(c.looks), 3)

    def test_ignores_walking_magnets_and_noise(self):
        c = Compass()
        look(c, (0, 0, 0))
        for kwargs in ({"still": False}, {"trusted": False}, {"heading_deg": None}):
            self.assertEqual(look(c, (0, 0, 0), t=100.0, drift=12.0, **kwargs), [])
        self.assertEqual(look(c, (0, 0, 0), t=200.0, drift=2.0), [])
        self.assertEqual(look(c, (0, 0, 0), t=300.0, drift=35.0), [])
        self.assertEqual(c.rejected, 1)

    def test_moves_with_the_map(self):
        c = Compass()
        look(c, (0, 0, 0))
        c.transform(lambda x, y, h=0.0: (x + 100.0, y, (h + 90.0) % 360.0))
        k = c.looks[0]
        self.assertEqual((k["x"], k["h"]), (100.0, 90.0))
        self.assertAlmostEqual(wrap180(k["north"] - 30.0), 0.0)

    def test_the_map_uses_it_only_standing(self):
        t = [0.0]
        m = WorldMapper(lambda *a: None, {}, mono=lambda: t[0], wall=lambda: t[0])
        m.on_message(m.MOTION_TOPIC, {"status": "idle"})

        def stand(yaw, seconds):
            for _ in range(int(seconds * 20)):
                t[0] += 0.05
                m.on_message(m.IMU_TOPIC, {"yaw": yaw, "tilt": 0.0, "mag": {"heading_deg": 300.0, "trusted": True}})
        stand(0.0, 7.0)
        m.pose.heading = 10.0                       # drifted meanwhile; the robot faces the same way
        stand(0.0, 7.0)
        self.assertAlmostEqual(m.pose.heading, 5.0, 1)
        self.assertEqual(m.corrections["compass"], 1)


if __name__ == "__main__":
    unittest.main()
