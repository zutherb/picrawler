"""Mapper across restarts: store, quiet step calibration, places, Wi-Fi veto."""
import os
import tempfile
import unittest

from services.mapper import wifi
from services.mapper.logic import WorldMapper
from services.mapper.places import LoopCloser, Places, Recognizer, rigid_transform, shifted_similarity
from services.mapper.store import MapperStore


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


class MemoryStore:
    def __init__(self, data=None):
        self.data, self.error, self.saves = data or {}, None, 0

    def load(self):
        return dict(self.data)

    def save(self, data):
        self.data, self.saves = dict(data), self.saves + 1
        return True


def view(seed, n=768):
    """A made-up place descriptor."""
    import random
    rnd = random.Random(seed)
    return [rnd.randint(-127, 127) for _ in range(n)]


class StoreTest(unittest.TestCase):

    def test_round_trip_and_nothing_without_the_mount(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "mapper", "state.json")
            store = MapperStore(path, require_mount="/nvme", ismount=lambda p: True)
            self.assertTrue(store.save({"step_cm": 4.2}))
            self.assertEqual(store.load()["step_cm"], 4.2)
            off = MapperStore(path, require_mount="/nvme", ismount=lambda p: False)
            self.assertFalse(off.save({"step_cm": 9}))
            self.assertEqual(off.load(), {})
            self.assertIn("not mounted", off.error)
            self.assertEqual(store.load()["step_cm"], 4.2)        # untouched

    def test_broken_file_is_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "state.json")
            with open(path, "w") as f:
                f.write("{not json")
            store = MapperStore(path)
            self.assertEqual(store.load(), {})
            self.assertIn("could not read", store.error)


class QuietCalibrationTest(unittest.TestCase):

    def setUp(self):
        self.mono = Clock(100.0)
        self.store = MemoryStore()
        self.m = WorldMapper(lambda *a: None, {"step_cm": 5.0, "save_s": 0.0}, mono=self.mono,
                             wall=Clock(1.7e9), store=self.store)
        self.m.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})
        self.m.on_message("state/motion", {"status": "idle"})

    def echoes(self, cm, seconds, every=0.1):
        for _ in range(int(seconds / every)):
            self.mono.t += every
            self.m.on_message("sensor/ultrasonic/distance", {"cm": cm})
            self.m.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})

    def walk(self, name, steps, cmd_id, duration=3.0):
        self.m.on_message("cmd/action", {"id": cmd_id, "name": name, "steps": steps, "speed": 50})
        self.m.on_message("state/motion", {"status": "running", "command_id": cmd_id})
        self.mono.t += duration
        self.m.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})
        self.m.on_message("state/motion", {"status": "idle", "command_id": cmd_id})

    def test_standing_echoes_around_a_walk_teach_the_step(self):
        self.echoes(100.0, 1.5)
        self.walk("forward", 6, "a")
        self.echoes(73.0, 2.0)                                   # 27 cm in 6 steps: 4.5 cm
        self.m.tick()
        self.assertAlmostEqual(self.m.pose.step_cm, 4.75)          # halfway from 5.0 (CAL_GAIN)
        self.assertEqual(self.m.calibrations, 1)
        self.assertEqual(self.store.data["step_cm"], 4.75)        # saved
        self.assertEqual(self.store.data["calibrations"], 1)

    def test_unsteady_or_short_walks_teach_nothing(self):
        self.echoes(100.0, 1.5)
        self.walk("forward", 2, "a")                              # too few steps
        self.echoes(91.0, 2.0)
        self.m.tick()
        for k in range(15):                                       # a moving target before the walk
            self.mono.t += 0.1
            self.m.on_message("sensor/ultrasonic/distance", {"cm": 90.0 + (k % 2) * 5})
        self.walk("forward", 6, "b")
        self.echoes(63.0, 2.0)
        self.m.tick()
        self.assertEqual((self.m.pose.step_cm, self.m.calibrations), (5.0, 0))

    def test_learned_step_comes_back_after_a_restart(self):
        store = MemoryStore({"step_cm": 4.1, "calibrations": 7, "version": 1})
        m = WorldMapper(lambda *a: None, {"step_cm": 5.0}, mono=self.mono, store=store)
        self.assertEqual((m.pose.step_cm, m.calibrations), (4.1, 7))


class PlacesTest(unittest.TestCase):

    def test_recognized_after_three_agreeing_views(self):
        places = Places()
        places.add(0, 0, 0, view(1))
        places.add(200, 0, 90, view(2))
        r = Recognizer(places)
        self.assertIsNone(r.feed(view(1)))
        self.assertIsNone(r.feed(view(1)))
        self.assertEqual(r.feed(view(1))["x"], 0)
        self.assertIsNone(r.feed(view(3)))                        # unknown view: nothing

    def test_wifi_vetoes_a_camera_match_from_another_room(self):
        here = {"a": 70, "b": 50, "c": 30}
        places = Places()
        places.add(0, 0, 0, view(1), fingerprint={"x": 70, "y": 60, "z": 40})
        r = Recognizer(places)
        for _ in range(3):
            self.assertIsNone(r.feed(view(1), here))
        self.assertEqual(r.vetoed, 3)
        self.assertIsNotNone([r.feed(view(1), {"x": 65, "y": 55, "z": 45}) for _ in range(3)][-1])

    def test_shift_tolerant_similarity(self):
        a = [((r * 7 + c * 3) % 17) - 8 for r in range(24) for c in range(32)]
        shifted = [a[r * 32 + min(31, c + 1)] for r in range(24) for c in range(32)]
        self.assertGreater(shifted_similarity(a, shifted), 0.95)

    def test_rigid_transform(self):
        f = rigid_transform((10.0, 0.0, 0.0), (0.0, 50.0, 90.0))
        x, y, h = f(10.0, 20.0, 0.0)                              # 20 cm ahead of the crawler...
        self.assertAlmostEqual(x, -20.0)                          # ...is 20 cm to its left after a quarter turn
        self.assertAlmostEqual(y, 50.0)
        self.assertEqual(h, 90.0)


class RejoinTest(unittest.TestCase):

    def test_a_restart_continues_the_saved_map_once_a_place_is_seen(self):
        mono = Clock(0.0)
        store = MemoryStore()
        first = WorldMapper(lambda *a: None, {"save_s": 0.0}, mono=mono, store=store)
        first.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})
        first.on_message("state/motion", {"status": "idle"})
        first.pose.x, first.pose.y = 40.0, 80.0
        first.grid.cells[(8, 30)] = 2.0                           # a wall cell
        mono.t += 2.0
        first.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})
        first.on_message("sensor/vision/place", {"desc": view(5)})
        first.tick()
        self.assertEqual(len(store.data["places"]), 1)

        second = WorldMapper(lambda *a: None, {"save_s": 0.0}, mono=mono, store=store)
        second.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})
        second.on_message("state/motion", {"status": "idle"})
        mono.t += 2.0
        for _ in range(3):
            second.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})
            second.on_message("sensor/vision/place", {"desc": view(5)})
        self.assertTrue(second.joined)
        self.assertEqual((second.pose.x, second.pose.y), (40.0, 80.0))
        self.assertEqual(second.grid.cells[(8, 30)], 2.0)
        self.assertEqual(second.payload()["saved_map"], "joined")

    def test_an_unrecognized_session_does_not_overwrite_the_saved_map(self):
        mono = Clock(0.0)
        saved = {"version": 1, "cell_cm": 5.0, "cells": [[1, 1, 2.0]],
                 "places": [{"x": 0, "y": 0, "h": 0, "d": view(5)}]}
        store = MemoryStore(dict(saved))
        m = WorldMapper(lambda *a: None, {"save_s": 0.0, "forget_after_s": 100.0}, mono=mono, store=store)
        m.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})
        m.tick()
        m.grid.cells[(9, 9)] = 2.0
        m.save()
        self.assertEqual(store.data["cells"], [[1, 1, 2.0]])
        mono.t += 101.0
        m.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})
        m.save()
        self.assertEqual(store.data["cells"], [[9, 9, 2.0]])      # never recognized: a new place


class LoopTest(unittest.TestCase):

    def setUp(self):
        self.mono = Clock(0.0)
        self.m = WorldMapper(lambda *a: None, {}, mono=self.mono)
        self.m.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})
        self.m.on_message("state/motion", {"status": "idle"})

    def look(self, desc, times=1):
        for _ in range(times):
            self.mono.t += 2.0
            self.m.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})
            self.m.on_message("sensor/vision/place", {"desc": desc})

    def test_back_at_an_early_place_the_drift_is_taken_out(self):
        self.look(view(7))                                         # kept at (0, 0)
        p = self.m.pose
        p.x, p.y, p.distance = 120.0, 60.0, 250.0                  # walked away
        self.look(view(8))
        p.x, p.y, p.distance = 18.0, -12.0, 520.0                  # back, but dead reckoning drifted
        self.look(view(7), times=3)
        self.assertEqual((p.x, p.y), (0.0, 0.0))
        self.assertEqual(self.m.corrections["loop"], 1)
        self.assertEqual((self.m.last_loop["dx_cm"], self.m.last_loop["dy_cm"]), (-18.0, 12.0))

    def test_too_recent_or_too_far_off_is_no_loop(self):
        self.look(view(7))
        p = self.m.pose
        p.x, p.y, p.distance = 20.0, 0.0, 100.0                    # not far enough along the way
        self.look(view(7), times=3)
        self.assertNotIn("loop", self.m.corrections)
        p.x, p.y, p.distance = 400.0, 0.0, 900.0                   # the same view 4 m away: not drift
        self.look(view(7), times=3)
        self.assertNotIn("loop", self.m.corrections)
        self.assertEqual(self.m.loops.rejected, 1)

    def test_closer_alone(self):
        places = Places()
        places.add(0, 0, 0, view(1), odometer=0.0)
        closer = LoopCloser(min_travel_cm=300.0)
        hits = [closer.feed(places, view(1), 400.0, (10.0, 0.0, 3.0)) for _ in range(3)]
        self.assertEqual(hits[:2], [None, None])
        self.assertEqual((hits[2]["x"], hits[2]["y"]), (0, 0))


class WifiTest(unittest.TestCase):

    def test_parse_and_compare(self):
        text = "AA\\:BB\\:CC\\:DD\\:EE\\:01:72\nAA\\:BB\\:CC\\:DD\\:EE\\:02:40\nAA\\:BB\\:CC\\:DD\\:EE\\:03:15\njunk\n"
        fp = wifi.parse_nmcli(text)
        self.assertEqual(sorted(fp.values()), [15, 40, 72])
        self.assertNotIn("aa:bb:cc:dd:ee:01", "".join(fp))        # hashed
        self.assertAlmostEqual(wifi.similarity(fp, fp), 1.0)
        self.assertIsNone(wifi.similarity(fp, {"x": 50}))         # too few access points: no opinion

    def test_read_survives_a_missing_nmcli(self):
        def missing(*a, **kw):
            raise FileNotFoundError("nmcli")
        self.assertIsNone(wifi.read(run=missing))


class PlaceDescriptorTest(unittest.TestCase):

    def test_shape_and_flat_frame(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")
        from services.vision.place import descriptor
        rng = np.random.default_rng(3)
        d = descriptor(rng.integers(0, 256, (300, 300, 3), dtype=np.uint8))
        self.assertEqual(len(d), 32 * 24)
        self.assertTrue(all(-127 <= v <= 127 for v in d))
        self.assertEqual(set(descriptor(np.full((300, 300, 3), 90, np.uint8))), {0})


if __name__ == "__main__":
    unittest.main()
