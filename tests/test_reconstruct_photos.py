"""deploy/reconstruct: photo sets and the geometry of the COLMAP reconstruction (no GPU, no COLMAP)."""
import io
import json
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "deploy", "reconstruct"))

import photo_sets
from photo_sets import MIN_PHOTOS, TOOLS, PhotoSets, PhotoTools, Refused, read_json, write_json

try:
    import numpy as np
    import photogrammetry
except ImportError:
    np = None

JPEG = b"\xff\xd8\xff\xe0" + b"x" * 100


class Process:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code


class PhotoSetsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root, self.jobs, self.free, self.pids = os.path.join(folder.name, "sets"), [], 10 ** 12, set()
        self.sets = self.make()

    def make(self):
        def start(directory):
            self.jobs.append((directory, Process()))
            return self.jobs[-1][1]
        return PhotoSets(self.root, start=start, alive=lambda pid: pid in self.pids, free=lambda path: self.free)

    def add(self, set_id, name="a.jpg", data=JPEG, length=None):
        return self.sets.add(set_id, name, len(data) if length is None else length, io.BytesIO(data).read)

    def filled(self, count=MIN_PHOTOS):
        set_id = self.sets.create()
        for k in range(count):
            self.add(set_id, "%02d.jpg" % k)
        return set_id

    def state(self, set_id, **values):
        path = os.path.join(self.root, set_id, "status.json")
        write_json(path, dict(read_json(path), **values))

    def test_upload_counts_and_replaces(self):
        set_id = self.sets.create()
        self.assertEqual(self.add(set_id, "a.jpg"), 1)
        self.assertEqual(self.add(set_id, "b.PNG", b"\x89PNG\r\n\x1a\n123"), 2)
        self.assertEqual(self.add(set_id, "a.jpg"), 2)
        self.assertEqual(self.sets.status(set_id), {"state": "uploading", "photos": 2})

    def test_bad_names_never_leave_the_folder(self):
        set_id = self.sets.create()
        for name in ("../a.jpg", "a/b.jpg", "..", ".jpg", ".hidden.jpg", "a.ply", "a.jpg\n", "a b.jpg", "x" * 90 + ".jpg", ""):
            with self.assertRaises(Refused, msg=name):
                self.add(set_id, name)
        self.assertEqual(os.listdir(os.path.join(self.root, set_id, "photos")), [])

    def test_unknown_or_malformed_ids(self):
        for set_id in ("0" * 32, "..", "", None, "../" + "0" * 29, "0" * 32 + "\n"):
            with self.assertRaises(Refused):
                self.sets.status(set_id)

    def test_wrong_content_size_and_cut_off_leave_nothing(self):
        set_id = self.sets.create()
        for data, length in ((b"<html>", None), (JPEG, len(JPEG) + 5), (b"", 0), (JPEG, photo_sets.MAX_PHOTO_BYTES + 1), (JPEG, -1)):
            with self.assertRaises(Refused):
                self.add(set_id, "a.jpg", data, length)
        self.assertEqual(os.listdir(os.path.join(self.root, set_id)), ["photos"])
        self.assertEqual(self.sets.photos(set_id), [])

    def test_limits(self):
        set_id = self.filled(3)
        old, photo_sets.MAX_PHOTOS = photo_sets.MAX_PHOTOS, 3
        self.addCleanup(setattr, photo_sets, "MAX_PHOTOS", old)
        with self.assertRaises(Refused):
            self.add(set_id, "more.jpg")
        self.add(set_id, "00.jpg")                        # replacing still works
        self.free = 0
        with self.assertRaises(Refused):
            self.add(set_id, "00.jpg")
        with self.assertRaises(Refused):
            self.sets.create()

    def test_start_needs_enough_photos_and_closes_the_set(self):
        with self.assertRaises(Refused):
            self.sets.start(self.filled(MIN_PHOTOS - 1))
        set_id = self.filled()
        self.assertEqual(self.sets.start(set_id, "me", False, 1.5), MIN_PHOTOS)
        self.assertEqual(read_json(os.path.join(self.root, set_id, "options.json")),
                         {"credit": "me", "remove_ground": False, "crop": 1.5})
        with self.assertRaises(Refused):
            self.add(set_id, "late.jpg")
        with self.assertRaises(Refused):
            self.sets.start(set_id)
        self.assertEqual(len(self.jobs), 1)

    def test_one_job_at_a_time(self):
        first, second = self.filled(), self.filled()
        self.sets.start(first)
        with self.assertRaisesRegex(Refused, "Another"):
            self.sets.start(second)
        self.state(first, state="done")
        self.jobs[0][1].code = 0
        self.sets.start(second)

    def test_a_dead_job_is_failed_and_can_be_repeated(self):
        set_id = self.filled()
        self.sets.start(set_id)
        self.state(set_id, step="computing depth maps")
        self.jobs[0][1].code = -9
        state = self.sets.status(set_id)
        self.assertEqual(state["state"], "failed")
        self.assertIn("computing depth maps", state["error"])
        self.sets.start(set_id)
        self.assertEqual(self.sets.status(set_id)["state"], "running")

    def test_a_job_survives_a_server_restart(self):
        set_id = self.filled()
        self.sets.start(set_id)
        self.state(set_id, pid=77)
        self.pids.add(77)
        self.sets = self.make()
        self.assertEqual(self.sets.status(set_id)["state"], "running")
        with self.assertRaises(Refused):
            self.sets.start(self.filled())
        self.pids.clear()
        self.assertEqual(self.sets.status(set_id)["state"], "failed")

    def test_results_only_when_done_and_only_the_known_files(self):
        set_id = self.filled()
        out = os.path.join(self.root, set_id, "out")
        os.makedirs(out)
        for name in ("model.glb", "other.txt"):
            with open(os.path.join(out, name), "w"):
                pass
        with self.assertRaises(Refused):
            self.sets.result(set_id, "model.glb")
        self.state(set_id, state="done")
        self.assertEqual(self.sets.result(set_id, "model.glb"), (os.path.join(out, "model.glb"), "model/gltf-binary"))
        for name in ("other.txt", "preview.png", "../status.json"):
            with self.assertRaises(Refused):
                self.sets.result(set_id, name)


class PhotoToolsTest(PhotoSetsTest):
    def call(self, name, **args):
        return PhotoTools(self.sets).call(name, args, "https://box:8096")

    def test_the_whole_way(self):
        text, bad = self.call("create_photo_set")
        self.assertFalse(bad)
        set_id = text.split()[2]
        self.assertIn("https://box:8096/upload/%s/" % set_id, text)
        self.assertEqual(self.call("reconstruct_photos", photo_set=set_id)[1], True)
        for k in range(MIN_PHOTOS):
            self.add(set_id, "%d.jpg" % k)
        self.assertEqual(self.call("reconstruct_photos", photo_set=set_id, crop=1, credit="me")[1], False)
        self.state(set_id, step="computing depth maps", done=3, total=8)
        self.assertIn("computing depth maps (3 of 8)", self.call("reconstruction_status", photo_set=set_id)[0])
        self.state(set_id, state="done", summary="5 triangles")
        text, bad = self.call("reconstruction_status", photo_set=set_id)
        self.assertFalse(bad)
        self.assertIn("https://box:8096/files/%s/viewer.html" % set_id, text)

    def test_failure_is_an_error_with_the_reason(self):
        set_id = self.filled()
        self.state(set_id, state="failed", error="They need more overlap.")
        text, bad = self.call("reconstruction_status", photo_set=set_id)
        self.assertTrue(bad)
        self.assertIn("more overlap", text)

    def test_bad_arguments(self):
        set_id = self.filled()
        for args in ({}, {"photo_set": 5}, {"photo_set": set_id, "x": 1}, {"photo_set": set_id, "crop": "1"},
                     {"photo_set": set_id, "crop": True}, {"photo_set": set_id, "crop": float("nan")},
                     {"photo_set": set_id, "crop": 9}, {"photo_set": set_id, "credit": 1},
                     {"photo_set": set_id, "credit": "x" * 501}, {"photo_set": set_id, "remove_ground": 1}):
            self.assertTrue(self.call("reconstruct_photos", **args)[1], args)
        self.assertTrue(PhotoTools(self.sets).call("create_photo_set", [1], "")[1])
        self.assertEqual(self.jobs, [])

    def test_schemas_are_json(self):
        self.assertEqual(json.loads(json.dumps(TOOLS)), TOOLS)


@unittest.skipIf(np is None, "numpy missing")
class GeometryTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.up = np.array([1., 2., 2.]) / 3
        side = np.cross(self.up, [1., 0, 0])
        side /= np.linalg.norm(side)
        self.axes = np.stack([side, self.up, np.cross(side, self.up)])          # rows: object x, up, z in the world
        ball = rng.normal(size=(3000, 3))
        ball = ball / np.linalg.norm(ball, axis=1)[:, None] + [0, 1, 0]
        table = np.c_[rng.uniform(-2, 2, 1200), rng.normal(0, .002, 1200), rng.uniform(-2, 2, 1200)]
        self.points = np.vstack([ball, table]) @ self.axes + 5
        turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        self.eyes = np.c_[5 * np.cos(turn), np.where(np.arange(24) % 2, 2, 4), 5 * np.sin(turn)] @ self.axes + 5
        self.centre = np.array([0, 1., 0]) @ self.axes + 5
        poses = []
        for eye in self.eyes:
            z = (self.centre - eye) / np.linalg.norm(self.centre - eye)
            x = np.cross(self.up, z)
            x /= np.linalg.norm(x)
            R = np.stack([x, np.cross(z, x), z])
            poses.append(np.c_[R, -R @ eye])
        self.poses = np.array(poses)

    def test_region_is_around_what_the_cameras_look_at(self):
        centre, radius, distance = photogrammetry.object_region(self.poses, self.points)
        np.testing.assert_allclose(centre, self.centre, atol=1e-6)
        self.assertTrue(1 < radius < 3.2, radius)
        self.assertTrue(5 < distance < 6, distance)
        self.assertAlmostEqual(photogrammetry.object_region(self.poses, self.points, .5)[1], radius / 2)

    def test_ground_is_found_with_its_normal_up(self):
        origin, normal = photogrammetry.find_ground(self.points, self.eyes, self.centre, 1.6, .006, 2000)
        self.assertGreater(normal @ self.up, .999)
        self.assertLess(abs((origin - 5) @ self.up), .02)

    def test_ground_is_found_under_an_object_with_far_more_points(self):
        dense = np.vstack([np.repeat(self.points[:3000], 12, 0), self.points[3000:]])
        _, normal = photogrammetry.find_ground(dense, self.eyes, self.centre, 1.6, .006, 2000)
        self.assertGreater(normal @ self.up, .999)

    def test_no_ground_for_a_free_object(self):
        self.assertIsNone(photogrammetry.find_ground(self.points[:3000], self.eyes, self.centre, 1.6, .006, 500))

    def test_glb_and_viewer(self):
        V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]])
        F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        C = np.full((4, 3), 200, np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "m.glb")
            photogrammetry.write_glb(path, V, V, C, F, "Müller, CC BY")
            with open(path, "rb") as f:
                data = f.read()
            magic, version, size, head = struct.unpack("<4sIII", data[:16])
            self.assertEqual((magic, version, size), (b"glTF", 2, len(data)))
            document = json.loads(data[20:20 + head])
            self.assertEqual(document["asset"]["copyright"], "Müller, CC BY")
            self.assertEqual(document["buffers"][0]["byteLength"], len(data) - 28 - head)
            path = os.path.join(folder, "v.html")
            photogrammetry.write_viewer(path, V, V, C, F, "<script>alert(1)</script> @V@")
            with open(path, encoding="utf-8") as f:
                page = f.read()
            self.assertNotIn("<script>alert", page)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt; @V@", page)

    def test_ply_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "c.ply")
            P = np.arange(6.).reshape(2, 3)
            photogrammetry.write_cloud(path, P, P, np.array([[1, 2, 300.], [4, 5, 6]]))
            table = photogrammetry.read_ply(path)["vertex"]
            np.testing.assert_allclose(photogrammetry.columns(table, "xyz"), P)
            self.assertEqual(photogrammetry.columns(table, ("red", "green", "blue")).tolist(), [[1, 2, 255], [4, 5, 6]])


if __name__ == "__main__":
    unittest.main()
