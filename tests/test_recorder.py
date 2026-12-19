"""Video recording of the camera stream (services/web/recorder.py)."""
import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import unittest

from services.web.recorder import ID_RE, MjpegParser, Recorder, RecorderError


def part(frame, length=True):
    head = b"--frame\r\nContent-Type: image/jpeg\r\n"
    if length:
        head += b"Content-Length: %d\r\n" % len(frame)
    return head + b"\r\n" + frame + b"\r\n"


class MjpegParserTest(unittest.TestCase):

    def test_frames_split_across_chunks(self):
        data = part(b"\xff\xd8one--\r\n\r\n\xff\xd9") + part(b"\xff\xd8two\xff\xd9")
        parser = MjpegParser()
        frames = []
        for i in range(0, len(data), 7):
            frames += parser.feed(data[i:i + 7])
        self.assertEqual(frames, [b"\xff\xd8one--\r\n\r\n\xff\xd9", b"\xff\xd8two\xff\xd9"])

    def test_parts_without_length_are_skipped(self):
        parser = MjpegParser()
        self.assertEqual(parser.feed(part(b"x", length=False) + part(b"\xff\xd8ok\xff\xd9")), [b"\xff\xd8ok\xff\xd9"])


class FakeEncoder:
    def __init__(self, path, fps):
        self.path = path
        self.frames = []
        self.closed = False

    async def start(self):
        pass

    async def write(self, jpeg):
        self.frames.append(jpeg)

    async def close(self):
        self.closed = True
        with open(self.path, "wb") as f:
            f.write(b"fragmented")
        return 0, ""


async def copy_remux(src, dst):
    shutil.copy(src, dst)
    return True


def source(period=0.01, stop_after=None):
    async def gen():
        n = 0
        while stop_after is None or n < stop_after:
            yield b"\xff\xd8f%d\xff\xd9" % n
            n += 1
            await asyncio.sleep(period)
        await asyncio.sleep(3600)       # stream hangs
    return gen


class RecorderTest(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.changes = []
        self.encoders = []

    def make(self, src=None, **cfg):
        def factory(path, fps):
            enc = FakeEncoder(path, fps)
            self.encoders.append(enc)
            return enc
        cfg = dict({"fps": 50, "min_free_mb": 0, "first_frame_s": 1, "stall_s": 0.5}, **cfg)
        return Recorder(os.path.join(self.dir, "rec"), src or source(), cfg, on_change=self.changes.append,
                        encoder_factory=factory, remux=copy_remux)

    async def test_record_list_and_delete(self):
        rec = self.make()
        status = await rec.start("anna", blur_faces=True)
        self.assertTrue(status["active"])
        self.assertTrue(ID_RE.match(status["id"]))
        with self.assertRaises(RecorderError) as cm:
            await rec.start("anna")
        self.assertEqual(cm.exception.status, 409)
        await asyncio.sleep(0.3)
        status = await rec.stop("stopped by anna")
        self.assertFalse(status["active"])
        last = status["last"]
        self.assertEqual((last["reason"], last["user"], last["blur_faces"]), ("stopped by anna", "anna", True))
        frames = len(self.encoders[0].frames)
        self.assertGreater(frames, 5)                   # ~50 fps for 0.3 s
        self.assertLess(frames, 30)
        self.assertEqual(last["frames"], frames)
        self.assertTrue(self.encoders[0].closed)

        listed = rec.list()
        self.assertEqual([v["id"] for v in listed], [last["id"]])
        self.assertTrue(listed[0]["poster"])
        self.assertEqual(listed[0]["size"], len(b"fragmented"))
        names = sorted(os.listdir(os.path.join(self.dir, "rec")))
        self.assertEqual(names, sorted(last["id"] + ext for ext in (".jpg", ".json", ".mp4")))
        with open(rec.path(last["id"], "jpg"), "rb") as f:
            self.assertTrue(f.read().startswith(b"\xff\xd8"))
        self.assertTrue(self.changes[0]["active"])
        self.assertFalse(self.changes[-1]["active"])

        for bad in ("../etc/passwd", "20261204-120000/../x", ""):
            with self.assertRaises(RecorderError):
                rec.delete(bad)
        rec.delete(last["id"])
        self.assertEqual(rec.list(), [])
        with self.assertRaises(RecorderError) as cm:
            rec.delete(last["id"])
        self.assertEqual(cm.exception.status, 404)

    async def test_box_track_follows_video_time(self):
        rec = self.make()
        rec.add_detections({"objects": [{"label": "cup", "score": 0.9, "box": [0, 0, 1, 1]}]})  # not recording
        await rec.start("anna")
        chair = {"label": "chair", "score": 0.8, "box": [0.1, 0.2, 0.3, 0.4], "floor_cm": 42.0, "extra": 1}
        rec.add_detections({"objects": []})                 # nothing yet: not written
        await asyncio.sleep(0.1)
        rec.add_detections({"objects": [chair, {"label": "bad box", "box": [1, 2]}, "junk"]})
        rec.add_detections({"objects": []})                 # boxes gone
        rec.add_detections({"objects": []})                 # still gone: not written again
        rec.add_detections("junk")
        status = await rec.stop()
        rec_id = status["last"]["id"]
        self.assertEqual(status["last"]["boxes"], 2)
        track = rec.boxes(rec_id)
        self.assertEqual([e["objects"] for e in track],
                         [[{"label": "chair", "score": 0.8, "box": [0.1, 0.2, 0.3, 0.4], "floor_cm": 42.0}], []])
        self.assertGreater(track[0]["t"], 0.0)               # video time: frames written / fps
        self.assertLessEqual(track[0]["t"], status["last"]["duration_s"])
        self.assertTrue(rec.list()[0]["has_boxes"])
        with open(rec.path(rec_id, "boxes"), "a") as f:
            f.write('{"t": 9, "objec')                       # cut off by a crash
        self.assertEqual(len(rec.boxes(rec_id)), 2)
        with self.assertRaises(RecorderError):
            rec.boxes("../x")
        rec.delete(rec_id)
        self.assertEqual(os.listdir(os.path.join(self.dir, "rec")), [])
        with self.assertRaises(RecorderError) as cm:
            rec.boxes(rec_id)
        self.assertEqual(cm.exception.status, 404)

    async def test_pose_track_keeps_keypoints_and_gestures(self):
        rec = self.make()
        body = [[0.5, 0.25, 0.9]] * 17
        rec.add_pose({"keypoints": body})                    # not recording
        rec.add_gesture({"gesture": "wave", "action": "wave"})
        await rec.start("anna")
        rec.add_pose({"keypoints": []})                      # nobody yet: not written
        await asyncio.sleep(0.1)
        rec.add_pose({"score": 0.9, "keypoints": body})
        rec.add_gesture({"gesture": "left arm up", "action": "sit", "ts": 1})
        rec.add_pose({"keypoints": body[:3]})                # malformed counts as nobody
        for junk in ({"keypoints": []}, {"keypoints": [["a", 1, 2]] * 17}, {}, "junk"):
            rec.add_pose(junk)
        rec.add_gesture("junk")
        status = await rec.stop()
        rec_id = status["last"]["id"]
        track = rec.poses(rec_id)
        times = [e.pop("t") for e in track]
        self.assertEqual(track, [{"keypoints": body}, {"gesture": "left arm up", "action": "sit"}, {"keypoints": []}])
        self.assertTrue(0 < times[0] <= times[-1] <= status["last"]["duration_s"])
        self.assertEqual(status["last"]["poses"], 3)
        self.assertTrue(rec.list()[0]["has_poses"])
        with self.assertRaises(RecorderError):
            rec.poses("../x")
        rec.delete(rec_id)
        self.assertEqual(os.listdir(os.path.join(self.dir, "rec")), [])

    async def test_map_track_throttled_and_complete(self):
        rec = self.make(map_interval_s=0.2)
        rec.add_map({"status": "done", "n": -1})                        # not recording
        status = await rec.start("anna", local_map={"status": "done", "n": 0})
        rec_id = status["id"]
        await asyncio.sleep(0.05)
        for n in range(1, 4):                                           # a burst: only the newest is kept
            rec.add_map({"status": "scanning", "n": n})
        rec.add_map("junk")
        await asyncio.sleep(0.3)                                        # the write loop writes it
        rec.add_map({"status": "scanning", "n": 4})
        rec.add_map({"status": "done", "n": 5})                         # written when the recording ends
        status = await rec.stop()
        track = rec.map_track(rec_id)
        self.assertEqual([e["map"]["n"] for e in track], [0, 3, 5])
        self.assertEqual(track[0]["t"], 0.0)
        self.assertTrue(0 < track[1]["t"] <= track[2]["t"] <= status["last"]["duration_s"])
        self.assertEqual(status["last"]["maps"], 3)
        self.assertTrue(rec.list()[0]["has_map"])
        with self.assertRaises(RecorderError):
            rec.map_track("../x")
        rec.delete(rec_id)
        self.assertEqual(os.listdir(os.path.join(self.dir, "rec")), [])

    async def test_no_map_no_map_track(self):
        rec = self.make()
        await rec.start("anna")
        await asyncio.sleep(0.05)
        status = await rec.stop()
        self.assertEqual(status["last"]["maps"], 0)
        self.assertFalse(rec.list()[0]["has_map"])
        self.assertEqual(rec.map_track(status["last"]["id"]), [])

    async def test_no_detections_no_box_track(self):
        rec = self.make()
        await rec.start("anna")
        await asyncio.sleep(0.05)
        status = await rec.stop()
        self.assertEqual(status["last"]["boxes"], 0)
        self.assertFalse(rec.list()[0]["has_boxes"])
        self.assertEqual(rec.boxes(status["last"]["id"]), [])
        self.assertFalse(rec.list()[0]["has_poses"])
        self.assertEqual(rec.poses(status["last"]["id"]), [])

    async def test_fixed_rate_repeats_slow_frames(self):
        rec = self.make(source(period=0.1))           # stream at 10 fps, recording at 50
        await rec.start("anna")
        await asyncio.sleep(0.35)
        await rec.stop()
        frames = self.encoders[0].frames
        self.assertGreater(len(frames), 10)
        self.assertLess(len(set(frames)), 6)

    async def test_no_frames_fails_start(self):
        async def empty():
            await asyncio.sleep(3600)
            yield b""
        rec = self.make(empty, first_frame_s=0.2)
        with self.assertRaises(RecorderError) as cm:
            await rec.start("anna")
        self.assertEqual(cm.exception.status, 503)
        self.assertFalse(rec.active)

    async def test_time_limit_and_stall_stop_by_themselves(self):
        rec = self.make(max_minutes=0.2 / 60)
        await rec.start("anna")
        await asyncio.sleep(0.5)
        self.assertFalse(rec.active)
        self.assertEqual(rec.last["reason"], "time limit")
        self.assertEqual(rec.last["frames"], 10)

        rec = self.make(source(stop_after=3), stall_s=0.2)
        await rec.start("anna")
        await asyncio.sleep(0.6)
        self.assertFalse(rec.active)
        self.assertEqual(rec.last["reason"], "camera stream lost")

    async def test_storage_limit(self):
        os.makedirs(os.path.join(self.dir, "rec"))
        with open(os.path.join(self.dir, "rec", "20260101-000000.mp4"), "wb") as f:
            f.write(b"x" * 2048)
        rec = self.make(max_total_mb=1 / 1024)        # 1 KB
        with self.assertRaises(RecorderError) as cm:
            await rec.start("anna")
        self.assertEqual(cm.exception.status, 507)
        rec = self.make(min_free_mb=10 ** 9)
        with self.assertRaises(RecorderError) as cm:
            await rec.start("anna")
        self.assertIn("free", str(cm.exception))

    async def test_storage_limit_while_recording_without_listing(self):
        class GrowingEncoder(FakeEncoder):
            async def write(self, jpeg):
                with open(self.path, "ab") as f:
                    f.write(b"x" * 40)          # 50 fps: 2000 bytes a second

        def make():
            rec = self.make(max_total_mb=3 / 1024)      # 3 KB
            rec.encoder_factory = GrowingEncoder
            return rec

        old = os.path.join(self.dir, "rec", "20260101-000000.mp4")
        os.makedirs(os.path.dirname(old))
        with open(old, "wb") as f:
            f.write(b"x" * 2048)
        rec = make()
        await rec.start("anna")
        calls = []
        listing = rec.list
        rec.list = lambda: calls.append(1) or listing()
        await asyncio.sleep(1.4)                        # 2048 + ~2000 bytes > 3 KB at the check after 1 s
        self.assertFalse(rec.active)
        self.assertTrue(rec.last["reason"].startswith("storage"))
        self.assertEqual(calls, [])

        for name in os.listdir(rec.directory):          # only the old one stays
            if not name.startswith("20260101-000000"):
                os.remove(os.path.join(rec.directory, name))
        rec = make()
        await rec.start("anna")
        rec.delete("20260101-000000")                   # frees its 2 KB for the running recording
        await asyncio.sleep(1.4)
        self.assertTrue(rec.active)
        await rec.stop()

    async def test_recover_after_crash(self):
        rec = self.make()
        os.makedirs(rec.directory)
        with open(os.path.join(rec.directory, "20260101-000000.mp4.part"), "wb") as f:
            f.write(b"frag")
        with open(os.path.join(rec.directory, "notes.mp4.part"), "wb") as f:
            f.write(b"?")
        self.assertEqual(rec.recover(), ["20260101-000000"])
        self.assertEqual([v["id"] for v in rec.list()], ["20260101-000000"])


@unittest.skipIf(shutil.which("ffmpeg") is None, "ffmpeg not installed")
class FfmpegTest(unittest.IsolatedAsyncioTestCase):
    """The real encoder and remux on the test card."""

    async def test_mp4_from_jpeg_frames(self):
        from services.vision.camera import TESTCARD
        with open(TESTCARD, "rb") as f:
            card = f.read()

        async def frames():
            while True:
                yield card
                await asyncio.sleep(0.05)

        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d)
        rec = Recorder(d, frames, {"fps": 10, "min_free_mb": 0})
        await rec.start("anna")
        await asyncio.sleep(1.5)
        await rec.stop()
        self.assertIsNone(rec.last["error"])
        mp4 = rec.path(rec.last["id"], "mp4")
        with open(mp4, "rb") as f:
            head = f.read(64)
        self.assertEqual(head[4:8], b"ftyp")
        self.assertNotIn(b"moof", head)
        if shutil.which("ffprobe"):
            out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_name",
                                  "-of", "json", mp4], capture_output=True, text=True, check=True).stdout
            info = json.loads(out)
            self.assertEqual(info["streams"][0]["codec_name"], "h264")
            self.assertAlmostEqual(float(info["format"]["duration"]), rec.last["duration_s"], delta=0.3)


if __name__ == "__main__":
    unittest.main()
