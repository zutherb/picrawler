"""Video recording of the camera stream into H.264 MP4 files (ffmpeg).

Records the stream exactly as the browser gets it, so faces stay blurred
whenever the vision service blurs them. One recording at a time.

The stream's frame rate varies, so frames are written at a fixed rate:
the newest frame on every tick (repeated if nothing new came in; H.264
stores a repeat in a few bytes). ffmpeg gets constant-rate JPEGs on stdin
and writes a fragmented MP4 (`<id>.mp4.part`), which survives a crash.
When the recording ends it is remuxed (no re-encoding) into a regular
`<id>.mp4` with the index up front, so browsers can seek at once.
Next to it: `<id>.jpg` (first frame, the poster), `<id>.json` (metadata)
and `<id>.boxes.jsonl`, the object detections while recording (see
add_detections), so the player can draw the boxes over the video and they
can be rendered into it later, `<id>.poses.jsonl`, the body keypoints and
the gestures found in them (see add_pose, add_gesture), and
`<id>.map.jsonl`, the map of the surroundings (map/local) while recording
(see add_map), so the player can show it next to the video.

Stops on its own at the time limit, when the storage limit or the free
space floor is reached, or when the stream delivers nothing for `stall_s`.
"""
import asyncio
import json
import os
import re
import shutil
import time

ID_RE = re.compile(r"^\d{8}-\d{6}(-\d{1,3})?$")
MB = 1024 * 1024
EXTENSIONS = {"mp4": "mp4", "jpg": "jpg", "json": "json", "boxes": "boxes.jsonl",
              "poses": "poses.jsonl", "map": "map.jsonl"}
BOX_KEYS = ("label", "score", "box", "floor_cm")


def is_point(p):
    return (isinstance(p, list) and len(p) == 3
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p))


class RecorderError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


class MjpegParser:
    """Splits a multipart/x-mixed-replace byte stream into JPEG frames.

    Every part needs a Content-Length header (our stream and the mock
    send one); parts without it are skipped.
    """

    def __init__(self, max_frame=8 * MB):
        self._buf = bytearray()
        self.max_frame = max_frame

    def feed(self, data):
        self._buf += data
        frames = []
        while True:
            start = self._buf.find(b"--")
            if start < 0:
                del self._buf[:-1]
                return frames
            head_end = self._buf.find(b"\r\n\r\n", start)
            if head_end < 0:
                if len(self._buf) - start > 64 * 1024:     # no header in sight: resync
                    del self._buf[:start + 2]
                    continue
                return frames
            length = None
            for line in bytes(self._buf[start:head_end]).split(b"\r\n")[1:]:
                name, _, value = line.partition(b":")
                if name.strip().lower() == b"content-length":
                    try:
                        length = int(value.strip())
                    except ValueError:
                        pass
            if length is None or not 0 < length <= self.max_frame:
                del self._buf[:head_end + 4]
                continue
            body = head_end + 4
            if len(self._buf) < body + length:
                return frames
            frames.append(bytes(self._buf[body:body + length]))
            del self._buf[:body + length]


class FfmpegEncoder:
    """JPEG frames on stdin at a constant rate -> fragmented H.264 MP4."""

    def __init__(self, path, fps, ffmpeg="ffmpeg", preset="veryfast", crf=26, threads=2):
        self.path = path
        self.fps = fps
        self.ffmpeg = ffmpeg
        self.preset = preset
        self.crf = crf
        self.threads = threads
        self.proc = None

    def command(self):
        return [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                "-f", "image2pipe", "-framerate", str(self.fps), "-c:v", "mjpeg", "-i", "pipe:0",
                "-c:v", "libx264", "-preset", self.preset, "-crf", str(self.crf), "-pix_fmt", "yuv420p",
                "-threads", str(self.threads), "-g", str(int(self.fps * 2)),
                "-movflags", "+frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "-y", self.path]

    async def start(self):
        self.proc = await asyncio.create_subprocess_exec(
            *self.command(), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE, preexec_fn=lambda: os.nice(10))

    async def write(self, jpeg):
        if self.proc.returncode is not None:
            raise RecorderError(500, "ffmpeg exited (%s)" % self.proc.returncode)
        self.proc.stdin.write(jpeg)
        await self.proc.stdin.drain()

    async def close(self, timeout=20):
        """Returns (exit code, last stderr text)."""
        try:
            self.proc.stdin.close()
        except (BrokenPipeError, ConnectionResetError):
            pass
        try:
            _, err = await asyncio.wait_for(self.proc.communicate(), timeout)
        except asyncio.TimeoutError:
            self.proc.kill()
            _, err = await self.proc.communicate()
        return self.proc.returncode, (err or b"").decode("utf-8", "replace").strip()[-300:]


async def ffmpeg_remux(ffmpeg, src, dst, timeout=60):
    """Fragmented MP4 -> regular MP4 with the index up front, without re-encoding."""
    try:
        proc = await asyncio.create_subprocess_exec(
            ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-i", src, "-c", "copy",
            "-movflags", "+faststart", "-y", dst,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL, preexec_fn=lambda: os.nice(10))
        await asyncio.wait_for(proc.wait(), timeout)
        return proc.returncode == 0
    except (OSError, asyncio.TimeoutError):
        return False


class Recorder:
    """
    directory     where recordings go (created on the first recording)
    frame_source  () -> async iterator of JPEG bytes (the camera stream)
    on_change     on_change(status) on start, stop and every second while recording
    """

    def __init__(self, directory, frame_source, cfg=None, on_change=None, encoder_factory=None, remux=None,
                 clock=time.time):
        cfg = cfg or {}
        self.directory = directory
        self.frame_source = frame_source
        self.on_change = on_change or (lambda status: None)
        self.fps = float(cfg.get("fps", 15))
        self.max_s = float(cfg.get("max_minutes", 10)) * 60
        self.max_total = float(cfg.get("max_total_mb", 4096)) * MB
        self.min_free = float(cfg.get("min_free_mb", 1024)) * MB
        self.first_frame_s = float(cfg.get("first_frame_s", 5))
        self.stall_s = float(cfg.get("stall_s", 10))
        self.map_interval_s = float(cfg.get("map_interval_s", 1.0))
        self.ffmpeg = cfg.get("ffmpeg", "ffmpeg")
        preset, crf = cfg.get("preset", "veryfast"), cfg.get("crf", 26)
        self.encoder_factory = encoder_factory or (
            lambda path, fps: FfmpegEncoder(path, fps, self.ffmpeg, preset=preset, crf=crf))
        self.remux = remux or (lambda src, dst: ffmpeg_remux(self.ffmpeg, src, dst))
        self._check_ffmpeg = encoder_factory is None
        self.clock = clock
        self._task = None
        self._reader = None
        self._encoder = None
        self._current = None          # metadata of the running recording
        self._latest = None
        self._finished_total = 0      # size of the finished recordings when the running one started
        self._last_frame_at = 0.0
        self._first_frame = None
        self._stop_reason = None
        self._boxes = None            # open box track of the running recording
        self._boxes_empty = True      # the last line written had no objects
        self._poses = None            # open pose track of the running recording
        self._poses_empty = True      # the last pose written was nobody
        self._map = None              # open map track of the running recording
        self._map_pending = None      # (video time, payload) not written yet
        self._map_written_at = None   # monotonic time of the last map line
        self.last = None              # metadata of the last finished recording

    # --- files ---

    def path(self, rec_id, ext):
        if not isinstance(rec_id, str) or not ID_RE.match(rec_id) or ext not in EXTENSIONS:
            return None
        return os.path.join(self.directory, "%s.%s" % (rec_id, EXTENSIONS[ext]))

    def _new_id(self):
        base = time.strftime("%Y%m%d-%H%M%S", time.localtime(self.clock()))
        rec_id, n = base, 1
        while any(os.path.exists(os.path.join(self.directory, rec_id + ext)) for ext in (".mp4", ".mp4.part")):
            rec_id, n = "%s-%d" % (base, n), n + 1
        return rec_id

    def recover(self):
        """Left over from a crash: keep the fragmented file, it plays as it is."""
        if not os.path.isdir(self.directory):
            return []
        found = []
        for name in sorted(os.listdir(self.directory)):
            rec_id = name[:-len(".mp4.part")]
            if name.endswith(".mp4.part") and ID_RE.match(rec_id):
                os.replace(os.path.join(self.directory, name), os.path.join(self.directory, rec_id + ".mp4"))
                found.append(rec_id)
        return found

    def list(self):
        if not os.path.isdir(self.directory):
            return []
        out = []
        for name in os.listdir(self.directory):
            rec_id = name[:-4]
            if not name.endswith(".mp4") or not ID_RE.match(rec_id):
                continue
            mp4 = os.path.join(self.directory, name)
            meta = {}
            try:
                with open(self.path(rec_id, "json")) as f:
                    meta = json.load(f)
            except (OSError, ValueError):
                pass
            try:
                st = os.stat(mp4)
            except OSError:
                continue
            meta.update(id=rec_id, size=st.st_size, poster=os.path.exists(self.path(rec_id, "jpg")),
                        has_boxes=os.path.exists(self.path(rec_id, "boxes")),
                        has_poses=os.path.exists(self.path(rec_id, "poses")),
                        has_map=os.path.exists(self.path(rec_id, "map")))
            meta.setdefault("started", st.st_mtime)
            out.append(meta)
        out.sort(key=lambda m: m["id"], reverse=True)
        return out

    def usage(self):
        total = sum(m["size"] for m in self.list())
        return {"total": total, "free": self._free(), "max_total": int(self.max_total)}

    def _free(self):
        try:
            return shutil.disk_usage(self.directory if os.path.isdir(self.directory)
                                     else os.path.dirname(self.directory.rstrip("/")) or "/").free
        except OSError:
            return None

    def delete(self, rec_id):
        if self.path(rec_id, "mp4") is None:
            raise RecorderError(400, "bad recording id")
        if self._current and self._current["id"] == rec_id:
            raise RecorderError(409, "recording is still running")
        if not os.path.exists(self.path(rec_id, "mp4")):
            raise RecorderError(404, "no such recording")
        if self._current:
            self._finished_total = max(0, self._finished_total - os.path.getsize(self.path(rec_id, "mp4")))
        for ext in EXTENSIONS:
            try:
                os.remove(self.path(rec_id, ext))
            except FileNotFoundError:
                pass

    def boxes(self, rec_id):
        """The box track of a recording: [{"t": video seconds, "objects": [...]}]."""
        return self._track(rec_id, "boxes")

    def poses(self, rec_id):
        """The pose track of a recording, two kinds of lines: {"t": video seconds, "keypoints":
        17 times [x, y, score], or [] for nobody} and {"t": ..., "gesture": ..., "action": ...}."""
        return self._track(rec_id, "poses")

    def map_track(self, rec_id):
        """The map track of a recording: [{"t": video seconds, "map": map/local payload}]."""
        return self._track(rec_id, "map")

    def _track(self, rec_id, ext):
        if self.path(rec_id, "mp4") is None:
            raise RecorderError(400, "bad recording id")
        if not os.path.exists(self.path(rec_id, "mp4")):
            raise RecorderError(404, "no such recording")
        track = []
        try:
            with open(self.path(rec_id, ext)) as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                    except ValueError:      # cut off by a crash
                        continue
                    if isinstance(entry, dict) and isinstance(entry.get("t"), (int, float)):
                        track.append(entry)
        except FileNotFoundError:
            pass
        return track

    def add_detections(self, payload):
        """Object detections (sensor/vision/detections) while recording.

        Stamped with the video time of the frame being written, so they line
        up with the video even when frames were dropped. Runs of empty
        detections are written once: the player keeps showing nothing.
        """
        if self._boxes is None or not isinstance(payload, dict):
            return
        objects = []
        for o in payload.get("objects") or []:
            if isinstance(o, dict) and isinstance(o.get("box"), list) and len(o["box"]) == 4:
                objects.append({k: o[k] for k in BOX_KEYS if o.get(k) is not None})
        if not objects and self._boxes_empty:
            return
        self._boxes_empty = not objects
        t = round(self._current["frames"] / self.fps, 3)
        try:
            self._boxes.write(json.dumps({"t": t, "objects": objects}) + "\n")
            self._boxes.flush()
            self._current["boxes"] += 1
        except (OSError, TypeError, ValueError) as e:
            print("recorder: box track write failed: %s" % e)

    def add_pose(self, payload):
        """Body keypoints (sensor/vision/pose) while recording, stamped like the detections."""
        if self._poses is None or not isinstance(payload, dict):
            return
        points = payload.get("keypoints")
        if not isinstance(points, list) or len(points) != 17 or not all(is_point(p) for p in points):
            points = []
        if not points and self._poses_empty:
            return
        self._poses_empty = not points
        self._write_pose({"keypoints": points})

    def add_gesture(self, payload):
        """A gesture the arbiter understood (arbiter/gesture) while recording."""
        if self._poses is not None and isinstance(payload, dict):
            self._write_pose({k: str(payload[k])[:32] for k in ("gesture", "action", "reason") if payload.get(k)})

    def _write_pose(self, entry):
        try:
            self._poses.write(json.dumps(dict(entry, t=round(self._current["frames"] / self.fps, 3))) + "\n")
            self._poses.flush()
            self._current["poses"] += 1
        except (OSError, TypeError, ValueError) as e:
            print("recorder: pose track write failed: %s" % e)

    def add_map(self, payload):
        """The map of the surroundings (map/local) while recording.

        Stamped with the video time like the detections. A scan or the
        demo replay sends a new map many times a second; at most one per
        `map_interval_s` is written, the newest one (the rest follows in
        the write loop and when the recording ends).
        """
        if self._map is None or not isinstance(payload, dict):
            return
        self._map_pending = (round(self._current["frames"] / self.fps, 3), payload)
        self._flush_map()

    def _flush_map(self, force=False):
        if self._map_pending is None:
            return
        now = time.monotonic()
        if not force and self._map_written_at is not None and now - self._map_written_at < self.map_interval_s:
            return
        t, payload = self._map_pending
        self._map_pending = None
        self._map_written_at = now
        try:
            self._map.write(json.dumps({"t": t, "map": payload}) + "\n")
            self._map.flush()
            self._current["maps"] += 1
        except (OSError, TypeError, ValueError) as e:
            print("recorder: map track write failed: %s" % e)

    def _storage_problem(self, extra=0, total=None):
        """total: size of the finished recordings if known (saves listing them every second)."""
        free = self._free()
        if total is None:
            total = self.usage()["total"]
        if free is not None and free < self.min_free:
            return "less than %d MB free" % (self.min_free // MB)
        if total + extra >= self.max_total:
            return "recordings use their %d MB limit, delete old videos" % (self.max_total // MB)
        return None

    # --- status ---

    @property
    def active(self):
        return self._task is not None

    @property
    def status(self):
        if self._current:
            cur = self._current
            part = os.path.join(self.directory, cur["id"] + ".mp4.part")
            try:
                size = os.path.getsize(part)
            except OSError:
                size = 0
            return {"active": True, "id": cur["id"], "user": cur["user"], "started": cur["started"],
                    "elapsed_s": round(cur["frames"] / self.fps, 1), "size": size,
                    "max_s": self.max_s, "blur_faces": cur.get("blur_faces")}
        return {"active": False, "last": self.last}

    def _changed(self):
        try:
            self.on_change(self.status)
        except Exception as e:      # a UI hiccup must not break a recording
            print("recorder: status push failed: %s" % e)

    # --- recording ---

    async def start(self, user, blur_faces=None, local_map=None):
        """local_map: the map shown at the start (written at video time 0)."""
        if self._task is not None:
            raise RecorderError(409, "already recording")
        if self._check_ffmpeg and shutil.which(self.ffmpeg) is None:
            raise RecorderError(503, "ffmpeg is not installed")
        os.makedirs(self.directory, exist_ok=True)
        finished = self.usage()["total"]    # does not change while recording (delete refuses the running one)
        problem = self._storage_problem(total=finished)
        if problem:
            raise RecorderError(507, "cannot record: %s" % problem)
        rec_id = self._new_id()
        part = os.path.join(self.directory, rec_id + ".mp4.part")
        self._latest = self._first_frame = None
        first = asyncio.Event()
        self._reader = asyncio.ensure_future(self._read(first))
        try:
            await asyncio.wait_for(first.wait(), self.first_frame_s)
        except asyncio.TimeoutError:
            self._reader.cancel()
            self._reader = None
            raise RecorderError(503, "no camera frames, is the vision service running?")
        encoder = self.encoder_factory(part, self.fps)
        try:
            await encoder.start()
        except OSError as e:
            self._reader.cancel()
            self._reader = None
            raise RecorderError(503, "cannot start ffmpeg: %s" % e)
        with open(self.path(rec_id, "jpg"), "wb") as f:
            f.write(self._first_frame)
        self._encoder = encoder
        self._stop_reason = None
        self._current = {"id": rec_id, "user": user, "started": self.clock(), "frames": 0, "fps": self.fps,
                         "blur_faces": blur_faces, "boxes": 0, "poses": 0, "maps": 0}
        self._finished_total = finished
        self._boxes = open(self.path(rec_id, "boxes"), "w")
        self._boxes_empty = True
        self._poses = open(self.path(rec_id, "poses"), "w")
        self._poses_empty = True
        self._map = open(self.path(rec_id, "map"), "w")
        self._map_pending = self._map_written_at = None
        self.add_map(local_map)
        self._task = asyncio.ensure_future(self._write_loop(part))
        print("recorder: %s started by %s" % (rec_id, user))
        self._changed()
        return self.status

    async def stop(self, reason="stopped"):
        if self._task is None:
            raise RecorderError(409, "not recording")
        self._stop_reason = self._stop_reason or reason
        task = self._task
        await asyncio.shield(task)
        return self.status

    async def _read(self, first):
        try:
            async for frame in self.frame_source():
                self._latest = frame
                self._last_frame_at = asyncio.get_running_loop().time()
                if self._first_frame is None:
                    self._first_frame = frame
                    first.set()
        except asyncio.CancelledError:
            raise
        except Exception as e:      # stream gone: the write loop notices the stall
            print("recorder: stream ended: %s" % e)

    async def _write_loop(self, part):
        loop = asyncio.get_running_loop()
        period = 1.0 / self.fps
        next_t = loop.time()
        next_check = next_t + 1.0
        reason, error = None, None
        cur = self._current
        try:
            while self._stop_reason is None:
                now = loop.time()
                if now - self._last_frame_at > self.stall_s:
                    reason = "camera stream lost"
                    break
                if cur["frames"] >= self.max_s * self.fps:
                    reason = "time limit"
                    break
                if now >= next_check:
                    next_check = now + 1.0
                    problem = self._storage_problem(extra=self.status["size"], total=self._finished_total)
                    if problem:
                        reason = "storage: %s" % problem
                        break
                    self._changed()
                await self._encoder.write(self._latest)
                cur["frames"] += 1
                self._flush_map()
                next_t += period
                delay = next_t - loop.time()
                if delay < -1.0:            # far behind (CPU busy): drop instead of catching up
                    next_t = loop.time()
                    delay = 0
                await asyncio.sleep(max(0.0, delay))
        except (RecorderError, OSError) as e:
            reason, error = "error", str(e)
        finally:
            reason = self._stop_reason or reason
            if self._reader:
                self._reader.cancel()
                self._reader = None
            code, err = await self._encoder.close()
            if code not in (0, None) and error is None:
                reason, error = "error", "ffmpeg exit %s: %s" % (code, err)
            await self._finish(part, cur, reason, error)

    async def _finish(self, part, cur, reason, error):
        if self._boxes is not None:
            self._boxes.close()
            self._boxes = None
            if not cur["boxes"]:
                os.remove(self.path(cur["id"], "boxes"))
        if self._poses is not None:
            self._poses.close()
            self._poses = None
            if not cur["poses"]:
                os.remove(self.path(cur["id"], "poses"))
        if self._map is not None:
            self._flush_map(force=True)
            self._map.close()
            self._map = None
            if not cur["maps"]:
                os.remove(self.path(cur["id"], "map"))
        mp4 = self.path(cur["id"], "mp4")
        if os.path.exists(part):
            if await self.remux(part, mp4):
                os.remove(part)
            else:
                os.replace(part, mp4)   # fragmented MP4 still plays
        meta = dict(cur, ended=self.clock(), duration_s=round(cur["frames"] / self.fps, 1), reason=reason,
                    error=error)
        if os.path.exists(mp4):
            meta["size"] = os.path.getsize(mp4)
            with open(self.path(cur["id"], "json"), "w") as f:
                json.dump(meta, f)
        print("recorder: %s ended (%s, %.1f s)" % (cur["id"], reason, meta["duration_s"]))
        self.last = meta
        self._current = None
        self._encoder = None
        self._task = None
        self._changed()
