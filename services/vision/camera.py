"""Camera sources: picamera2 on the Pi, a test card for --fake.

Both deliver JPEG frames for the stream into a FrameBuffer and small RGB
arrays (the "lores" stream) for inference. `set_filter(fn)` installs a
function that changes every stream frame in place before it is encoded
(face blurring, services/vision/privacy.py).
"""
import glob
import io
import os
import threading
import time

TESTCARD = os.path.join(os.path.dirname(__file__), "testcard.jpg")


class FrameBuffer:
    """Holds only the newest JPEG; readers wait for the next one."""

    def __init__(self):
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self.frames = 0

    def put(self, jpeg):
        with self._cond:
            self._frame = jpeg
            self._seq += 1
            self.frames += 1
            self._cond.notify_all()

    def wait(self, after_seq, timeout=2.0):
        """Return (seq, jpeg) newer than after_seq, or (after_seq, None) on timeout."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq != after_seq, timeout)
            if self._seq == after_seq:
                return after_seq, None
            return self._seq, self._frame

    def latest(self):
        with self._cond:
            return self._frame

    @property
    def seq(self):
        with self._cond:
            return self._seq


class _JpegSink(io.BufferedIOBase):
    """picamera2 FileOutput target: every write() is one complete JPEG."""

    def __init__(self, buffer):
        self._buffer = buffer

    def writable(self):
        return True

    def write(self, data):
        self._buffer.put(bytes(data))
        return len(data)


def sensor_names(pattern="/sys/class/video4linux/v4l-subdev*/name"):
    """Names of the V4L2 subdevices ("imx708", "ov5647 11-0036"): which sensor is plugged in.

    Read from sysfs because libcamera loads the tuning file when it first
    lists the cameras; asking it for the model would be too late.
    """
    names = []
    for path in sorted(glob.glob(pattern)):
        try:
            with open(path) as f:
                names.append(f.read().strip())
        except OSError:
            pass
    return names


def pick_profile(profiles, names):
    """(sensor, settings) of the first configured sensor among the subdevice names, else (None, {})."""
    for name in names:
        sensor = name.split(" ")[0]
        if sensor in profiles:
            return sensor, profiles[sensor]
    return None, {}


class PiCamera:
    """`profile` holds what depends on the sensor and its lens: `tuning` (name of
    a libcamera tuning file), `sensor_size` (sensor mode, e.g. the one that
    reads the full width of a wide-angle module) and `lens_position` (fixed
    focus in dioptres, 1 / distance in m, for a lens with a focus motor;
    clones can be far off that scale, so measure it)."""

    def __init__(self, buffer, size=(960, 540), lores=(300, 300), fps=15, quality=70, profile=None):
        from picamera2 import Picamera2
        from picamera2.encoders import JpegEncoder
        from picamera2.outputs import FileOutput

        profile = profile or {}
        tuning = None
        if profile.get("tuning"):
            try:
                tuning = Picamera2.load_tuning_file(profile["tuning"] + ".json")
            except RuntimeError as e:       # wrong colors are better than no picture
                print("vision: %s, using the default tuning" % e, flush=True)
        self._cam = Picamera2(tuning=tuning)
        controls = {"FrameRate": fps}
        if "lens_position" in profile and "LensPosition" in self._cam.camera_controls:
            # fixed: continuous autofocus fails on plain walls and then leaves the lens at infinity
            from libcamera import controls as lc
            controls["AfMode"] = lc.AfModeEnum.Manual
            controls["LensPosition"] = float(profile["lens_position"])
        extra = {}
        if profile.get("sensor_size"):
            extra["sensor"] = {"output_size": tuple(profile["sensor_size"]), "bit_depth": 10}
        # Pi 5 can deliver lores as 24-bit color directly, no YUV conversion needed.
        config = self._cam.create_video_configuration(
            main={"size": tuple(size), "format": "RGB888"},
            lores={"size": tuple(lores), "format": "RGB888"},
            controls=controls, **extra)
        self._cam.configure(config)
        # The Pi 5 has no hardware JPEG/H.264 encoder: software JPEG it is.
        self._encoder = JpegEncoder(q=quality)
        self._output = FileOutput(_JpegSink(buffer))

    def set_filter(self, fn):
        """fn(HxWx3 uint8 array) edits the main frame in place before JPEG encoding.

        picamera2 runs pre_callback before the request reaches the encoder;
        MappedArray maps only "main", so the lores frames stay raw.
        """
        from picamera2 import MappedArray

        def callback(request):
            with MappedArray(request, "main") as m:
                fn(m.array)

        self._cam.pre_callback = callback

    def start(self):
        self._cam.start_recording(self._encoder, self._output)

    def capture_lores(self):
        """Blocks until the next frame; returns an HxWx3 uint8 RGB array."""
        import numpy as np
        # picamera2's "RGB888" is stored as B, G, R in memory
        return np.ascontiguousarray(self._cam.capture_array("lores")[..., ::-1])

    def stop(self):
        self._cam.stop_recording()
        self._cam.close()


class FakeCamera:
    def __init__(self, buffer, fps=10, quality=70, **_):
        self._buffer = buffer
        self._period = 1.0 / fps
        self._quality = quality
        with open(TESTCARD, "rb") as f:
            self._jpeg = f.read()
        self._filter = None
        self._rgb = None
        self._stopping = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def set_filter(self, fn):
        """Like PiCamera.set_filter; needs Pillow to decode the test card."""
        try:
            import numpy as np
            from PIL import Image
            self._rgb = np.asarray(Image.open(io.BytesIO(self._jpeg)).convert("RGB")).copy()
            self._filter = fn
        except ImportError:
            print("camera: Pillow/numpy missing, fake stream is not filtered")

    def start(self):
        self._thread.start()

    def frame(self):
        """One JPEG for the stream, filtered if a filter is set."""
        if self._filter is None:
            return self._jpeg
        from PIL import Image
        img = self._rgb.copy()
        self._filter(img)
        out = io.BytesIO()
        Image.fromarray(img).save(out, "JPEG", quality=self._quality)
        return out.getvalue()

    def _run(self):
        while not self._stopping.wait(self._period):
            self._buffer.put(self.frame())

    def capture_lores(self):
        time.sleep(self._period)
        return None

    def stop(self):
        self._stopping.set()
