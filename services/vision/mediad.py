"""Camera of a Microduck: single frames from its own media daemon.

mediad owns the camera (microduck, docs/project/npu-bringup.md): `media.frame`
on /run/mediad/media.sock answers one JSON line and then the raw UYVY picture,
as the sensor sees it, with the turn that makes it upright. A frame is copied
only when somebody asks, so this asks for no more than fps a second, and for
stream_fps while somebody watches the stream.

    [camera]
    source = "mediad"
    socket = "/run/mediad/media.sock"
    fps = 2                      # more makes the RK3566 hot: Pollen measured 95 C flat out
    stream_fps = 10              # needs Pillow, which the duck does not have
"""
import io
import json
import socket
import threading
import time

import numpy as np

SOCKET = "/run/mediad/media.sock"
TIMEOUT_S = 4.0
MAX_BYTES = 16 << 20
LOOK_SIDE = 320           # longer side of what the networks see
STREAM_SIDE = 640
IDLE_S = 0.2              # how often the stream's thread looks for viewers


def read_frame(path, timeout=TIMEOUT_S):
    """(header, uint8 array [height, width / 2, 4]: U, Y0, V, Y1)."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(path)
        s.sendall(b'{"jsonrpc":"2.0","id":1,"method":"media.frame"}\n')
        with s.makefile("rb") as f:
            answer = json.loads(f.readline(65536) or b"{}")
            header = answer.get("result")
            if not isinstance(header, dict):
                raise OSError("mediad: %s" % (answer.get("error") or "no answer"))
            width, height, size = header["width"], header["height"], header["bytes"]
            if header.get("format") != "UYVY" or width % 2 or size != 2 * width * height or not 0 < size <= MAX_BYTES:
                raise OSError("mediad: unknown picture format %s" % header)
            data = f.read(size)
    if len(data) != size:
        raise OSError("mediad: the picture was cut off")
    return header, np.frombuffer(data, dtype=np.uint8).reshape(height, width // 2, 4)


def upright(pairs, rotate, side):
    """UYVY pairs -> upright RGB, its longer side at most `side`. Skips pixels before converting: cheap."""
    height, width = pairs.shape[0], pairs.shape[1] * 2
    scale = min(1.0, side / max(height, width))
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    x = np.arange(w) * width // w
    picked = pairs[np.arange(h) * height // h][:, x // 2].astype(np.int32)
    y = np.where(x % 2, picked[..., 3], picked[..., 1]) - 16
    u, v = picked[..., 0] - 128, picked[..., 2] - 128
    # BT.601, limited range, 8 bit fixed point
    rgb = np.stack([298 * y + 409 * v, 298 * y - 100 * u - 208 * v, 298 * y + 516 * u], axis=-1) + 128 >> 8
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(np.rot90(rgb, -(rotate // 90) % 4))


class MediadCamera:
    """The stream has its own thread and rate (stream_fps), so it does not wait for the networks. It
    fetches pictures only while somebody watches; capture_lores() then takes the newest one instead
    of asking for another, and asks itself (fps) when nobody does."""

    def __init__(self, buffer, path=SOCKET, fps=2, quality=70, stream_fps=10, read=read_frame,
                 sleep=time.sleep, clock=time.monotonic):
        self._buffer, self._path, self._quality = buffer, path, quality
        self._period, self._stream_period = 1.0 / fps, 1.0 / stream_fps
        self._read, self._sleep, self._clock = read, sleep, clock
        self._next = 0.0
        self._filter = None
        try:
            from PIL import Image
            self._image = Image
        except ImportError:               # not on the duck: its own console shows the video
            self._image = None
        self.viewers = lambda: 0
        self._stopping = threading.Event()
        self._thread = None
        self._cond = threading.Condition()
        self._streaming = False
        self._newest = None               # (header, pairs) of the stream, until capture_lores() took it

    def set_filter(self, fn):
        self._filter = fn

    def start(self):
        if self._image is not None:
            self._thread = threading.Thread(target=self._stream, name="mediad-stream", daemon=True)
            self._thread.start()

    def stop(self):
        self._stopping.set()
        if self._thread is not None:
            self._thread.join(TIMEOUT_S + 1)

    def _set_streaming(self, on):
        with self._cond:
            self._streaming = on
            if not on:
                self._newest = None
            self._cond.notify_all()

    def _stream(self):
        wait = 0.0
        while not self._stopping.wait(wait):
            started = self._clock()
            if not self.viewers():
                if self._streaming:
                    self._set_streaming(False)
                    self._buffer.put(None)      # no old picture is left
                wait = IDLE_S
                continue
            try:
                header, pairs = self._read(self._path)
                with self._cond:
                    self._streaming, self._newest = True, (header, pairs)
                    self._cond.notify_all()
                self._buffer.put(self._jpeg(pairs, int(header.get("rotate", 0))))
            except Exception as e:        # mediad may restart; capture_lores() asks itself and reports it
                if self._streaming:
                    print("vision: stream interrupted: %s" % e, flush=True)
                self._set_streaming(False)
                self._buffer.put(None)
                wait = 1.0
                continue
            wait = max(0.0, self._stream_period - (self._clock() - started))

    def _frame(self):
        with self._cond:
            if self._streaming:
                self._cond.wait_for(lambda: self._newest is not None or not self._streaming, TIMEOUT_S)
            frame, self._newest = self._newest, None
        return frame or self._read(self._path)

    def capture_lores(self):
        """The next frame, upright and in its true aspect; raises OSError while mediad has none."""
        now = self._clock()
        if now < self._next:
            self._sleep(self._next - now)
        self._next = max(self._next, now) + self._period
        header, pairs = self._frame()
        return upright(pairs, int(header.get("rotate", 0)), LOOK_SIDE)

    def _jpeg(self, pairs, rotate):
        image = upright(pairs, rotate, STREAM_SIDE)
        if self._filter is not None:
            self._filter(image)
        out = io.BytesIO()
        self._image.fromarray(image).save(out, "JPEG", quality=self._quality)
        return out.getvalue()
