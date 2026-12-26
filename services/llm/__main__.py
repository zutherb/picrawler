"""Language model that also sees, on the Hailo-10H (localhost only).

    python -m services.llm --hef /path/Qwen3-VL-2B-Instruct.hef [--port 8000] [--fake]

Speaks the part of Ollama's API the agent uses (POST /api/chat, streamed
lines of JSON; a message may carry "images": [base64 JPEG]), because Hailo's
own server, hailo-ollama, runs text models only.

One model for small talk and for pictures, loaded once and kept: the card
holds the key/value cache of a single language model, loading takes seconds
at best and minutes while the NVMe and the vision service share the PCIe
lane, and a process of the group SHARED that ends can take the vision
service's connection down. So nothing is loaded, swapped or dropped in
between; a failed load is tried again after RETRY_S by the next request.

The vision models go first at boot: the camera is needed sooner than a chat
(--after, their snapshot address). One answer at a time; a client that closes
the connection ends its answer at the next token.
"""
import argparse
import base64
import binascii
import http.server
import io
import json
import signal
import threading
import time
import urllib.error
import urllib.request

GROUP_ID = "SHARED"            # as services/vision/hailo.py: one card for both processes
RETRY_S = 60.0
AFTER_S = 60.0                 # wait at most this long for the vision service
MAX_BODY = 4 * 1024 * 1024
MAX_TOKENS = 120
MAX_IMAGES = 1


class NotReady(Exception):
    """The model is not loaded (yet)."""


def letterbox(image, height, width):
    """PIL image -> uint8 array of the model's input size, the whole picture undistorted on black."""
    import numpy as np
    from PIL import Image
    image = image.convert("RGB")
    scale = min(width / image.width, height / image.height)
    size = max(1, round(image.width * scale)), max(1, round(image.height * scale))
    canvas = Image.new("RGB", (width, height))
    canvas.paste(image.resize(size), ((width - size[0]) // 2, (height - size[1]) // 2))
    return np.array(canvas, dtype=np.uint8)            # a writable copy, HailoRT insists


def split_images(messages):
    """Ollama messages -> (HailoRT's structured prompt, JPEG bytes in order). Raises ValueError."""
    prompt, images = [], []
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a list")
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant") \
                or not isinstance(m.get("content"), str):
            raise ValueError("a message needs role and content")
        attached = m.get("images") or []
        if not isinstance(attached, list) or (attached and m["role"] != "user"):
            raise ValueError("images belong to a user message, as a list")
        try:
            images += [base64.b64decode(i, validate=True) for i in attached]
        except (binascii.Error, TypeError, ValueError) as e:
            raise ValueError("an image is no base64") from e
        text = {"type": "text", "text": m["content"]}
        prompt.append({"role": m["role"], "content": [{"type": "image"}] * len(attached) + [text]})
    if len(images) > MAX_IMAGES:
        raise ValueError("at most %d image" % MAX_IMAGES)
    return prompt, images


class HailoVlm:
    """The model on the card; load() once, then generate()."""

    def __init__(self, hef, host_tokenizer=False):
        self.hef, self.host_tokenizer = hef, host_tokenizer
        self._device = self._vlm = None

    def load(self):
        from hailo_platform import VDevice
        from hailo_platform.genai import VLM
        if self._device is None:
            params = VDevice.create_params()
            params.group_id = GROUP_ID
            self._device = VDevice(params)
        self._vlm = VLM(self._device, self.hef, optimize_memory_on_device=self.host_tokenizer)
        self._shape = self._vlm.input_frame_shape()

    def generate(self, prompt, images, temperature, max_tokens):
        from PIL import Image
        frames = [letterbox(Image.open(io.BytesIO(i)), *self._shape[:2]) for i in images]
        self._vlm.clear_context()                      # every request brings its whole conversation
        sampling = {"temperature": temperature} if temperature > 0 else {}
        with self._vlm.generate(prompt, frames=frames, do_sample=temperature > 0,
                                max_generated_tokens=max_tokens, **sampling) as pieces:
            yield from pieces

    def close(self):
        if self._vlm is not None:
            self._vlm.release()
            self._vlm = None


class FakeVlm:
    """For runs without the card: says what it was asked, and whether a picture came along."""

    def load(self):
        pass

    def generate(self, prompt, images, temperature, max_tokens):
        for word in ("(fake) %s %s" % ("Picture:" if images else "Text:", prompt[-1]["content"][-1]["text"])).split():
            yield word + " "

    def close(self):
        pass


class Engine:
    """Loads the model once and lets one request at a time use it."""

    def __init__(self, model, clock=time.monotonic):
        self.model = model
        self.error = "still loading"
        self._clock = clock
        self._tried_at = None
        self._lock = threading.Lock()

    @property
    def ready(self):
        return self.error is None

    def load(self):
        with self._lock:
            self._load()

    def _load(self):
        if self.ready or (self._tried_at is not None and self._clock() - self._tried_at < RETRY_S):
            return
        started = self._clock()
        try:
            self.model.load()
            self.error = None
            print("llm: ready after %.1f s" % (self._clock() - started), flush=True)
        except Exception as e:  # noqa: BLE001 - HailoRTException derives from Exception; exiting would disturb the card
            self.error = str(e) or type(e).__name__
            print("llm: not loaded: %s" % self.error, flush=True)
        self._tried_at = self._clock()

    def generate(self, prompt, images, temperature=0.0, max_tokens=MAX_TOKENS):
        """Pieces of text; raises NotReady at once while the model is loading."""
        if self._tried_at is None:
            raise NotReady(self.error)
        with self._lock:
            self._load()
            if not self.ready:
                raise NotReady(self.error)
            yield from self.model.generate(prompt, images, temperature, max_tokens)


def make_handler(engine, name):

    class Handler(http.server.BaseHTTPRequestHandler):

        def log_message(self, *args):
            pass

        def _json(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/api/tags":
                self._json(200, {"models": [{"name": name, "model": name}] if engine.ready else [], "error": engine.error})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/chat":
                self._json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_BODY:
                    raise ValueError("body of %d bytes" % length)
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("no JSON object")
                prompt, images = split_images(body.get("messages"))
                options = body.get("options") or {}
                pieces = engine.generate(prompt, images, float(options.get("temperature", 0.0)),
                                         max(1, min(MAX_TOKENS, int(options.get("num_predict", MAX_TOKENS)))))
            except (ValueError, TypeError, AttributeError) as e:
                self._json(400, {"error": str(e)})
                return
            try:
                self._answer(pieces, body.get("stream", True))
            except (BrokenPipeError, ConnectionResetError):
                pass                                   # the client has heard enough
            finally:
                pieces.close()                         # ends the generation and frees the card

        def _answer(self, pieces, stream):
            started, first, count, text = time.monotonic(), None, 0, []
            try:
                for piece in pieces:
                    if first is None:
                        first = time.monotonic() - started
                        if stream:
                            self.send_response(200)
                            self.send_header("Content-Type", "application/x-ndjson")
                            self.end_headers()
                    count += 1
                    text.append(piece)
                    if stream:
                        self._line({"model": name, "message": {"role": "assistant", "content": piece}, "done": False})
            except OSError:
                raise
            except Exception as e:  # noqa: BLE001 - HailoRT's errors; the client gets the reason
                print("llm: %s" % e, flush=True)
                if first is None or not stream:
                    self._json(503 if isinstance(e, NotReady) else 500, {"error": str(e)})
                else:
                    self._line({"error": str(e), "done": True})
                return
            seconds = time.monotonic() - started
            done = {"model": name, "done": True, "eval_count": count, "total_duration": int(seconds * 1e9)}
            if stream and first is not None:
                self._line(dict(done, message={"role": "assistant", "content": ""}))
            else:
                self._json(200, dict(done, message={"role": "assistant", "content": "".join(text)}))
            print("llm: %d pieces, first after %.1f s, %.1f s" % (count, first or seconds, seconds), flush=True)

        def _line(self, payload):
            self.wfile.write(json.dumps(payload).encode() + b"\n")
            self.wfile.flush()

    return Handler


def wait_for(url, seconds, stopping=None):
    """Until url answers with anything but an error, at most `seconds`."""
    stopping = stopping or threading.Event()
    until = time.monotonic() + seconds
    while time.monotonic() < until and not stopping.is_set():
        try:
            with urllib.request.urlopen(url, timeout=3):
                return True
        except (urllib.error.URLError, OSError):
            stopping.wait(1.0)
    return False


def main():
    p = argparse.ArgumentParser(description="PiCrawler language model with pictures on the Hailo-10H")
    p.add_argument("--hef", help="Qwen3-VL as HEF for the installed HailoRT")
    p.add_argument("--name", default="qwen3-vl:2b")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--after", metavar="URL", help="load once this address answers (the vision service's snapshot)")
    p.add_argument("--host-tokenizer", action="store_true",
                   help="keep the embedding tables on the Pi (HailoRT built with HAILO_BUILD_CLIENT_TOKENIZER)")
    p.add_argument("--fake", action="store_true")
    args = p.parse_args()
    if not args.hef and not args.fake:
        p.error("--hef or --fake")

    engine = Engine(FakeVlm() if args.fake else HailoVlm(args.hef, args.host_tokenizer))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine, args.name))
    server.daemon_threads = True
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    if args.after and not wait_for(args.after, AFTER_S, stopping):
        print("llm: no answer from the vision service, loading anyway", flush=True)
    if not stopping.is_set():
        engine.load()
    stopping.wait()
    server.shutdown()
    engine.model.close()


if __name__ == "__main__":
    main()
