"""Qwen2-VL on the Hailo-10H next to the running services: load time, first token, speed, answers.

On the robot, with picrawler-vision and picrawler-llm running:
    sudo -g hailo /opt/picrawler/venv/bin/python bench_vlm.py model.hef [image.jpg ...]
Without images it takes one frame from the live stream (faces already blurred).
"""
import argparse
import io
import time
import urllib.request

import numpy as np
from PIL import Image

STREAM = "http://127.0.0.1:8081/stream.mjpg"
QUESTIONS = {
    "de": "Beschreibe in ein bis zwei kurzen Sätzen auf Deutsch, was du auf dem Bild siehst.",
    "en": "Describe in one or two short sentences what you see in the picture.",
}


def stream_frame():
    data = b""
    with urllib.request.urlopen(STREAM, timeout=5) as r:
        while True:
            data += r.read(4096)
            start = data.find(b"\xff\xd8")
            end = data.find(b"\xff\xd9", start + 2)
            if start >= 0 and end >= 0:
                return Image.open(io.BytesIO(data[start:end + 2]))


def letterbox(image, shape):
    """The whole picture in the model's input size, undistorted, on black."""
    h, w = shape[:2]
    image = image.convert("RGB")
    image.thumbnail((w, h))
    canvas = Image.new("RGB", (w, h))
    canvas.paste(image, ((w - image.width) // 2, (h - image.height) // 2))
    return np.array(canvas, dtype=np.uint8)      # a writable copy, HailoRT insists


def main():
    p = argparse.ArgumentParser()
    p.add_argument("hef")
    p.add_argument("images", nargs="*")
    p.add_argument("--tokens", type=int, default=80)
    p.add_argument("--host-tokenizer", action="store_true", help="optimize_memory_on_device")
    args = p.parse_args()

    from hailo_platform import VDevice
    from hailo_platform.genai import VLM
    params = VDevice.create_params()
    params.group_id = "SHARED"          # as services/vision/hailo.py and hailo-ollama
    images = [(path, Image.open(path)) for path in args.images] or [("live", stream_frame())]
    with VDevice(params) as device:
        t = time.monotonic()
        with VLM(device, args.hef, optimize_memory_on_device=args.host_tokenizer) as vlm:
            shape = vlm.input_frame_shape()
            print("load %.1f s, input %s %s, context %d" % (
                time.monotonic() - t, shape, vlm.input_frame_format_order(), vlm.max_context_capacity()), flush=True)
            for name, image in images:
                frame = letterbox(image, shape)
                for lang, question in QUESTIONS.items():
                    vlm.clear_context()
                    prompt = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
                    t, first, parts = time.monotonic(), None, []
                    with vlm.generate(prompt, frames=[frame], do_sample=False,
                                      max_generated_tokens=args.tokens) as gen:
                        for token in gen:
                            first = first or time.monotonic()
                            parts.append(token)
                    end = time.monotonic()
                    first = first or end
                    rate = (len(parts) - 1) / (end - first) if len(parts) > 1 else 0.0
                    print("%s %s: first token %.2f s, total %.1f s, %d tokens, %.1f/s\n    %s" % (
                        name, lang, first - t, end - t, len(parts), rate, "".join(parts).strip()), flush=True)


if __name__ == "__main__":
    main()
