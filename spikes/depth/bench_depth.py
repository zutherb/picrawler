#!/usr/bin/env python3
"""Spike M-V2: monocular depth on the Coral (or the CPU) as a stand-in for a ToF grid.

Two steps on the Pi, from the repository root:

    # 1. frames from the running vision service (it keeps the camera)
    python3 -m spikes.depth.bench_depth --capture 5 --out spikes/depth/frames

    # 2. with picrawler-vision stopped (the Edge TPU serves one process):
    python3 -m spikes.depth.bench_depth --model midas_v2_1_small_quant_edgetpu.tflite --tpu \\
        --images spikes/depth/frames/*.jpg --truth-cm 80 --out spikes/depth/results

Per model it prints one JSON line (latency, fit quality, the centre
cell's distance and its error against --truth-cm) and writes, per frame,
a PNG with the depth map and the 8 x 8 grid next to the camera image.
"""
import argparse
import glob
import json
import os
import statistics
import sys
import time
import urllib.request

import numpy as np

from services.vision.floor import floor_mask
from services.vision.geometry import CameraGeometry

from services.vision.depth import camera_rays, fit_scale, forward_cm, grid, metric_depth

EDGETPU_LIB = "libedgetpu.so.1"
SNAPSHOT = "http://127.0.0.1:8081/snapshot.jpg"
VISION_TOML = "/etc/picrawler/vision.toml"


def geometry_config(path):
    try:
        import tomllib
        with open(path, "rb") as f:
            return tomllib.load(f).get("geometry", {})
    except (OSError, ImportError, ValueError):
        return {}


def make_interpreter(model, use_tpu, threads=4):
    errors = []
    for module in ("tflite_runtime.interpreter", "ai_edge_litert.interpreter"):
        try:
            mod = __import__(module, fromlist=["Interpreter", "load_delegate"])
        except ImportError as e:
            errors.append("%s: %s" % (module, e))
            continue
        try:
            if use_tpu:
                return mod.Interpreter(model_path=model, experimental_delegates=[mod.load_delegate(EDGETPU_LIB)]), module
            return mod.Interpreter(model_path=model, num_threads=threads), module
        except Exception as e:      # missing delegate, TPU busy, unsupported ops
            errors.append("%s: %s" % (module, e))
    raise RuntimeError("; ".join(errors))


def load_rgb(path, size):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB").resize((size, size), Image.BICUBIC))


def capture(n, out, url=SNAPSHOT, every_s=1.0):
    """Save n JPEGs from the vision service (as streamed: faces blurred, full field of view)."""
    os.makedirs(out, exist_ok=True)
    saved = []
    for k in range(n):
        if k:
            time.sleep(every_s)
        with urllib.request.urlopen(url, timeout=10) as r:
            data = r.read()
        path = os.path.join(out, "frame-%d.jpg" % k)
        with open(path, "wb") as f:
            f.write(data)
        saved.append(path)
        print("saved", path, flush=True)
    return saved


class DepthModel:

    def __init__(self, path, use_tpu, bgr=True, scaling="unit"):
        self.interpreter, self.backend = make_interpreter(path, use_tpu)
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        self.size = int(self.input["shape"][1])
        self.bgr = bgr
        # "unit" (/255) is right for both MiDaS files: on the Mac the int8 model matched the fp16
        # one with correlation 0.996 that way, 0.92 with raw 0..255 (a washed-out top-to-bottom
        # gradient that fits the floor well but misses obstacles, so a floor fit cannot pick it)
        self.scaling = scaling

    def predict(self, rgb, scaling=None):
        x = rgb[..., ::-1] if self.bgr else rgb
        x = x.astype(np.float32)
        if (scaling or self.scaling) == "unit":
            x = x / 255.0
        dtype = self.input["dtype"]
        if dtype in (np.int8, np.uint8):
            scale, zero = self.input["quantization"]
            x = np.clip(np.round(x / scale + zero), np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)
        self.interpreter.set_tensor(self.input["index"], x[None])
        self.interpreter.invoke()
        out = self.interpreter.get_tensor(self.output["index"])
        if self.output["dtype"] in (np.int8, np.uint8):
            scale, zero = self.output["quantization"]
            out = (out.astype(np.float32) - zero) * scale
        return out.reshape(self.size, self.size)

    def latency(self, rgb, runs):
        self.predict(rgb)       # warm-up
        times = []
        for _ in range(runs):
            t = time.perf_counter()
            self.predict(rgb)
            times.append((time.perf_counter() - t) * 1000)
        times.sort()
        return round(statistics.median(times), 1), round(times[int(0.9 * (len(times) - 1))], 1)


def analyse(model, rgb, geometry, scaling):
    pred = model.predict(rgb, scaling)
    y, floor_z = camera_rays(geometry)
    fit = fit_scale(pred, floor_z, floor_mask(rgb))
    if fit is None:
        return None
    a, b, rms = fit
    z = metric_depth(pred, a, b)
    ahead = forward_cm(z, y, geometry)
    floor_ahead = forward_cm(floor_z, y, geometry)
    return {"pred": pred, "ahead": ahead, "grid": grid(ahead, floor_ahead), "fit_rms_rel": round(rms, 3)}


def save_png(path, rgb, result):
    from PIL import Image, ImageDraw
    ahead = result["ahead"]
    norm = np.clip(1.0 - np.nan_to_num(ahead, nan=400.0) / 200.0, 0, 1)
    depth = np.stack([255 * norm, 176 * norm, 32 * norm], axis=-1).astype(np.uint8)     # amber = near
    h, w = ahead.shape
    canvas = Image.new("RGB", (2 * w, h))
    canvas.paste(Image.fromarray(rgb), (0, 0))
    canvas.paste(Image.fromarray(depth), (w, 0))
    draw = ImageDraw.Draw(canvas)
    g = result["grid"]
    for r, row in enumerate(g):
        for c, cell in enumerate(row):
            x0, y0 = w + c * w // 8, r * h // 8
            draw.rectangle([x0, y0, x0 + w // 8, y0 + h // 8], outline=(80, 80, 80))
            if cell["cm"] is not None:
                draw.text((x0 + 2, y0 + 2), "%d" % cell["cm"], fill=(255, 64, 64) if cell["obstacle"] else (220, 220, 220))
    canvas.save(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--capture", type=int, metavar="N", help="save N frames from the stream and exit")
    p.add_argument("--snapshot", default=SNAPSHOT, help="the vision service's snapshot URL")
    p.add_argument("--model", action="append", default=[], help="TFLite model (repeatable)")
    p.add_argument("--tpu", action="store_true", help="run on the Edge TPU (model must be *_edgetpu.tflite)")
    p.add_argument("--images", nargs="*", default=[])
    p.add_argument("--channels", choices=("auto", "rgb", "bgr"), default="auto",
                   help="colour order fed to the model; auto: BGR for NXP's midas_v2_1 files, else RGB")
    p.add_argument("--scaling", choices=("unit", "raw"), default="unit", help="input /255 (unit) or 0..255")
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--truth-cm", type=float, help="measured distance to what is straight ahead")
    p.add_argument("--geometry", default=VISION_TOML, help="vision.toml with the camera's [geometry]")
    p.add_argument("--out", default="spikes/depth/results")
    args = p.parse_args(argv)

    if args.capture:
        capture(args.capture, args.out, args.snapshot)
        return 0
    images = [f for pattern in args.images for f in sorted(glob.glob(pattern))]
    if not args.model or not images:
        p.error("--model and --images are needed (or --capture)")
    os.makedirs(args.out, exist_ok=True)
    geo_cfg = geometry_config(args.geometry)
    for path in args.model:
        line = {"model": os.path.basename(path), "device": "edgetpu" if args.tpu else "cpu"}
        try:
            bgr = args.channels == "bgr" or (args.channels == "auto" and "midas_v2_1" in os.path.basename(path))
            model = DepthModel(path, args.tpu, bgr=bgr, scaling=args.scaling)
        except Exception as e:
            print(json.dumps(dict(line, error=str(e))), flush=True)
            continue
        geometry = CameraGeometry.from_config(geo_cfg, model.size, model.size)
        frames = [load_rgb(f, model.size) for f in images]
        line["backend"] = model.backend
        line["latency_ms_median"], line["latency_ms_p90"] = model.latency(frames[0], args.runs)
        scaling = args.scaling
        line["scaling"] = scaling
        per_frame = []
        for image, rgb in zip(images, frames):
            result = analyse(model, rgb, geometry, scaling)
            if result is None:
                per_frame.append({"image": os.path.basename(image), "error": "too little floor to fit"})
                continue
            centre = [result["grid"][r][c]["cm"] for r in (3, 4) for c in (3, 4)]
            centre = [cm for cm in centre if cm is not None]
            entry = {"image": os.path.basename(image), "fit_rms_rel": result["fit_rms_rel"],
                     "centre_cm": round(min(centre), 1) if centre else None,
                     "obstacle_cells": sum(cell["obstacle"] for row in result["grid"] for cell in row)}
            if args.truth_cm and entry["centre_cm"]:
                entry["centre_error_pct"] = round(100 * (entry["centre_cm"] - args.truth_cm) / args.truth_cm, 1)
            per_frame.append(entry)
            save_png(os.path.join(args.out, "%s-%s-%s.png" % (os.path.splitext(os.path.basename(image))[0],
                                                              line["device"], os.path.splitext(line["model"])[0])),
                     rgb, result)
        line["frames"] = per_frame
        print(json.dumps(line), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
