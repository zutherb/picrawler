#!/usr/bin/env python3
"""Pose models against COCO keypoint truth, the way the vision service runs them.

Every annotated person (at least 8 keypoints) is cut out around its true
box (pose.Crop, as after a person detection) and passed through the
model's estimate(); the keypoints are compared with COCO's object keypoint
similarity (OKS, COCO's sigmas). Each person runs twice: from the full
picture, and from a 300x300 squeeze of it, which is what the robot's lores
stream gives the model.

    python pose_eval.py --truth ../public/keypoints.json --frames ../public/frames \\
        ../models/mspn_regnetx_800mf.hef ../models/vit_pose_small.hef > pose.json

keypoints.json: {"images": {id: {"file", "w", "h"}}, "people": [{"image", "bbox", "area", "kp"}]},
cut from COCO's person_keypoints_val2017.json for the frames at hand.
"""
import argparse
import json
import math
import os
import statistics
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.environ.get("PICRAWLER_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

SIGMAS = [.026, .025, .025, .035, .035, .079, .079, .072, .072, .062, .062, .107, .107, .087, .087, .089, .089]
NAMES = ["nose", "left eye", "right eye", "left ear", "right ear", "left shoulder", "right shoulder",
         "left elbow", "right elbow", "left wrist", "right wrist", "left hip", "right hip",
         "left knee", "right knee", "left ankle", "right ankle"]
LORES = (300, 300)


class CpuMoveNet:
    """MoveNet on the CPU: a *_ptq.tflite is the Coral's model before the
    Edge TPU compiler, so its keypoints are the Coral's (only slower)."""

    def __init__(self, path, aspect):
        from ai_edge_litert.interpreter import Interpreter
        from services.vision.privacy import Letterbox
        self.interpreter = Interpreter(path, num_threads=4)
        self.interpreter.allocate_tensors()
        inp = self.interpreter.get_input_details()[0]
        self._input, self._output = inp["index"], self.interpreter.get_output_details()[0]["index"]
        self._aspect, self._size = aspect, (int(inp["shape"][2]), int(inp["shape"][1]))
        self._letterbox = Letterbox(aspect, self._size)

    def estimate(self, rgb, box=None):
        from services.vision.pose import Crop, to_keypoints
        started = time.perf_counter()
        view = Crop(box, self._aspect, self._size) if box else self._letterbox
        self.interpreter.set_tensor(self._input, np.expand_dims(view(rgb), 0))
        self.interpreter.invoke()
        rows = self.interpreter.get_tensor(self._output).reshape(-1, 3)
        return to_keypoints(rows, view), (time.perf_counter() - started) * 1000


def make(path, aspect):
    if "edgetpu" not in path and path.endswith(".tflite"):
        return CpuMoveNet(path, aspect)
    if path.endswith(".hef"):
        from services.vision.hailo import HailoPose
        return HailoPose(path, aspect)
    from services.vision.pose import TpuPose
    return TpuPose(path, aspect)


def similarity(points, person, w, h):
    """(OKS, per-keypoint similarity or None where COCO has no label)."""
    kp = person["kp"]
    scale = person["area"]
    per = []
    for k in range(17):
        x, y, v = kp[3 * k:3 * k + 3]
        if v == 0:
            per.append(None)
            continue
        px, py = points[k][0] * w, points[k][1] * h
        d2 = (px - x) ** 2 + (py - y) ** 2
        per.append(math.exp(-d2 / (2 * scale * (2 * SIGMAS[k]) ** 2 + 1e-9)))
    seen = [s for s in per if s is not None]
    return sum(seen) / len(seen), per


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--truth", required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--lores", type=int, default=300, help="side of the squeezed lores frame")
    args = parser.parse_args()
    global LORES
    LORES = (args.lores, args.lores)
    truth = json.load(open(args.truth))
    people = truth["people"][:args.limit]
    report = {}
    for model_path in args.models:
        name = os.path.basename(model_path)
        models = {}
        rows = []
        for person in people:
            image = truth["images"][person["image"]]
            w, h = image["w"], image["h"]
            rgb = np.asarray(Image.open(os.path.join(args.frames, image["file"])).convert("RGB"))
            bx, by, bw, bh = person["bbox"]
            box = [bx / w, by / h, (bx + bw) / w, (by + bh) / h]
            row = {"image": image["file"], "height_px": round(bh), "lores_height_px": round(bh / h * LORES[1])}
            for view, frame in (("full", rgb), ("lores", np.asarray(Image.fromarray(rgb).resize(LORES)))):
                key = (round(w / h, 3))
                model = models.get(key)
                if model is None:
                    model = models[key] = make(model_path, w / h)
                started = time.perf_counter()
                points, _ = model.estimate(frame, box)
                ms = (time.perf_counter() - started) * 1000
                oks, per = similarity(points, person, w, h)
                row[view] = {"oks": round(oks, 3), "ms": round(ms, 1),
                             "per": [None if s is None else round(s, 3) for s in per],
                             "scores": [round(p[2], 3) for p in points]}
            rows.append(row)

        def summary(view, subset):
            oks = [r[view]["oks"] for r in subset]
            per = list(zip(*[r[view]["per"] for r in subset]))
            right = {}
            for k in (9, 10, 7, 8, 5, 6, 0):
                seen = [s for s in per[k] if s is not None]
                right[NAMES[k]] = round(sum(s >= 0.5 for s in seen) / max(1, len(seen)), 3)
            return {"people": len(subset), "mean_oks": round(statistics.mean(oks), 3),
                    "oks_over_0.5": round(sum(o >= 0.5 for o in oks) / len(oks), 3),
                    "oks_over_0.75": round(sum(o >= 0.75 for o in oks) / len(oks), 3),
                    "keypoint_right": right,
                    "median_ms": round(statistics.median(r[view]["ms"] for r in subset), 1)}

        result = {}
        for view in ("full", "lores"):
            result[view] = {"all": summary(view, rows)}
            for label, low, high in (("lores height < 60 px", 0, 60), ("60-120 px", 60, 120),
                                     ("over 120 px", 120, 10 ** 6)):
                subset = [r for r in rows if low <= r["lores_height_px"] < high]
                if subset:
                    result[view][label] = summary(view, subset)
        report[name] = {"summary": result, "rows": rows}
        print(name, json.dumps(result, indent=1), file=sys.stderr, flush=True)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
