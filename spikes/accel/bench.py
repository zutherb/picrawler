"""Coral against Hailo-10H on the same frames, with the vision service's own classes.

    python -m spikes.accel.bench frames  --out frames video.mp4 ...     # video -> JPEGs (ffmpeg)
    python -m spikes.accel.bench run     --card coral --models models --frames frames --out coral.json
    python -m spikes.accel.bench video   --card coral --models models --out coral-video.json video.mp4 ...
    python -m spikes.accel.bench compare coral.json hailo.json [--truth truth.json|truth.csv]

See README.md. Frames are decoded and scaled before the clock starts (on the
robot the camera's ISP does that), so the disk does not matter. public.py
fetches images with truth and videos that everybody can use.
"""
import argparse
import csv
import glob
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from fractions import Fraction

MODELS = {
    "coral": {"objects": "ssd_mobilenet_v2_coco_quant_postprocess_edgetpu.tflite",
              "faces": "ssd_mobilenet_v2_face_quant_postprocess_edgetpu.tflite",
              "depth": "midas_v2_1_small_quant_hpc0_edgetpu.tflite"},
    "hailo": {"objects": "yolov8s.hef", "faces": "scrfd_2.5g.hef", "depth": "scdepthv3.hef"},
    # the Coral's object model on the Hailo; no SSD face model or MiDaS is compiled for it,
    # so the smallest SCRFD and SC-DepthV3 stand in
    "hailo-ssd": {"objects": "ssd_mobilenet_v2.hef", "faces": "scrfd_500m.hef", "depth": "scdepthv3.hef"},
}
JOBS = ("objects", "faces", "depth")
WARMUP = 5


def read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def output(*command):
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def board_state():
    def degrees(path):
        value = read(path)
        return round(int(value) / 1000, 1) if value else None
    return {"pi_c": degrees("/sys/class/thermal/thermal_zone0/temp"),
            "coral_c": degrees("/sys/class/apex/apex_0/temp"),
            "throttled": output("vcgencmd", "get_throttled"), "load": os.getloadavg()[0]}


def pcie_links():
    """What each accelerator negotiated, e.g. 0x1ac1: 5.0 GT/s PCIe x1."""
    links = {}
    for device in glob.glob("/sys/bus/pci/devices/*"):
        vendor = read(device + "/vendor")
        if vendor in ("0x1ac1", "0x1e60"):
            links[vendor] = "%s x%s" % (read(device + "/current_link_speed"), read(device + "/current_link_width"))
    return links


def summary(samples):
    """samples: [(wall ms, cpu ms)]"""
    wall = sorted(w for w, _ in samples)
    return {"median_ms": round(statistics.median(wall), 2), "p95_ms": round(wall[int(len(wall) * 0.95)], 2),
            "cpu_ms": round(statistics.mean(c for _, c in samples), 2), "runs": len(samples)}


def make_jobs(card, folder, labels, aspect):
    """{job: (input size (w, h), function(frame) -> objects or None)}, including all pre- and postprocessing."""
    from services.vision.depth import TpuDepth, resample
    from services.vision.inference import make_detector
    from services.vision.privacy import Letterbox
    path = {job: os.path.join(folder, name) for job, name in MODELS[card].items()}
    objects = make_detector(path["objects"], labels, 0.4)
    faces = make_detector(path["faces"], None, 0.5, max_objects=20, faces=True)
    box = Letterbox(aspect, faces.input_size)
    if card.startswith("hailo"):
        from services.vision.hailo import HailoDepth
        depth = HailoDepth(path["depth"])
    else:
        depth = TpuDepth(path["depth"])

    def find_faces(frame):
        return [dict(f, box=box.unmap(f["box"])) for f in faces.detect(box(frame))[0]]

    def estimate_depth(frame):
        depth.predict(resample(frame, depth.size))

    return {"objects": (objects.input_size, lambda frame: objects.detect(frame)[0]),
            "faces": (objects.input_size, find_faces), "depth": (objects.input_size, estimate_depth)}


def run(args):
    import numpy as np
    from PIL import Image
    names = sorted(glob.glob(os.path.join(args.frames, "*.jpg")))
    if not names:
        raise SystemExit("no *.jpg in %s" % args.frames)
    with Image.open(names[0]) as first:
        aspect = first.width / first.height
    jobs = make_jobs(args.card, args.models, args.labels or os.path.join(args.models, "coco_labels.txt"), aspect)
    size = (args.lores, args.lores) if args.lores else jobs["objects"][0]
    if args.card == "coral" and size != jobs["objects"][0]:
        raise SystemExit("the Coral model only takes %dx%d" % jobs["objects"][0])
    frames = {}
    for name in names:
        with Image.open(name) as image:
            frames[os.path.basename(name)] = np.asarray(image.convert("RGB").resize(size, Image.BILINEAR))

    def timed(job, frame):
        wall, cpu = time.perf_counter(), time.process_time()
        found = jobs[job][1](frame)
        return ((time.perf_counter() - wall) * 1000, (time.process_time() - cpu) * 1000), found

    before, result, found = board_state(), {}, {}
    for job in JOBS:                                     # each model alone
        for frame in list(frames.values())[:WARMUP]:
            timed(job, frame)
        samples = []
        for _ in range(args.passes):
            for name, frame in frames.items():
                sample, objects = timed(job, frame)
                samples.append(sample)
                if objects is not None:
                    found.setdefault(job, {})[name] = objects
        result[job] = summary(samples)
    rounds = []
    for _ in range(args.passes):                         # all three per frame, as the service does
        for frame in frames.values():
            parts = [timed(job, frame)[0] for job in JOBS]
            rounds.append((sum(p[0] for p in parts), sum(p[1] for p in parts)))
    result["all in turn"] = summary(rounds)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"card": args.card, "frames": len(frames), "input": size, "kernel": platform.release(),
                   "pcie": pcie_links(), "before": before, "after": board_state(),
                   "timing": result, "found": found}, f, indent=1)
    print(timing_table([json.load(open(args.out, encoding="utf-8"))]))
    print("\nwritten to", args.out)


def probe(video):
    """(width, height, frames per second)"""
    text = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=width,height,r_frame_rate", "-of", "csv=p=0", video],
                          capture_output=True, text=True, check=True).stdout
    width, height, rate = text.strip().rstrip(",").split(",")[:3]
    return int(width), int(height), float(Fraction(rate))


def decode(video, size, seconds):
    import numpy as np
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-t", str(seconds), "-i", video, "-an", "-vsync", "0",
                          "-vf", "scale=%d:%d" % size, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, size[1], size[0], 3)


def play(count, fps, work, clock=time.perf_counter, sleep=time.sleep):
    """Frames arrive like from a camera, work(index) always takes the newest. -> (done, skipped, [age ms when done])"""
    start, last, done, ages = clock(), -1, 0, []
    while True:
        now = clock() - start
        index = int(now * fps + 1e-6)
        if index >= count:
            return done, count - done, ages
        if index == last:
            sleep(max(0.0, (last + 1) / fps - now))
            continue
        work(index)
        done, last = done + 1, index
        ages.append((clock() - start - index / fps) * 1000)


def blinks(labels):
    """labels: [set per frame]. Labels that are gone, or there, for a single frame only."""
    return sum(len((before & after) - now) + len(now - before - after)
               for before, now, after in zip(labels, labels[1:], labels[2:]))


def video(args):
    labels = args.labels or os.path.join(args.models, "coco_labels.txt")
    before, clips = board_state(), {}
    for path in args.videos:
        width, height, fps = probe(path)
        jobs = make_jobs(args.card, args.models, labels, width / height)
        frames = decode(path, jobs["objects"][0], args.seconds)
        for frame in frames[:WARMUP]:
            for job in JOBS:
                jobs[job][1](frame)
        clip = {"fps": round(fps, 2), "frames": len(frames)}
        for name, wanted in (("objects", JOBS[:1]), ("all", JOBS)):
            done, skipped, ages = play(len(frames), fps, lambda i: [jobs[job][1](frames[i]) for job in wanted])
            clip[name] = {"done_fps": round(done * fps / len(frames), 1), "skipped": skipped,
                          "age_p95_ms": round(sorted(ages)[int(len(ages) * 0.95)], 1)}
        # every frame, whatever the speed: otherwise the slower card would blink more
        seen = [{o["label"] for o in jobs["objects"][1](frame)} for frame in frames]
        clip["blinks_per_100"] = round(100 * blinks(seen) / len(frames), 1)
        clips[os.path.basename(path)] = clip
        print(path, json.dumps(clip), flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"card": args.card, "seconds": args.seconds, "kernel": platform.release(), "pcie": pcie_links(),
                   "before": before, "after": board_state(), "clips": clips}, f, indent=1)


def timing_table(results):
    lines = ["| | " + " | ".join("%s median / p95 / CPU ms" % r["card"] for r in results) + " |",
             "|---|" + "---|" * len(results)]
    for job in JOBS + ("all in turn",):
        cells = ["%(median_ms).1f / %(p95_ms).1f / %(cpu_ms).1f" % r["timing"][job] for r in results]
        lines.append("| %s | %s |" % (job, " | ".join(cells)))
    for key in ("pi_c", "coral_c", "throttled", "load"):
        cells = ["%s -> %s" % (r["before"][key], r["after"][key]) for r in results]
        lines.append("| %s | %s |" % (key, " | ".join(cells)))
    return "\n".join(lines)


def read_truth(path):
    """Lines 'frame.jpg,chair,chair,person' -> {frame: Counter}; a line with only the frame = nothing there."""
    with open(path, newline="", encoding="utf-8") as f:
        return {row[0].strip(): Counter(x.strip() for x in row[1:] if x.strip()) for row in csv.reader(f) if row}


def score(found, truth):
    """Counts per label and frame, not positions: (hits, missed, false alarms)."""
    hits = missed = false = 0
    for name, wanted in truth.items():
        got = Counter(o["label"] for o in found.get(name, []))
        same = sum((got & wanted).values())
        hits, missed, false = hits + same, missed + sum(wanted.values()) - same, false + sum(got.values()) - same
    return hits, missed, false


def iou(a, b, over=None):
    """Overlap of two boxes over their union, or over the area of `over`."""
    def area(box):
        return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    both = area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])
    whole = area(over) if over else area(a) + area(b) - both
    return both / whole if whole else 0.0


def match(found, truth, least=0.5):
    """Same label and IoU >= least, best score first. -> {label: [hits, missed, false alarms]}; crowds do not count."""
    table = {}
    for name, wanted in truth.items():
        free = [t for t in wanted if not t["crowd"]]
        for o in sorted(found.get(name, []), key=lambda o: -o["score"]):
            row = table.setdefault(o["label"], [0, 0, 0])
            best = max((t for t in free if t["label"] == o["label"]), key=lambda t: iou(o["box"], t["box"]), default=None)
            if best and iou(o["box"], best["box"]) >= least:
                free.remove(best)
                row[0] += 1
            elif not any(t["crowd"] and t["label"] == o["label"] and iou(o["box"], t["box"], o["box"]) >= least
                         for t in wanted):
                row[2] += 1
        for t in free:
            table.setdefault(t["label"], [0, 0, 0])[1] += 1
    return table


def quality(card, table):
    hits, missed, false = (sum(row[i] for row in table.values()) for i in range(3))
    worst = sorted(table.items(), key=lambda item: -item[1][2])[:5]
    return ("\n%s: %d of %d objects found (%.1f %%), %d false alarms, %.1f %% of its detections right\n"
            "  most false alarms: %s"
            % (card, hits, hits + missed, 100 * hits / max(1, hits + missed), false, 100 * hits / max(1, hits + false),
               ", ".join("%s %d" % (label, row[2]) for label, row in worst if row[2]) or "none"))


def compare(args):
    results = []
    for path in args.results:
        with open(path, encoding="utf-8") as f:
            results.append(json.load(f))
    if len({tuple(sorted(r["found"]["objects"])) for r in results}) > 1:
        raise SystemExit("the results come from different frames")
    print(timing_table(results))
    boxes = bool(args.truth) and args.truth.endswith(".json")
    if boxes:
        with open(args.truth, encoding="utf-8") as f:
            truth = json.load(f)
    else:
        truth = read_truth(args.truth) if args.truth else None
    for r in results:
        objects = r["found"]["objects"]
        if truth:
            unknown = set(truth) - set(objects)
            if unknown:
                raise SystemExit("%d frames of the truth file were not measured, e.g. %s" % (len(unknown), min(unknown)))
            if boxes:
                print(quality(r["card"], match(objects, truth)))
                continue
            print("\n%s: %d hits, %d missed, %d false alarms" % ((r["card"],) + score(objects, truth)))
        else:
            seen = Counter(o["label"] for found in objects.values() for o in found)
            listed = ", ".join("%s %d" % x for x in seen.most_common(12)) or "nothing"
            print("\n%s sees (unchecked): %s" % (r["card"], listed))


def extract(args):
    os.makedirs(args.out, exist_ok=True)
    for video in args.videos:
        stem = os.path.splitext(os.path.basename(video))[0]
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", video, "-vf", "fps=%s" % args.fps, "-q:v", "2",
                        os.path.join(args.out, stem + "-%04d.jpg")], check=True)
    print(len(glob.glob(os.path.join(args.out, "*.jpg"))), "frames in", args.out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("frames")
    p.add_argument("videos", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--fps", default="1")
    p.set_defaults(call=extract)
    p = commands.add_parser("run")
    p.add_argument("--card", choices=sorted(MODELS), required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--labels")
    p.add_argument("--frames", required=True)
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--lores", type=int, help="frame size handed over (default: the object model's input; "
                                             "300 = what the service's camera delivers today)")
    p.add_argument("--out", required=True)
    p.set_defaults(call=run)
    p = commands.add_parser("video")
    p.add_argument("videos", nargs="+")
    p.add_argument("--card", choices=sorted(MODELS), required=True)
    p.add_argument("--models", required=True)
    p.add_argument("--labels")
    p.add_argument("--seconds", type=float, default=20, help="of each video; its frames are kept in memory")
    p.add_argument("--out", required=True)
    p.set_defaults(call=video)
    p = commands.add_parser("compare")
    p.add_argument("results", nargs="+")
    p.add_argument("--truth")
    p.set_defaults(call=compare)
    args = parser.parse_args(argv)
    args.call(args)


if __name__ == "__main__":
    sys.exit(main())
