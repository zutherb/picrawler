"""On the robot: what camera, depth grid and ultrasonic sensor report for things at known places.

    python record.py            all scenes; Ctrl+C ends, the next start goes on where it was
    python record.py --list     only show the scenes

Listens only, the robot is not moved. It has to STAND: the distances are worked out from the standing
camera's height. No pictures are kept, only the services' numbers, one line per message.
"""
import argparse
import json
import os
import threading
import time
import urllib.request

TOPICS = {"sensor/vision/detections": "detections", "sensor/vision/depth": "depth", "sensor/vision/floor": "floor",
          "sensor/ultrasonic/distance": "echo", "sensor/imu/attitude": "imu"}
KEEP = {"depth": ("status", "columns", "columns_unanchored", "echo_anchor", "drop_cm", "cm", "obstacle", "max_cm"),
        "detections": ("objects",), "floor": ("bands",), "echo": ("cm",), "imu": ("roll", "pitch")}
STREAM = "http://127.0.0.1:8081/stream.mjpg"
SECONDS, SETTLE_S = 10.0, 2.0

# name, what, cm ahead of the camera, cm to the left of the middle (negative: right), what to do
SCENES = [
    ("room", None, None, None, "Karton weg. Das Zimmer, wie es ist, bleibt so."),
    ("box-30", "box", 30, 0, "Karton 30 cm vor der Kamera, mittig."),
    ("box-50", "box", 50, 0, "Karton 50 cm, mittig."),
    ("box-70", "box", 70, 0, "Karton 70 cm, mittig."),
    ("box-50-left", "box", 50, 25, "Karton 50 cm nach vorn, Mitte 25 cm nach LINKS (vom Roboter aus)."),
    ("box-50-right", "box", 50, -25, "Karton 50 cm nach vorn, Mitte 25 cm nach RECHTS (vom Roboter aus)."),
    ("person-100", "person", 100, 0, "Karton weg. Du stehst 100 cm vor der Kamera (Fussspitzen), mittig. Kein Platz: s."),
]


class Collector:
    """Keeps what arrives while a scene runs; safe to call from the MQTT thread."""

    def __init__(self, clock=time.monotonic):
        self._clock, self._lock = clock, threading.Lock()
        self._rows, self._since = None, 0.0
        self.motion = None

    def on_message(self, suffix, payload, retain=False):
        if not isinstance(payload, dict):
            return
        if suffix == "state/motion":
            self.motion = payload.get("status")
        kind = TOPICS.get(suffix)
        if kind is None or retain:
            return
        with self._lock:
            if self._rows is not None:
                row = {k: payload[k] for k in KEEP[kind] if k in payload}
                self._rows.append(dict(row, kind=kind, t=round(self._clock() - self._since, 2)))

    def start(self):
        with self._lock:
            self._rows, self._since = [], self._clock()

    def stop(self):
        with self._lock:
            rows, self._rows = self._rows, None
        return rows


def median(values):
    values = sorted(values)
    return values[len(values) // 2] if values else None


def summary(rows):
    """One line for the person at the robot: did the services answer, and roughly what."""
    of = {k: [r for r in rows if r["kind"] == k] for k in KEEP}
    echo = [r["cm"] for r in of["echo"] if r.get("cm") is not None]
    ahead = []
    for r in of["depth"]:
        near = [c["cm"] for c in r.get("columns") or () if abs(c["bearing_deg"]) < 15 and c.get("cm") is not None]
        if near:
            ahead.append(min(near))
    people = sum(any(o.get("label") == "person" for o in r.get("objects") or ()) for r in of["detections"])
    show = lambda v: "-" if v is None else "%.0f cm" % v                                             # noqa: E731
    tilt = median([r["pitch"] for r in of["imu"] if r.get("pitch") is not None])
    return "Ultraschall %s (%d)   virtueller ToF vorn %s (%d)   Person in %d von %d Bildern   Neigung %s" % (
        show(median(echo)), len(of["echo"]), show(median(ahead)), len(of["depth"]), people, len(of["detections"]),
        "-" if tilt is None else "%.1f Grad" % tilt)


def missing(rows):
    seen = {r["kind"] for r in rows}
    names = {"detections": "Objekterkennung", "depth": "virtueller ToF", "echo": "Ultraschall"}
    return [names[k] for k in names if k not in seen]


def watch_stream(stop):
    """A viewer keeps the networks awake, which otherwise rest while the robot stands still. The pictures are thrown away."""
    while not stop.is_set():
        try:
            with urllib.request.urlopen(STREAM, timeout=5) as stream:
                while not stop.is_set() and stream.read(65536):
                    pass
        except OSError:
            stop.wait(1.0)


def done(path):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["scene"] for line in f if line.strip()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/perception-%s.jsonl" % time.strftime("%Y%m%d")))
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        for name, *_, text in SCENES:
            print("%-17s %s" % (name, text))
        return
    from services.common import config
    from services.common.mqtt import Bus
    box = Collector()
    bus = Bus(config.load("/etc/picrawler/cli.toml"), client_id="picrawler-cli-perception")
    bus.on_message = box.on_message
    for topic in (*TOPICS, "state/motion"):
        bus.subscribe(topic, 0)
    stop = threading.Event()
    threading.Thread(target=watch_stream, args=(stop,), daemon=True).start()
    bus.start()
    try:
        width = None
        print("Der Roboter muss STEHEN. Abstand immer ab der Kamera messen, am Boden entlang.")
        while width is None:
            try:
                width = float(input("Wie breit ist der Karton in cm? ").replace(",", "."))
            except ValueError:
                pass
        skip = done(args.out)
        for name, what, ahead, left, text in SCENES:
            if name in skip:
                continue
            while True:
                answer = input("\n%s\n  Enter = messen, s = auslassen: " % text).strip().lower()
                if answer == "s":
                    break
                time.sleep(SETTLE_S)
                box.start()
                time.sleep(SECONDS)
                rows = box.stop()
                print("  " + summary(rows))
                if missing(rows):
                    print("  ACHTUNG, nichts gehoert von: %s" % ", ".join(missing(rows)))
                if input("  Enter = weiter, w = wiederholen: ").strip().lower() == "w":
                    continue
                truth = {"what": what, "ahead_cm": ahead, "left_cm": left, "width_cm": width if what == "box" else None}
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"scene": name, "truth": truth, "motion": box.motion, "rows": rows}) + "\n")
                break
        print("\nFertig: %s" % args.out)
    except (KeyboardInterrupt, EOFError):
        print("\nBeendet. Bisher gespeichert: %s" % args.out)
    finally:
        stop.set()
        bus.stop()


if __name__ == "__main__":
    main()
