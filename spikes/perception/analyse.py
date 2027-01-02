"""Errors of camera, depth grid and ultrasonic sensor from record.py's file, next to what the simulation assumes.

    python3 analyse.py perception-20270102.jsonl

"assumed" are the numbers in learned_locomotion/goto/world.py (detect, floor, sonar).
"""
import json
import math
import statistics as st
import sys

CAMERA_CM = 9.0
ECHO_HALF_DEG = 7.5


def load(path):
    with open(path, encoding="utf-8") as f:
        scenes = [json.loads(line) for line in f if line.strip()]
    return list({s["scene"]: s for s in scenes}.values())                  # the last one of each name


def bearing(ahead, left):
    return math.degrees(math.atan2(left, ahead))


def span(truth):
    """(right, left) edge of the box in degrees."""
    half = truth["width_cm"] / 2
    return bearing(truth["ahead_cm"], truth["left_cm"] - half), bearing(truth["ahead_cm"], truth["left_cm"] + half)


def spread(values):
    return (st.median(values), st.pstdev(values)) if values else (None, None)


def text(value, form="%.1f"):
    return "-" if value is None else form % value


def echoes(scene):
    return [r.get("cm") for r in scene["rows"] if r["kind"] == "echo"]


def echo_line(scene):
    truth, all_ = scene["truth"], echoes(scene)
    if truth["what"] == "box" and truth["left_cm"] == 0:
        near = [c for c in all_ if c is not None and abs(c - truth["ahead_cm"]) <= max(10, 0.2 * truth["ahead_cm"])]
        off, std = spread([c - truth["ahead_cm"] for c in near])
        return {"n": len(all_), "right": len(near) / len(all_) if all_ else None, "off_cm": off, "std_cm": std}
    return {"n": len(all_), "median_cm": spread([c for c in all_ if c is not None])[0]}


def depth_line(scene, key):
    """Columns that look at the box: reported / true distance straight ahead. Lost: nothing reported."""
    truth = scene["truth"]
    right, left = span(truth)
    hit, lost, aside = [], 0, 0
    grids = [r for r in scene["rows"] if r["kind"] == "depth" and r.get(key)]
    for r in grids:
        step = abs(r[key][0]["bearing_deg"] - r[key][1]["bearing_deg"])
        inside = [c for c in r[key] if right <= c["bearing_deg"] <= left]
        if not inside:                                                      # narrower than a column: the nearest one
            middle = (right + left) / 2
            inside = [c for c in r[key] if abs(c["bearing_deg"] - middle) <= step / 2 + 0.1][:1]
        for c in inside:
            if c["cm"] is None:
                lost += 1
            else:
                hit.append(c["cm"] / truth["ahead_cm"])
        aside += sum(c["cm"] is not None and c["cm"] < 0.8 * truth["ahead_cm"] and
                     not right - step <= c["bearing_deg"] <= left + step for c in r[key])
    ratio, std = spread(hit)
    return {"n": len(grids), "ratio": ratio, "std": std, "lost": lost / (lost + len(hit)) if lost + len(hit) else None,
            "phantoms": aside / len(grids) if grids else None}


def person_line(scene):
    truth = scene["truth"]
    frames = [r for r in scene["rows"] if r["kind"] == "detections"]
    want, seen = bearing(truth["ahead_cm"], truth["left_cm"]), []
    for r in frames:
        people = [o for o in r.get("objects") or () if o.get("label") == "person" and o.get("bearing_deg") is not None]
        if people:
            seen.append(min(people, key=lambda o: abs(o["bearing_deg"] - want)))
    off, std = spread([o["bearing_deg"] - want for o in seen])
    far = math.hypot(truth["ahead_cm"], truth["left_cm"])
    feet = [o["floor_cm"] for o in seen if o.get("floor_cm")]
    angle, angle_std = spread([math.degrees(math.atan(CAMERA_CM / cm) - math.atan(CAMERA_CM / far)) for cm in feet])
    return {"n": len(frames), "missed": 1 - len(seen) / len(frames) if frames else None, "off_deg": off, "std_deg": std,
            "feet": len(feet) / len(seen) if seen else None, "cm": spread(feet)[0], "true_cm": far,
            "angle_deg": angle, "angle_std": angle_std}


def report(scenes):
    out = []
    say = out.append
    if any(s.get("motion") not in ("idle", None) for s in scenes):
        say("! the robot moved in: " + ", ".join(s["scene"] for s in scenes if s.get("motion") not in ("idle", None)))
    boxes = [s for s in scenes if s["truth"]["what"] == "box"]
    people = [s for s in scenes if s["truth"]["what"] == "person"]
    say("ULTRASONIC (assumed: 1 cm noise, 0-10 % missed, 0-3 % wrong)")
    for s in scenes:
        e = echo_line(s)
        say("  %-17s n %3d  " % (s["scene"], e["n"]) + (
            "right %s %%  off %s cm  noise %s cm" % (text(e["right"] and 100 * e["right"], "%.0f"), text(e["off_cm"]), text(e["std_cm"]))
            if "right" in e else "median %s cm" % text(e["median_cm"], "%.0f")))
    for key, name in (("columns", "with the echo"), ("columns_unanchored", "camera alone")):
        say("DEPTH COLUMNS, %s (assumed: ratio 1.00, noise 0.08, 5 %% lost, no phantoms)" % name)
        for s in boxes:
            d = depth_line(s, key)
            say("  %-17s n %3d  ratio %s  noise %s  lost %s %%  phantoms per picture %s" % (
                s["scene"], d["n"], text(d["ratio"], "%.2f"), text(d["std"], "%.2f"),
                text(None if d["lost"] is None else 100 * d["lost"], "%.0f"), text(d["phantoms"])))
    say("EACH COLUMN, left to right, median cm with the echo / camera alone; what the box does not explain is the room")
    for s in scenes:
        grids = [r for r in s["rows"] if r["kind"] == "depth" and r.get("columns") and r.get("columns_unanchored")]
        if grids:
            cells = ["%s/%s" % tuple(text(spread([r[key][i]["cm"] for r in grids if r[key][i]["cm"] is not None])[0], "%.0f")
                                     for key in ("columns", "columns_unanchored")) for i in range(len(grids[0]["columns"]))]
            tilt = spread([r["pitch"] for r in s["rows"] if r["kind"] == "imu" and r.get("pitch") is not None])[0]
            say("  %-17s pitch %s  %s" % (s["scene"], text(tilt), "  ".join(cells)))
    for s in scenes:
        if s["truth"]["what"] in (None, "edge"):
            grids = [r for r in s["rows"] if r["kind"] == "depth" and r.get("columns")]
            near = [c["cm"] for r in grids for c in r["columns"] if c["cm"] is not None and c["cm"] < 150]
            say("  %-17s n %3d  columns nearer than 150 cm: %s per picture, nearest %s cm" % (
                s["scene"], len(grids), text(len(near) / len(grids) if grids else None), text(min(near) if near else None, "%.0f")))
    say("PERSON (assumed: 2-20 % missed, bearing noise 1 deg, angle to the feet 0.35 deg)")
    for s in people:
        p = person_line(s)
        say("  %-17s n %3d  missed %s %%  bearing off %s noise %s deg  feet seen %s %%: %s instead of %.0f cm, angle off %s noise %s deg" % (
            s["scene"], p["n"], text(None if p["missed"] is None else 100 * p["missed"], "%.0f"), text(p["off_deg"]), text(p["std_deg"]),
            text(None if p["feet"] is None else 100 * p["feet"], "%.0f"), text(p["cm"], "%.0f"), p["true_cm"],
            text(p["angle_deg"], "%.2f"), text(p["angle_std"], "%.2f")))
    false = [s["scene"] for s in scenes if s["truth"]["what"] != "person" and any(
        o.get("label") == "person" for r in s["rows"] if r["kind"] == "detections" for o in r.get("objects") or ())]
    say("  a person reported where nobody was: %s" % (", ".join(false) or "never"))
    return "\n".join(out)


if __name__ == "__main__":
    print(report(load(sys.argv[1])))
