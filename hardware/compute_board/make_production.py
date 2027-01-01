"""What a board maker needs, from main_board.kicad_pcb -> production/

    python3 make_production.py KICAD_CONTENTS          e.g. ~/Applications/KiCad/KiCad.app/Contents

gerber.zip (copper, mask, paste, print, outline, drills), bom.csv and positions.csv in the columns JLCPCB asks for.
Refuses to write anything while KiCad's design check still finds errors or open connections, or simulate_layout.py a supply
that is open or too narrow for its current (KiCad does not know the currents). The maker has to fill and
cap the vias (many are in pads).
"""
import csv
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import zipfile

import design
import make_bom

HERE = pathlib.Path(__file__).parent
BOARD = HERE / "main_board.kicad_pcb"
LAYERS = "F.Cu,In1.Cu,In2.Cu,In3.Cu,In4.Cu,B.Cu,F.Mask,B.Mask,F.Paste,B.Paste,F.SilkS,B.SilkS,Edge.Cuts"
HARMLESS = {("hole_clearance", "H5"), ("hole_clearance", "H6")}                  # the solder rings of the two card spacers around their own holes


# closer than the library likes, looked at one by one: the bodies do not touch
NARROW = ({"C10", "C21"}, {"D5", "J41"}, {"H1", "J54"},
          # around the converters, at least 0.24 mm between pads and largest bodies: the shorter the way from chip to coil, the better
          {"L2", "C14"}, {"L2", "C18"}, {"L2", "C20"}, {"L2", "C22"}, {"C18", "C19"}, {"U3", "C14"}, {"U4", "C27"}, {"U5", "C40"}, {"U5", "L4"}, {"L4", "C38"},
          # around the guards and the charger, measured the same way: 0.22 mm and more
          {"C153", "C43"}, {"C150", "J13"}, {"C152", "R139"}, {"C154", "L1"}, {"C101", "R140"}, {"R142", "U13"}, {"C60", "R42"}, {"C7", "U1"}, {"C7", "U9"}, {"C152", "U26"},
          {"C155", "C21"}, {"C155", "C10"}, {"C10", "C11"}, {"R15", "U16"})


def harmless(kind, refs):
    if len(refs) == 1 and (kind, *refs) in HARMLESS:
        return True
    if kind in ("courtyards_overlap", "npth_inside_courtyard"):                 # low parts under the module (it stands on its plugs), plugs side by side
        return "M1" in refs or all(r[0] == "J" for r in refs) or refs in NARROW
    return False


def check(cli):
    with tempfile.TemporaryDirectory() as d:
        out = pathlib.Path(d) / "drc.json"
        subprocess.run([cli, "pcb", "drc", "--severity-error", "--format", "json", "-o", str(out), str(BOARD)], check=True, capture_output=True)
        r = json.loads(out.read_text())
    bad = []
    for v in r["violations"]:
        refs = {m for i in v["items"] for m in re.findall(r"\b(?:of|Footprint) ([A-Z]+\d+)\b", i["description"])}
        if not harmless(v["type"], refs):
            bad.append("%s: %s" % (v["type"], " | ".join(i["description"] for i in v["items"])))
    bad += ["open: " + " | ".join(i["description"] for i in v["items"]) for v in r["unconnected_items"]]
    return bad


def main(contents):
    cli = str(pathlib.Path(contents).expanduser() / "MacOS/kicad-cli")
    bad = check(cli) + ["copper: " + q for q in json.loads((HERE / "resistance.json").read_text()).get("faults", ["not checked, run simulate_layout.py"])] + make_bom.blockers()
    if bad:
        sys.exit("%d errors, nothing written:\n  %s" % (len(bad), "\n  ".join(bad[:40])))
    out = HERE / "production"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([cli, "pcb", "export", "gerbers", "-l", LAYERS, "--subtract-soldermask", "-o", d + "/", str(BOARD)], check=True, capture_output=True)
        subprocess.run([cli, "pcb", "export", "drill", "--excellon-separate-th", "-o", d + "/", str(BOARD)], check=True, capture_output=True)
        with zipfile.ZipFile(out / "gerber.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(pathlib.Path(d).iterdir()):
                z.write(f, f.name)
            print("gerber.zip: %d files" % len(z.namelist()))
        subprocess.run([cli, "pcb", "export", "pos", "--format", "csv", "--units", "mm", "--exclude-dnp", "-o", d + "/pos.csv", str(BOARD)], check=True, capture_output=True)
        with open(d + "/pos.csv", newline="") as f:
            rows = list(csv.DictReader(f))
    where = {r["Ref"]: (float(r["PosX"]), float(r["PosY"]), "Top" if r["Side"] == "top" else "Bottom", float(r["Rot"])) for r in rows}
    x, y, side, turn = where.pop("M1")                                           # the module itself is plugged on later
    assert turn == 0
    for ref, (dx, dy) in zip(("M1A", "M1B"), design.MODULE_PLUG[1]):
        where[ref] = (x + dx, y - dy, side, turn)
    kinds = {k[1:]: refs for k, refs in make_bom.kinds().items() if k[0] == make_bom.MACHINE}
    refs = [ref for group in kinds.values() for ref in group]
    missing = [ref for ref in refs if ref not in where]
    if missing:
        sys.exit("no position for " + " ".join(missing))
    with open(out / "positions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Designator", "Mid X", "Mid Y", "Layer", "Rotation"])
        w.writerows([ref, *("%.4f" % v for v in where[ref][:2]), *where[ref][2:]] for ref in refs)
    with open(out / "bom.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Comment", "Designator", "Footprint"])
        w.writerows([part or package, ",".join(group), package] for (part, package), group in sorted(kinds.items()))
    print("%d parts of %d kinds placed by machine" % (len(refs), len(kinds)))


if __name__ == "__main__":
    main(*sys.argv[1:])
