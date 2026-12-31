"""bom.csv: one line per part type, for a quote. "by hand" = through-hole, soldered at home to save assembly; "not fitted" = the place stays empty.

    python3 make_bom.py

Ratings and evidence come from parts.csv. status there: BELEGT = maker's data sheet or a distributor's page with the same number (source),
UNBELEGT = not shown by a source yet, BLOCKER = must not be made like this: make_production.py stops.
"""
import csv
import json
import pathlib

import design

HERE = pathlib.Path(__file__).parent
MACHINE, HAND, NOT = "machine", "by hand", "not fitted"


def numbers():
    """{order number: line of parts.csv}"""
    with open(HERE / "parts.csv", newline="") as f:
        return {r["mpn"]: r for r in csv.DictReader(f)}


def kinds():
    """{(assembly, order number, footprint): references}"""
    sizes = json.loads((HERE / "sizes.json").read_text())
    found = {}
    for p in design.PARTS:
        name = p["footprint"].split(":")[1]
        if p["ref"] == "M1":                                                     # plugged on later
            continue
        bare = "SolderJumper" in name
        by_hand = sizes[p["ref"]][2] and "USB_C" not in name and "HDMI" not in name
        how = NOT if bare or not p["fit"] else HAND if by_hand else MACHINE
        part = "bare pads" if bare else p["mpn"]
        assert part, "no order number for " + p["ref"]
        found.setdefault((how, part, name), []).append(p["ref"])
    spacers = ["H%d" % (len(design.HOLES) + 1 + i) for i in range(len(design.CARD_SCREW))]
    found[MACHINE, design.SPACER[1], design.SPACER[0].split(":")[1]] = spacers
    found[MACHINE, design.MODULE_PLUG[0], "plug of the module"] = ["M1A", "M1B"]
    return found


def blockers():
    known = numbers()
    return ["parts list: %s (%s): %s" % (part, " ".join(refs), known[part]["note"])
            for (how, part, _), refs in kinds().items() if how != NOT and known[part]["status"] == "BLOCKER"]


def lines():
    known, value = numbers(), {p["ref"]: p["value"] for p in design.PARTS}
    out = []
    for (how, part, name), refs in sorted(kinds().items()):
        k = known.get(part, {})
        shown = value.get(refs[0], "") if name.startswith(("R_", "C_", "CP_", "L_", "TDK")) else ""
        out.append((how, part, k.get("manufacturer", ""), shown, k.get("rating", ""), k.get("dielectric", ""), name, len(refs), " ".join(refs), k.get("status", ""), k.get("note", "")))
    return out


if __name__ == "__main__":
    rows = lines()
    with open(HERE / "bom.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([("assembly", "part", "manufacturer", "value", "rating", "dielectric", "footprint", "number", "references", "status", "note"), *rows])
    for kind in (MACHINE, HAND, NOT):
        print(kind + ":", len([r for r in rows if r[0] == kind]), "types,", sum(r[7] for r in rows if r[0] == kind), "parts")
    print("UNBELEGT:", " ".join(r[1] for r in rows if r[9] == "UNBELEGT"))
    print("\n".join("BLOCKER: " + b for b in blockers()))
