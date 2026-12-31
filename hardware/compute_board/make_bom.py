"""bom.csv: one line per part type, for a quote. "by hand" = through-hole, soldered at home to save assembly.

    python3 make_bom.py
"""
import csv
import json
import pathlib

import design

HERE = pathlib.Path(__file__).parent


def kinds():
    """{(by hand?, part, footprint): references}"""
    sizes = json.loads((HERE / "sizes.json").read_text())
    found = {}
    for p in design.PARTS:
        name = p["footprint"].split(":")[1]
        if p["ref"] == "M1" or "SolderJumper" in name or not p["fit"]:
            continue
        # the value of a plug or a light is only its label on the board
        value = p["mpn"] or (p["value"].split()[-1] if "LED" in name else p["value"] if name.startswith(("R_", "C_", "CP_")) else "")
        by_hand = "by hand" if sizes[p["ref"]][2] and "USB_C" not in name and "HDMI" not in name else ""
        found.setdefault((by_hand, value, name), []).append(p["ref"])
    spacers = ["H%d" % (len(design.HOLES) + 1 + i) for i in range(len(design.CARD_SCREW))]
    found["", design.SPACER[1], design.SPACER[0].split(":")[1]] = spacers
    found["", design.MODULE_PLUG[0], "plug of the module"] = ["M1A", "M1B"]
    return found


def lines():
    return sorted((by_hand, value, name, len(refs), " ".join(refs)) for (by_hand, value, name), refs in kinds().items())


if __name__ == "__main__":
    rows = lines()
    with open(HERE / "bom.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([("assembly", "part", "footprint", "number", "references"), *rows])
    for kind in ("", "by hand"):
        print(kind or "by machine", len([r for r in rows if r[0] == kind]), "types,", sum(r[3] for r in rows if r[0] == kind), "parts")
