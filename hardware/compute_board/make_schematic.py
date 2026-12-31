"""design.py -> main_board.kicad_sch: every part with its nets as labels, grouped by function.

    python make_schematic.py KICAD_SHARE      (KiCad.app/Contents/SharedSupport on a Mac, /usr/share/kicad on Linux)
"""
import json
import pathlib
import re
import sys

import design
import make_library
from make_library import uid

HERE = pathlib.Path(__file__).parent
ROOT = uid("root")
FONT = "(effects (font (size 1.27 1.27))%s)"


def parse(text):
    stack = [[]]
    for m in re.finditer(r'"(?:\\.|[^"\\])*"|[()]|[^\s()]+', text):
        token = m.group()
        if token == "(":
            stack.append([])
        elif token == ")":
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(token)
    return stack[0][0]


def dump(x):
    return "(" + " ".join(dump(v) if isinstance(v, list) else v for v in x) + ")"


def find_pins(symbol):
    for part in symbol:
        if isinstance(part, list) and part[0] == "symbol":
            yield from find_pins(part)
        elif isinstance(part, list) and part[0] == "pin":
            d = {v[0]: v for v in part if isinstance(v, list)}
            x, y, angle = (float(v) for v in d["at"][1:4])
            yield d["number"][1].strip('"'), x, y, angle


class Library:
    def __init__(self, share):
        self.share, self.files, self.used = pathlib.Path(share) / "symbols", {}, {}

    def pins(self, name):
        if name not in self.used:
            lib, symbol = name.split(":")
            if lib == "own":
                self.used[name] = parse(make_library.symbol_text(symbol, "own:"))
            else:
                if lib not in self.files:
                    self.files[lib] = parse((self.share / (lib + ".kicad_sym")).read_text(encoding="utf-8"))
                def find(wanted):
                    return next(s for s in self.files[lib] if isinstance(s, list) and s[0] == "symbol" and s[1] == '"%s"' % wanted)

                found = find(symbol)
                base = next((v[1].strip('"') for v in found if isinstance(v, list) and v[0] == "extends"), None)
                if base:                                                         # inherits pins and drawing: flatten it
                    own = {v[1]: v for v in found if isinstance(v, list) and v[0] == "property"}
                    flat = [own.pop(v[1], v) if isinstance(v, list) and v[0] == "property" else v for v in find(base)[2:]]
                    flat = [[v[0], v[1].replace(base + "_", symbol + "_"), *v[2:]] if isinstance(v, list) and v[0] == "symbol" else v for v in flat]
                    found = ["symbol", symbol, *flat]
                self.used[name] = [found[0], '"%s"' % name, *found[2:]]
        return list(find_pins(self.used[name]))


def place(lib, p, x, y):
    """Symbol at x, y with a label on each pin. Returns text."""
    pins = lib.pins(p["symbol"])
    ys = [py for _, _, py, _ in pins] or [0]
    out = ['(symbol (lib_id "%s") (at %.2f %.2f 0) (unit 1) (exclude_from_sim no) (in_bom yes) (on_board yes) (dnp %s) (uuid "%s")'
           % (p["symbol"], x, y, "no" if p["fit"] else "yes", uid(p["ref"]))]
    small = len(pins) <= 2 and abs(pins[0][1]) < 1
    rx, ry = (x + 2.54, y - 1.27) if small else (x, y - max(ys) - 5.08)
    justify = " (justify left)" if small else ""
    for key, value, dx, dy, hide in (("Reference", p["ref"], 0, 0, ""), ("Value", p["value"], 0, 2.54, ""), ("Footprint", p["footprint"], 0, 0, " (hide yes)"),
                                     ("MPN", p["mpn"], 0, 0, " (hide yes)")):
        out.append('(property "%s" "%s" (at %.2f %.2f 0)%s %s)' % (key, value, rx + dx, ry + dy, hide, FONT % justify))
    out.append('(instances (project "main_board" (path "/%s" (reference "%s") (unit 1)))))' % (ROOT, p["ref"]))
    done = set()
    for no, px, py, angle in pins:
        assert no in p["nets"], "%s pin %s has no net" % (p["ref"], no)
        net, wx, wy = p["nets"][no], x + px, y - py
        if (round(wx, 2), round(wy, 2)) in done:
            continue
        done.add((round(wx, 2), round(wy, 2)))
        if net is None:
            out.append('(no_connect (at %.2f %.2f) (uuid "%s"))' % (wx, wy, uid(p["ref"], no, "nc")))
            continue
        turn = {0: 180, 180: 0, 90: 270, 270: 90}[int(angle) % 360]        # away from the part
        side = " (justify right)" if turn in (180, 270) else " (justify left)"
        out.append('(global_label "%s" (shape passive) (at %.2f %.2f %d) %s (uuid "%s"))' % (net, wx, wy, turn, FONT % side, uid(p["ref"], no)))
    assert set(p["nets"]) == {n for n, *_ in pins}, "%s: pins of design and symbol differ" % p["ref"]
    return "\n".join(out)


def main(share):
    make_library.main()
    lib, out = Library(share), []
    groups = list(dict.fromkeys(p["group"] for p in design.PARTS))
    width, bottom = 370.0, 1050.0                                                 # columns on a sheet of 1580 x 1100 mm
    x0, y0 = 25.4, 30.48
    for g in groups:
        placed, x, y, row = [], 0, 0, 0
        for p in sorted((p for p in design.PARTS if p["group"] == g), key=lambda p: -len(p["nets"])):
            pins = lib.pins(p["symbol"])
            xs, ys = [v[1] for v in pins], [v[2] for v in pins]
            w = max(xs) - min(xs) + 48.26 if len(pins) > 2 else 30.48
            h = max(ys) - min(ys) + (22.86 if len(pins) > 2 else 33.02)
            if x and x + w > width:
                x, y, row = 0, y + row, 0
            placed.append((p, x - min(xs) + 22.86 if len(pins) > 2 else x + 12.7, y + max(ys) + 12.7))
            x, row = x + w, max(row, h)
        if y0 + y + row > bottom:
            x0, y0 = x0 + width + 12.7, 30.48
        assert x0 + width < 1580 and y0 + y + row <= bottom, "the sheet is full at: " + g
        out.append('(text "%s" (exclude_from_sim no) (at %.2f %.2f 0) (effects (font (size 3 3) bold) (justify left)) (uuid "%s"))' % (g, x0, y0 - 5.08, uid(g)))
        out += [place(lib, p, round((x0 + px) / 1.27) * 1.27, round((y0 + py) / 1.27) * 1.27) for p, px, py in placed]
        y0 += y + row + 12.7
    print("sheet used up to x %.0f, y %.0f" % (x0 + width, y0))
    for i, net in enumerate(design.FLAGS):
        lib.pins("power:PWR_FLAG")
        x, y = 38.1 + 25.4 * i, 1080.77
        out.append('(symbol (lib_id "power:PWR_FLAG") (at %.2f %.2f 0) (unit 1) (in_bom no) (on_board no) (uuid "%s") (property "Reference" "#FLG%d" (at %.2f %.2f 0) (hide yes) %s)'
                   ' (property "Value" "PWR_FLAG" (at %.2f %.2f 0) %s) (instances (project "main_board" (path "/%s" (reference "#FLG%d") (unit 1)))))'
                   % (x, y, uid("flag", net), i + 1, x, y, FONT % "", x, y - 5.08, FONT % "", ROOT, i + 1))
        out.append('(global_label "%s" (shape passive) (at %.2f %.2f 270) %s (uuid "%s"))' % (net, x, y, FONT % " (justify right)", uid("flag", net, "label")))
    screws = [("M2.5", "MountingHole:MountingHole_2.7mm_M2.5", "")] * len(design.HOLES) + [("M2 spacer, " + card, *design.SPACER) for card in ("NVMe", "Hailo")]
    for i, (value, footprint, mpn) in enumerate(screws):
        lib.pins("Mechanical:MountingHole")
        x, y = 508.0 + 25.4 * i, 1080.77
        out.append('(symbol (lib_id "Mechanical:MountingHole") (at %.2f %.2f 0) (unit 1) (in_bom %s) (on_board yes) (uuid "%s") (property "Reference" "H%d" (at %.2f %.2f 0) %s)'
                   ' (property "Value" "%s" (at %.2f %.2f 0) %s) (property "Footprint" "%s" (at %.2f %.2f 0) (hide yes) %s) (property "MPN" "%s" (at %.2f %.2f 0) (hide yes) %s)'
                   ' (instances (project "main_board" (path "/%s" (reference "H%d") (unit 1)))))'
                   % (x, y, "yes" if mpn else "no", uid("hole", i), i + 1, x, y - 5.08, FONT % "", value, x, y + 5.08, FONT % "", footprint, x, y, FONT % "", mpn, x, y, FONT % "", ROOT, i + 1))
    text = '(kicad_sch (version 20250114) (generator "picrawler") (uuid "%s") (paper "User" 1580 1100)\n(title_block (title "PiCrawler main board") (rev "A, untested"))\n(lib_symbols\n%s)\n%s\n(sheet_instances (path "/" (page "1"))))\n' % (
        ROOT, "\n".join(dump(s) for s in lib.used.values()), "\n".join(out))
    (HERE / "main_board.kicad_sch").write_text(text, encoding="utf-8")
    # what a usual 6-layer order allows; KiCad's checks read it from here
    rules = {"min_clearance": 0.1, "min_track_width": 0.1, "min_via_diameter": 0.35, "min_via_annular_width": 0.075, "min_through_hole_diameter": 0.2, "min_copper_edge_clearance": 0.3,
             "min_hole_to_hole": 0.25, "min_hole_clearance": 0.18, "min_text_height": 0.6, "min_text_thickness": 0.08, "min_resolved_spokes": 1}
    net_class = {"name": "Default", "clearance": 0.1, "track_width": 0.13, "via_diameter": 0.45, "via_drill": 0.2, "priority": 2147483647}
    project = {"meta": {"filename": "main_board.kicad_pro", "version": 3}, "board": {"design_settings": {"rules": rules}},
               "net_settings": {"classes": [net_class], "meta": {"version": 4}}}
    (HERE / "main_board.kicad_pro").write_text(json.dumps(project, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
