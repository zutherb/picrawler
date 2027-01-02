"""own.kicad_sym and own.pretty: the parts KiCad's libraries do not have. Called by the other two scripts."""
import pathlib
import uuid

from design import ROWS, SWITCH_LANDS, SYMBOLS

HERE = pathlib.Path(__file__).parent
# land patterns from TI's drawings 4224047 (RPA0010A) and 4225183 (RPW0010A) and TDK's data sheet (SPM7054VT-D, body at its largest): pad, x, y, width, height (mm, y down)
FOOTPRINTS = {
    "TI_RPA0010A": (3.0, [("1", -1.4, -0.75, 0.6, 0.25), ("2", -1.4, -0.25, 0.6, 0.25), ("3", -1.4, 0.25, 0.6, 0.25), ("4", -1.4, 0.75, 0.6, 0.25),
                          ("5", -0.93, 1.4, 0.25, 0.6), ("6", 0.37, 0.85, 0.25, 1.7), ("7", 0.87, 1.4, 0.25, 0.6),
                          ("8", 0.95, -0.65, 0.4, 2.1), ("8", 1.355, -0.75, 0.71, 0.25), ("8", 1.355, -0.25, 0.71, 0.25), ("8", 1.355, 0.25, 0.71, 0.25),
                          ("9", -0.21, -0.65, 0.4, 2.1), ("10", -0.93, -1.4, 0.25, 0.6)]),
    "TI_RPW0010A": (2.0, [("1", -0.9, -0.7, 0.6, 0.3), ("1", -0.725, -0.875, 0.25, 0.65), ("2", -0.9, -0.225, 0.6, 0.25), ("3", -0.9, 0.225, 0.6, 0.25),
                          ("4", -0.9, 0.7, 0.6, 0.3), ("4", -0.725, 0.875, 0.25, 0.65), ("5", -0.25, 0, 0.3, 2.4), ("6", 0.25, 0, 0.3, 2.4),
                          ("7", 0.9, 0.7, 0.6, 0.3), ("7", 0.725, 0.875, 0.25, 0.65), ("8", 0.9, 0.225, 0.6, 0.25), ("9", 0.9, -0.225, 0.6, 0.25),
                          ("10", 0.9, -0.7, 0.6, 0.3), ("10", 0.725, -0.875, 0.25, 0.65)]),
    "TDK_SPM7054VT": ((7.9, 7.4), [("1", -2.975, 0, 2.85, 3.3), ("2", 2.975, 0, 2.85, 3.3)]),
}

# a usual 0805 resistor whose ends are tapped under its body (pads 3 and 4, copper only): the copper of the big current is not measured
FOOTPRINTS["SHUNT_0805_KELVIN"] = ((2.0, 1.25), [("1", -0.9125, 0, 1.025, 1.4), ("2", 0.9125, 0, 1.025, 1.4), ("3", -0.31, 0.425, 0.2, 1.45), ("4", 0.31, 0.425, 0.2, 1.45)])
TIES = {"SHUNT_0805_KELVIN": ({"1": "3", "2": "4"})}


def switch_pads():
    """Diodes DS39931, figure 14-1 (recommended land pattern) and 14-2: two staggered rows, four 1.0 V bars, ground in the middle."""
    pads = []
    for land in SWITCH_LANDS:
        row, column = land.rstrip("0123456789"), int(land.lstrip("ABCDEFGHJKLMNPRTUVWY"))
        if row in ("A", "AR") or (row in ("B", "AP") and column not in (1, 35)):
            far = 4.725 if row in ("A", "AR") else 4.175
            pads.append((land, (column - 18) * 0.25, -far if row in ("A", "B") else far, 0.2, 0.35))
        else:
            far = 4.725 if column in (1, 35) else 4.175
            y = {"B": -4.25, "AP": 4.25}.get(row, (ROWS.index(row) - 17) * 0.25)
            pads.append((land, -far if column < 3 else far, y, 0.35, 0.2))
    return pads + [("T", 0, -3.3, 6.0, 0.2), ("B", 0, 3.3, 6.0, 0.2), ("L", -3.3, 0, 0.2, 6.0), ("R", 3.3, 0, 0.2, 6.0), ("GND", 0, 0, 6.0, 6.0)]


def cm5_pads():
    """CM5 data sheet: two 100-pin DF40 connectors; landscape, origin in the middle of the 55 x 40 mm module."""
    pads = []
    for first, x in ((1, -2.04), (101, 31.96)):
        for i in range(100):
            px, py = x + 3.08 * (i % 2), -31.3 + 0.4 * (i // 2)
            pads.append((str(first + i), py + 24, 16.5 - px, 0.7, 0.2))
    return [(n, x, y, h, w) for n, x, y, w, h in pads]


FOOTPRINTS["Diodes_aQFN136"] = (10.0, switch_pads())
FOOTPRINTS["CM5_landscape"] = (None, cm5_pads())


def uid(*key):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "picrawler/compute_board/" + "/".join(map(str, key))))


def symbol_pins(name):
    """[(pin, name, type, x, y, angle)] in symbol coordinates (y up)."""
    pins = SYMBOLS[name]
    half = (len(pins) + 1) // 2
    top = (half - 1) * 1.27 // 1.27 * 1.27
    return [(no, label, kind, *((-12.7, top - 2.54 * i, 0) if i < half else (12.7, top - 2.54 * (i - half), 180)))
            for i, (no, label, kind) in enumerate(pins)]


def symbol_text(name, prefix=""):
    effects = "(effects (font (size 1.27 1.27)))"
    pins = symbol_pins(name)
    half = max(y for *_, y, _ in pins) + 2.54
    ref = {"AO4407A": "Q", "CM5": "M", "M2_KEY_M": "J"}.get(name, "U")
    out = ['(symbol "%s%s" (pin_names (offset 1.016)) (exclude_from_sim no) (in_bom yes) (on_board yes)' % (prefix, name),
           '(property "Reference" "%s" (at 0 %.2f 0) %s)' % (ref, half + 1.27, effects),
           '(property "Value" "%s" (at 0 %.2f 0) %s)' % (name, -half - 1.27, effects),
           '(symbol "%s_0_1" (rectangle (start -10.16 %.2f) (end 10.16 %.2f) (stroke (width 0.254) (type default)) (fill (type background))))'
           % (name, half, -half), '(symbol "%s_1_1"' % name]
    out += ['(pin %s line (at %.2f %.2f %d) (length 2.54) (name "%s" %s) (number "%s" %s))' % (kind, x, y, a, label, effects, no, effects)
            for no, label, kind, x, y, a in pins]
    return "\n".join(out) + "))"


def main():
    body = "\n".join(symbol_text(n) for n in SYMBOLS)
    (HERE / "own.kicad_sym").write_text('(kicad_symbol_lib (version 20241209) (generator "picrawler")\n%s)\n' % body)
    folder = HERE / "own.pretty"
    folder.mkdir(exist_ok=True)
    for name, (size, pads) in FOOTPRINTS.items():
        if size is None:                                                        # the module: bigger than its pads, four holes
            half = (27.5, 20.0)
        else:
            half = tuple(v / 2 for v in size) if isinstance(size, tuple) else (size / 2, size / 2)
        (h, hy), (c, cy) = half, (half[0] + 0.55, half[1] + 0.55)
        text = ['(footprint "%s" (version 20241229) (generator "picrawler") (layer "F.Cu") (attr smd)' % name,
                '(property "Reference" "REF**" (at 0 %.2f 0) (layer "F.SilkS") (effects (font (size 0.8 0.8) (thickness 0.12))))' % (-cy - 0.6),
                '(property "Value" "%s" (at 0 %.2f 0) (layer "F.Fab") (effects (font (size 0.5 0.5) (thickness 0.08))))' % (name, cy + 0.6),
                '(fp_rect (start %.2f %.2f) (end %.2f %.2f) (stroke (width 0.1) (type solid)) (fill no) (layer "F.Fab"))' % (-h, -hy, h, hy),
                '(fp_rect (start %.2f %.2f) (end %.2f %.2f) (stroke (width 0.05) (type solid)) (fill no) (layer "F.CrtYd"))' % (-c, -cy, c, cy),
                '(fp_circle (center %.2f %.2f) (end %.2f %.2f) (stroke (width 0.15) (type solid)) (fill yes) (layer "F.SilkS"))'
                % (-c - 0.15, -hy + 0.2, -c - 0.05, -hy + 0.2)]
        text += ['(pad "%s" smd roundrect (at %.3f %.3f) (size %.3f %.3f) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.15)'
                 ' (solder_mask_margin 0.05))' % pad for pad in pads]
        if name in TIES:                                                        # taps: copper under the solder mask, joined to the big pads on purpose
            taps = TIES[name].values()
            text = [q.replace('"F.Cu" "F.Paste" "F.Mask"', '"F.Cu"') if q.startswith('(pad "') and q.split('"')[1] in taps else q for q in text]
            text.insert(1, "(net_tie_pad_groups %s)" % " ".join('"%s,%s"' % q for q in TIES[name].items()))
        if size is None:
            text += ['(pad "" np_thru_hole circle (at %.2f %.2f) (size 2.7 2.7) (drill 2.7) (layers "*.Cu" "*.Mask"))' % (x, y) for x in (-24, 24) for y in (-16.5, 16.5)]
        (folder / (name + ".kicad_mod")).write_text("\n".join(text) + ")\n")
    (HERE / "sym-lib-table").write_text('(sym_lib_table (version 7)\n  (lib (name "own") (type "KiCad") (uri "${KIPRJMOD}/own.kicad_sym") (options "") (descr "")))\n')
    (HERE / "fp-lib-table").write_text('(fp_lib_table (version 7)\n  (lib (name "own") (type "KiCad") (uri "${KIPRJMOD}/own.pretty") (options "") (descr "")))\n')


if __name__ == "__main__":
    main()
