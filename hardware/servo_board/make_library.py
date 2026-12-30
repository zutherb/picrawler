"""servo.kicad_sym and servo.pretty: the parts KiCad's libraries do not have. Called by the other two scripts."""
import pathlib
import uuid

from design import SYMBOLS

HERE = pathlib.Path(__file__).parent
# land patterns from TI's drawings 4224047 (RPA0010A) and 4225183 (RPW0010A): pad, x, y, width, height (mm, y down)
FOOTPRINTS = {
    "TI_RPA0010A": (3.0, [("1", -1.4, -0.75, 0.6, 0.25), ("2", -1.4, -0.25, 0.6, 0.25), ("3", -1.4, 0.25, 0.6, 0.25), ("4", -1.4, 0.75, 0.6, 0.25),
                          ("5", -0.93, 1.4, 0.25, 0.6), ("6", 0.37, 0.85, 0.25, 1.7), ("7", 0.87, 1.4, 0.25, 0.6),
                          ("8", 0.95, -0.65, 0.4, 2.1), ("8", 1.355, -0.75, 0.71, 0.25), ("8", 1.355, -0.25, 0.71, 0.25), ("8", 1.355, 0.25, 0.71, 0.25),
                          ("9", -0.21, -0.65, 0.4, 2.1), ("10", -0.93, -1.4, 0.25, 0.6)]),
    "TI_RPW0010A": (2.0, [("1", -0.9, -0.7, 0.6, 0.3), ("1", -0.725, -0.875, 0.25, 0.65), ("2", -0.9, -0.225, 0.6, 0.25), ("3", -0.9, 0.225, 0.6, 0.25),
                          ("4", -0.9, 0.7, 0.6, 0.3), ("4", -0.725, 0.875, 0.25, 0.65), ("5", -0.25, 0, 0.3, 2.4), ("6", 0.25, 0, 0.3, 2.4),
                          ("7", 0.9, 0.7, 0.6, 0.3), ("7", 0.725, 0.875, 0.25, 0.65), ("8", 0.9, 0.225, 0.6, 0.25), ("9", 0.9, -0.225, 0.6, 0.25),
                          ("10", 0.9, -0.7, 0.6, 0.3), ("10", 0.725, -0.875, 0.25, 0.65)]),
}


def uid(*key):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "picrawler/servo_board/" + "/".join(map(str, key))))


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
    ref = "Q" if name.startswith("AO") else "U"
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
    (HERE / "servo.kicad_sym").write_text('(kicad_symbol_lib (version 20241209) (generator "picrawler")\n%s)\n' % body)
    folder = HERE / "servo.pretty"
    folder.mkdir(exist_ok=True)
    for name, (size, pads) in FOOTPRINTS.items():
        h, c = size / 2, size / 2 + 0.55
        text = ['(footprint "%s" (version 20241229) (generator "picrawler") (layer "F.Cu") (attr smd)' % name,
                '(property "Reference" "REF**" (at 0 %.2f 0) (layer "F.SilkS") (effects (font (size 0.8 0.8) (thickness 0.12))))' % (-c - 0.6),
                '(property "Value" "%s" (at 0 %.2f 0) (layer "F.Fab") (effects (font (size 0.5 0.5) (thickness 0.08))))' % (name, c + 0.6),
                '(fp_rect (start %.2f %.2f) (end %.2f %.2f) (stroke (width 0.1) (type solid)) (fill no) (layer "F.Fab"))' % (-h, -h, h, h),
                '(fp_rect (start %.2f %.2f) (end %.2f %.2f) (stroke (width 0.05) (type solid)) (fill no) (layer "F.CrtYd"))' % (-c, -c, c, c),
                '(fp_circle (center %.2f %.2f) (end %.2f %.2f) (stroke (width 0.15) (type solid)) (fill yes) (layer "F.SilkS"))'
                % (-c - 0.15, -h + 0.2, -c - 0.05, -h + 0.2)]
        text += ['(pad "%s" smd roundrect (at %.3f %.3f) (size %.3f %.3f) (layers "F.Cu" "F.Paste" "F.Mask") (roundrect_rratio 0.15)'
                 ' (solder_mask_margin 0.05))' % pad for pad in pads]
        (folder / (name + ".kicad_mod")).write_text("\n".join(text) + ")\n")
    (HERE / "sym-lib-table").write_text('(sym_lib_table (version 7)\n  (lib (name "servo") (type "KiCad") (uri "${KIPRJMOD}/servo.kicad_sym") (options "") (descr "")))\n')
    (HERE / "fp-lib-table").write_text('(fp_lib_table (version 7)\n  (lib (name "servo") (type "KiCad") (uri "${KIPRJMOD}/servo.pretty") (options "") (descr "")))\n')


if __name__ == "__main__":
    main()
