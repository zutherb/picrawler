"""own.3dshapes/: plain 3D bodies for the parts KiCad brings no model for, so that the previews show every part.

    python3 make_models.py

Length and width are the footprints' drawings, heights are from data sheets or estimated: for looking at, not for measuring.
The module is shown as its two plugs only.
"""
import pathlib

HERE = pathlib.Path(__file__).parent
BLACK, GREY, METAL, YELLOW, WHITE, GREEN = (0.09, 0.09, 0.1), (0.24, 0.24, 0.26), (0.75, 0.75, 0.77), (0.95, 0.72, 0.05), (0.9, 0.88, 0.8), (0.05, 0.4, 0.2)


def chip(half, height):
    """Black body with a dot at pin 1."""
    dot = half - 0.12 * half
    return [(-half, -half, half, half, 0.02, height, BLACK), (-dot, -dot, -dot + 0.14 * half, -dot + 0.14 * half, height, height + 0.01, METAL)]


# footprint -> boxes (x1, y1, x2, y2, bottom, top, colour), mm, y down as in the footprint
BODIES = {
    "Fuse_Littelfuse-NANO2-451_453": [(-1.8, -1.35, 1.8, 1.35, 0.02, 2.7, WHITE), (-3.05, -1.35, -1.8, 1.35, 0, 2.7, METAL), (1.8, -1.35, 3.05, 1.35, 0, 2.7, METAL)],
    "AMASS_XT30PW-M_1x02_P2.50mm_Horizontal": [(-7.6, -13.15, 2.6, -4.05, 0, 5.2, YELLOW), (-0.8, -4.05, 0.8, 0.8, 1.6, 3.2, METAL), (-5.8, -4.05, -4.2, 0.8, 1.6, 3.2, METAL)],
    "JST_ZH_B3B-ZR_1x03_P1.50mm_Vertical": [(-1.5, -1.3, 4.5, 2.2, 0, 1.2, WHITE), (-1.5, -1.3, -1.0, 2.2, 1.2, 6, WHITE), (4.0, -1.3, 4.5, 2.2, 1.2, 6, WHITE), (-1.5, 1.7, 4.5, 2.2, 1.2, 6, WHITE),
                                            *((x - 0.25, -0.25, x + 0.25, 0.25, 1.2, 5, METAL) for x in (0, 1.5, 3))],
    "USB3_A_Molex_48406-0001_Horizontal_Stacked": [(-4.1, -5.9, 11.1, 11.8, 0.1, 15.6, METAL)],      # height (e)
    "TE_M.2_M_2x38-1MP_P0.5mm": [(-10.95, -3.8, 10.95, 1.5, 0.1, 4.2, BLACK), (-10.95, 1.5, 10.95, 3.6, 0.1, 1.4, BLACK)],
    # J56 with Pololu's 3419 in it: angled pins at its lower edge, upright, the sensor looks over the board's front edge
    "PinSocket_1x09_P2.54mm_Vertical": [(-1.27, -1.27, 1.27, 21.59, 0, 8.5, BLACK), (-0.5, -1.29, 0.5, 21.61, 9.6, 22.3, GREEN), (-2.3, 6.96, -0.5, 13.36, 14.5, 17.5, BLACK),
                                        *((0.5, 2.54 * n - 0.3, 2.0, 2.54 * n + 0.3, 8.5, 11.1, METAL) for n in range(9))],
    "TDK_SPM7054VT": [(-3.75, -3.5, 3.75, 3.5, 0.1, 5.4, GREY)],
    "L_Taiyo-Yuden_NR-30xx": [(-1.5, -1.5, 1.5, 1.5, 0.05, 1.5, GREY)],
    "TQFN-16-1EP_3x3mm_P0.5mm_EP1.23x1.23mm_ThermalVias": chip(1.5, 0.8),
    "QFN-80-1EP_10x10mm_P0.4mm_EP3.4x3.4mm_ThermalVias": chip(5.0, 0.9),
    "Diodes_aQFN136": chip(5.0, 0.85),
    "Texas_RGV0016A_VQFN-16-1EP_4x4mm_P0.65mm_EP2.1x2.1mm": chip(2.0, 0.9),
    "TI_RPW0010A": chip(1.0, 1.0),
    "TI_RPA0010A": chip(1.5, 1.0),
    "SHUNT_0805_KELVIN": [(-1.0, -0.625, 1.0, 0.625, 0.02, 0.6, BLACK), (-1.0, -0.625, -0.6, 0.625, 0.02, 0.62, METAL), (0.6, -0.625, 1.0, 0.625, 0.02, 0.62, METAL)],
    "CM5_landscape": [b for y in (-17.0, 17.0) for b in ((-8.6, y - 1.35, 13.6, y + 1.35, 0.05, 0.9, BLACK), (-8.1, y - 0.85, 13.1, y + 0.85, 0.9, 3.4, BLACK))],
}


def wrl(boxes):
    out = ["#VRML V2.0 utf8"]
    for x1, y1, x2, y2, z1, z2, colour in boxes:
        centre, size = ((x1 + x2) / 2, -(y1 + y2) / 2, (z1 + z2) / 2), (x2 - x1, y2 - y1, z2 - z1)
        out.append("Transform { translation %.4f %.4f %.4f children Shape { appearance Appearance { material Material { diffuseColor %g %g %g specularColor 0.2 0.2 0.2 shininess 0.3 } } geometry Box { size %.4f %.4f %.4f } } }"
                   % (*(v / 2.54 for v in centre), *colour, *(v / 2.54 for v in size)))      # KiCad counts VRML in 0.1 inch
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    folder = HERE / "own.3dshapes"
    folder.mkdir(exist_ok=True)
    for name, boxes in BODIES.items():
        (folder / (name + ".wrl")).write_text(wrl(boxes))
    print(len(BODIES), "bodies")
