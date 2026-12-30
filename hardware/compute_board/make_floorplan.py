"""Does everything fit? Packs the real courtyards of all parts on both sides and draws floorplan.svg.

    KICAD_PYTHON make_floorplan.py sizes KICAD_SHARE      reads the footprints, writes sizes.json
    python3 make_floorplan.py [WIDTH HEIGHT [ROOM]]       packs them; ROOM = extra mm around every part for traces

Not a layout: it knows sizes, heights, board edges and holes, not which part belongs to which. If this does not
fit, no layout will; if it fits, a layout is only possible, not certain.
"""
import json
import pathlib
import sys

import design

HERE = pathlib.Path(__file__).parent
STEP = 0.5
HEIGHT_OK = ("R_", "C_0", "C_1", "SOT", "QFN", "VQFN", "TQFN", "TI_R", "Diodes", "LGA", "USON", "L_Abracon", "L_Changjiang", "Crystal", "Texas", "D_SOD", "Fuse")      # low enough to go under a card or the module
EDGE = ("J1", "J2", "J51", "J55", "J52", "J43")                                       # a cable goes in from the side
TOP_ONLY = ("SW2", "SW3", "J44", "MK1", "J46", "J49", "J50", "J45")
# printed above the plug, which gets that much more room; servo plugs have their own rule in pack()
LABEL = {"J4": "CELL TAP", "J3": "NTC", "J31": "SWD", "J32": "D22", "J33": "D27", "J34": "D4", "J35": "D17", "J36": "A0", "J37": "A1", "J38": "A2", "J39": "A3", "J40": "SPI",
         "J41": "UART", "J42": "I2C", "J44": "OLED", "J45": "WS2812", "J46": "SPEAKER", "J47": "RTC", "J49": "FAN", "J50": "CAMERA", "SW2": "POWER", "SW3": "USR"}
LABEL_ROOM = 1.5
SERVO = ["J%d" % (10 + n) for n in range(12)]


def sizes(share):
    import pcbnew
    out = {}
    for p in design.PARTS:
        lib, name = p["footprint"].split(":")
        f = pcbnew.FootprintLoad(str(HERE / "own.pretty") if lib == "own" else "%s/footprints/%s.pretty" % (share, lib), name)
        assert f, "no footprint " + p["footprint"]
        pads = {q.GetNumber() for q in f.Pads() if q.GetNumber()}
        assert pads == set(p["nets"]), "%s: pads and circuit differ: %s" % (p["ref"], sorted(pads ^ set(p["nets"])))
        f.BuildCourtyardCaches()
        yard = f.GetCourtyard(pcbnew.F_CrtYd)
        b = yard.BBox() if yard.OutlineCount() else f.GetBoundingBox(False)
        through = any(q.GetAttribute() == pcbnew.PAD_ATTRIB_PTH and q.GetDrillSize().x > pcbnew.FromMM(0.4) for q in f.Pads())
        out[p["ref"]] = [round(pcbnew.ToMM(b.GetWidth()), 2), round(pcbnew.ToMM(b.GetHeight()), 2), through, name]
    (HERE / "sizes.json").write_text(json.dumps(out, indent=0) + "\n")


class Side:
    def __init__(self, w, h):
        self.nx, self.ny = int(w / STEP), int(h / STEP)
        self.used = [bytearray(self.nx) for _ in range(self.ny)]                 # 0 free, 1 low parts only, 2 taken

    def cells(self, x, y, w, h):
        return max(0, int(x / STEP)), max(0, int(y / STEP)), min(self.nx, -int(-(x + w) / STEP // 1)), min(self.ny, -int(-(y + h) / STEP // 1))

    def fill(self, x, y, w, h, value):
        x1, y1, x2, y2 = self.cells(x, y, w, h)
        for j in range(y1, y2):
            for i in range(x1, x2):
                self.used[j][i] = max(self.used[j][i], value)

    def free(self, i, j, a, b, limit):
        if i + a > self.nx or j + b > self.ny:
            return False
        return all(max(self.used[k][i:i + a]) <= limit for k in range(j, j + b))


def cells(v):
    return max(1, int(v / STEP + 0.999))


def pack(w, h, room, table):
    top, bottom = Side(w, h), Side(w, h)
    drawn, left = [], []
    for hx, hy in design.HOLES:
        for s in (top, bottom):
            s.fill(hx - 3.1, hy - 3.1, 6.2, 6.2, 2)

    def put(ref, side, x, y, a, b, through=False, colour="#c9b6e4"):
        (top if side == "top" else bottom).fill(x, y, a, b, 2)
        if through:
            (bottom if side == "top" else top).fill(x, y, a, b, 2)
        drawn.append((ref, side, x, y, a, b, colour))

    def screw(ref, side, x, y):
        put(ref, side, x - 3, y - 3, 6, 6)
        (bottom if side == "top" else top).fill(x - 2, y - 2, 4, 4, 2)                # its hole goes through

    # the big ones by hand: module, cards, servo pins along the lower edge in channel order
    d = h - 70.0                                                                 # what the board is deeper at the rear
    mx, my = 36.0, 19.5 + d                                                        # the module fits between the four holes
    top.fill(mx, my, 55, 40, 1)
    drawn.append(("CM5", "top", mx, my, 55, 40, "none"))
    for y in (my + 0.75, my + 34.75):                                              # its two connectors
        put("", "top", mx + 19.5, y, 21, 4.5)
    for hx, hy in ((3.5, 3.5), (51.5, 3.5), (3.5, 36.5), (51.5, 36.5)):
        for s in (top, bottom):
            s.fill(mx + hx - 3, my + hy - 3, 6, 6, 2)
    put("J54 NVMe socket", "top", 8.0, 10.0 + d, 23.5, 10.5)
    top.fill(8.5, 20 + d, 23, 29, 1)
    drawn.append(("NVMe 2230", "top", 9.0, 18.0 + d, 22, 30, "none"))
    screw("H%d" % (len(design.HOLES) + 1), "top", 19.75, 16.75 + d + design.CARD_SCREW["J54"])       # socket's pegs: 1.5 mm from its middle
    put("J53 Hailo socket", "bottom", 0.5, 28.0 + d, 10.5, 23.5)                      # runs across below NVMe and module, clear of the holes
    bottom.fill(9, 28.5 + d, 80, 23, 1)
    drawn.append(("Hailo-10H 2280", "bottom", 8.5, 28.75 + d, 80, 22, "none"))
    screw("H%d" % (len(design.HOLES) + 2), "bottom", 7.25 + design.CARD_SCREW["J53"], 39.75 + d)
    for s, x, y in ((bottom, 9.75, 16.75 + d), (bottom, 29.75, 16.75 + d), (top, 7.25, 29.75 + d), (top, 7.25, 49.75 + d)):      # the sockets' pegs go through
        s.fill(x - 1, y - 1, 2, 2, 2)
    for leg, x, y in (("RR", 21.5, 0.5), ("LR", 78.0, 0.5), ("RF", 14.0, h - 9.2), ("LF", 78.0, h - 9.2)):      # each leg's plugs at its own corner
        for i, channel in enumerate(design.CHANNELS[leg]):
            put("%s P%d" % (leg, channel), "top", x + 2.54 * i, y, 2.54, 8.7, True, "#ffb020")
        top.fill(x - 2.5, y - 4.3 if y > h / 2 else y, 10.5, 13.0, 2)            # room for leg, channel numbers and S + -
    put("J50", "top", 0.0, 30.0 + d, 8.0, 17.2 + LABEL_ROOM)                      # the camera's flat cable leaves to the left and goes down there
    top.fill(50, h - 2.5, 12, 2.5, 2)                                            # the word FRONT
    a, b = table["U13"][:2]                                                      # the IMU: on the centre line in front of the module, 4 cm from every coil
    top.fill(62.0 - a / 2, 67.8 - b / 2 + d - 5, a + 8, b + 2, 2)
    put("U13", "top", 63.0 - a / 2 - room, 68.8 - b / 2 + d - 5 - room, a + 2 * room, b + 2 * room)
    a, b = table["SW3"][:2]
    for ref, x, y in (("SW2", 22.5, 49.3 + d), ("SW3", 38.0, h - b - LABEL_ROOM - 2 * room - 1.5)):
        put(ref, "top", x, y, a + 2 * room, b + LABEL_ROOM + 2 * room)
    done = {"M1", "U13", "SW2", "SW3", "J50", "J53", "J54", *SERVO}

    def search(ref, a, b, through, low, sides, edge):
        for side in sides:
            s, other = (top, bottom) if side == "top" else (bottom, top)
            for p, q in ((a, b), (b, a)) if not edge and ref not in LABEL else ((a, b),):
                i2, j2 = cells(p + 2 * room), cells(q + 2 * room)
                spots = ((i, j) for j in range(s.ny - j2 + 1) for i in range(s.nx - i2 + 1))
                if edge:                                                         # opening to the rear, left or right
                    spots = [(i, j, p, q) for i in range(s.nx - i2 + 1) for j in (0,)]                 # never at the front
                    i3, j3 = j2, i2
                    spots += [(i, j, q, p) for j in range(s.ny - j3 + 1) for i in (s.nx - i3, 0)]
                    for i, j, u, v in spots:
                        if s.free(i, j, cells(u + 2 * room), cells(v + 2 * room), 0) and (not through or other.free(i, j, cells(u), cells(v), 0)):
                            put(ref, side, i * STEP, j * STEP, u + 2 * room, v + 2 * room, through)
                            s.fill(i * STEP, j * STEP + v + 2 * room, u + 2 * room, LABEL_ROOM, 2)
                            return True
                    continue
                for i, j in spots:
                    if s.free(i, j, i2, j2, 1 if low else 0) and (not through or other.free(i, j, i2, j2, 0)):
                        put(ref, side, i * STEP, j * STEP, p + 2 * room, q + 2 * room, through, "#7fb685" if low else "#e58f8f")
                        return True
        return False

    order = sorted((r for r in table if r not in done), key=lambda r: (r not in EDGE, not table[r][2], -table[r][0] * table[r][1]))
    for ref in order:
        a, b, through, name = table[ref]
        b += LABEL_ROOM if ref in LABEL else 0
        low = name.startswith(HEIGHT_OK) and not through
        light = name.startswith("LED")
        sides = ("top",) if ref in TOP_ONLY or light or through else ("bottom", "top")
        if not search(ref, a, b, through, low, sides, ref in EDGE):
            left.append(ref)
    spare = sum(row.count(0) + row.count(1) for s in (top, bottom) for row in s.used) * STEP * STEP
    return drawn, left, spare / (2 * w * h)


def svg(w, h, drawn, path):
    out = []
    for k, side in enumerate(("top", "bottom")):
        dy = 6 + k * (h + 8)
        out.append('<text x="0" y="%.1f" font-size="3.5" font-weight="bold">%s</text>' % (dy - 1.5, "Upper side" if k == 0 else "Lower side, seen through the board"))
        out.append('<rect x="0" y="%.1f" width="%.1f" height="%.1f" rx="3" fill="#f4f1ea" stroke="#444" stroke-width=".3"/>' % (dy, w, h))
        out += ['<circle cx="%.1f" cy="%.1f" r="1.4" fill="#fff" stroke="#444" stroke-width=".3"/>' % (x, dy + y) for x, y in design.HOLES]
        for ref, s, x, y, a, b, colour in sorted((d for d in drawn if d[1] == side), key=lambda d: d[6] == "none"):
            style = 'stroke="#c00" stroke-width=".5" stroke-dasharray="2 1"' if colour == "none" else 'stroke="#444" stroke-width=".1"'
            out.append('<rect x="%.2f" y="%.2f" width="%.2f" height="%.2f" fill="%s" %s/>' % (x, dy + y, a, b, colour, style))
            value = next((p["value"] for p in design.PARTS if p["ref"] == ref), "")
            if a * b > 14:
                words = ref if not value or ref == value else "%s %s" % (ref, value)
                size = min(2.6, max(a, b) * 1.7 / max(len(words), 1))
                turn = ' transform="rotate(-90 %.2f %.2f)"' % (x + a / 2, dy + y + b / 2) if b > a * 1.3 else ""
                out.append('<text x="%.2f" y="%.2f" font-size="%.2f" text-anchor="middle"%s>%s</text>' % (x + a / 2, dy + y + b / 2 + size / 3, size, turn, words.replace("&", "+")))
    path.write_text('<svg xmlns="http://www.w3.org/2000/svg" viewBox="-2 0 %.0f %.0f" width="%.0fmm" height="%.0fmm" font-family="Helvetica, Arial"><rect x="-2" width="%.0f" height="%.0f" fill="#fff"/>%s</svg>\n'
                    % (w + 4, 2 * h + 18, w + 4, 2 * h + 18, w + 4, 2 * h + 18, "".join(out)), encoding="utf-8")


if __name__ == "__main__":
    if sys.argv[1:2] == ["sizes"]:
        sizes(sys.argv[2])
    else:
        numbers = [float(v) for v in sys.argv[1:]]
        w, h = numbers[:2] or design.BOARD
        room = numbers[2] if len(numbers) > 2 else 0.0
        drawn, left, spare = pack(w, h, room, json.loads((HERE / "sizes.json").read_text()))
        svg(w, h, drawn, HERE / "floorplan.svg" if w == design.BOARD[0] else pathlib.Path("floorplan-%.0fx%.0f.svg" % (w, h)))
        print("%.0f x %.0f mm, room %.2f: %s, free area %.0f %%" % (w, h, room, "everything fits" if not left else "%d parts left over: %s" % (len(left), " ".join(left[:25])), 100 * spare))
