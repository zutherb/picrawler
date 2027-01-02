"""Does everything fit? Packs the real courtyards of all parts on both sides and draws floorplan.svg.

    KICAD_PYTHON make_floorplan.py sizes KICAD_SHARE      reads the footprints, writes sizes.json
    python3 make_floorplan.py [WIDTH HEIGHT [ROOM]]       packs them; ROOM = extra mm around every part for traces

Not a layout: it knows sizes, heights, board edges and holes, not which part belongs to which. If this does not
fit, no layout will; if it fits, a layout is only possible, not certain.
"""
import json
import math
import pathlib
import re
import sys

import design

HERE = pathlib.Path(__file__).parent
STEP = 0.5
HEIGHT_OK = ("R_", "C_0", "C_1", "SOT", "QFN", "VQFN", "TQFN", "TI_R", "Diodes", "LGA", "USON", "L_Abracon", "L_Changjiang", "Crystal", "Texas", "D_SOD", "Fuse")      # low enough to go under a card or the module
EDGE = ("J1", "J2", "J51", "J55", "J43")                                       # a cable goes in from the side
TOP_ONLY = ("SW2", "SW3", "J56", "J44", "MK1", "J46", "J49", "J50", "J45")
# printed above the plug, which gets that much more room; the servo plugs and GROUPS have their own
LABEL = {"J4": "CELL TAP", "J3": "NTC", "J31": "SWD", "J41": "UART", "J42": "I2C", "J44": "OLED", "J45": "WS2812", "J46": "SPEAKER", "J47": "RTC", "J49": "FAN", "J50": "CAMERA",
         "SW2": "POWER", "SW3": "USR"}
# one name at every pin, and on which side of the plug; pin 1 first (Raspberry Pi's view: TX is what it sends)
PIN_NAMES = {"J40": ("below", ("IO6", "CE0", "SCK", "MISO", "MOSI", "3V3", "GND")), "J41": ("right", ("TX", "RX", "3V3", "GND")),
             "J42": ("left", ("SCL", "SDA", "3V3", "GND")), "J44": ("left", ("GND", "3V3", "SCL", "SDA")), "J47": ("left", ("+", "-"))}
# plugs lying below each other: title, columns, names of the rows
GROUPS = {"DIGITAL": {"J35": "D17", "J34": "D4", "J33": "D27", "J32": "D22"}}
ANALOG = {"J36": "A0", "J37": "A1", "J38": "A2", "J39": "A3"}                             # side by side in front of the module
COLUMNS = ("S", "3V3", "GND")
# coils and what carries the battery's current disturb the IMU's compass: at least this far from it (mm), on both sides
NOISY = [p["ref"] for p in design.PARTS if p["ref"][0] == "L" or p["ref"] in ("Q1", "F1", "J1", "U1", "U3", "U4", "U5", "U6")]
QUIET = 38.0
# lights: a list beside the charging plug, and one at the name of each leg (its 5 V is on)
LIGHTS = {"CHARGE orange": "CHG", "BAT1 green": "BAT1", "BAT2 green": "BAT2", "PWR red": "PWR", "USR blue": "USR", "CM5 PWR green": "CM5", "CM5 ACT green": "ACT"}
LIGHT_REF = {p["value"]: p["ref"] for p in design.PARTS if p["symbol"] == "Device:LED"}
LABEL_ROOM = 1.5
# PICRAWLER on the lower side, every stroke a resistor that is needed anyway. Only those that may lie anywhere: pull-ups, straps,
# lights, servo signals. Never feedback, current limits, clocks, crystal: they stay at their chips.
WORD = "PICRAWLER"
WORD_AT, WORD_GAP = (81.3, 56.6), 1.25                                             # its upper right corner seen from above = upper left seen from below
FREE_NETS = re.compile(r"Q_GATE|CC[12]|CHG_(PG|STAT|INT|SDA|SCL|OFF)|PI_EN|EN_\w+|PG_\w+|FLT|V33_EN|LEGLED_\w+|SERVO\d+|MCU_RUN|PI_KILL|PI_ON|PI_HOLD|BTN_\w+|LED_\w+_A|WS2812|AMP_SD|AMP_ON|GPIO\d+"
                       r"|CM5LED_\w+|FAN_PWM|SWDIO|SWCLK|MCU_RUN_PI|VBUS_EN|SW_(SLOTCLK|SMBCLK|SMBDATA|PWRSAV|TMS|TRST|TEST\d)")
TURN = {}                                                                         # resistor -> degrees, for the slanted strokes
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


def strokes(a, b):
    """The word as (x, y of the middle, degrees), seen from below; a resistor is A long and B wide, letters are four of them high."""
    column = lambda x, rows: [(x + b / 2, (n + 0.5) * a, 90) for n in rows]      # noqa: E731
    bar = lambda y: [(b + a / 2, y, 0)]                                          # noqa: E731
    left, right, top, foot, middle = column(0, range(4)), b + a, b / 2, 4 * a - b / 2, 2 * a - b / 2
    bowl = [*left, *bar(top), *bar(middle), *column(right, (0, 1))]
    s, c = math.sin(math.radians(30)), math.cos(math.radians(30))
    x, y = b + 1.0, 2 * a + 0.05 + (a * c + b * s) / 2                          # the R's leg
    v = b + 1.69                                                                 # the W's middle
    letters = {"P": (bowl, right + b), "I": (left, b), "C": ([*left, *bar(top), *bar(foot)], b + a), "L": ([*left, *bar(foot)], b + a), "E": ([*left, *bar(top), *bar(middle + b / 2), *bar(foot)], b + a),
               "R": ([*bowl, (x, y, -60), (x + a * s, y + a * c, -60)], right + b), "A": ([*left, *bar(top), *bar(middle + b / 2), *column(right, range(4))], right + b),
               "W": ([*left, *column(2 * v - b, range(4)), (v, 2.35 * a, 90), (v - 0.845, 3.42 * a, 68), (v + 0.845, 3.42 * a, -68)], 2 * v)}
    out, at = [], 0.0
    for letter in WORD:
        marks, width = letters[letter]
        out += [(at + x, y, turn) for x, y, turn in marks]
        at += width + WORD_GAP
    return out


def corners(x, y, turn, a, b):
    s, c = math.sin(math.radians(turn)), math.cos(math.radians(turn))
    return [(x + u * a / 2 * c - v * b / 2 * s, y + u * a / 2 * s + v * b / 2 * c) for u, v in ((1, 1), (-1, 1), (-1, -1), (1, -1))]


def overlap(p, q):
    """Two turned rectangles: no line separates them. 0.02 mm of touching is allowed."""
    for shape in (p, q):
        for (x1, y1), (x2, y2) in (shape[:2], shape[1:3]):
            n = math.hypot(x2 - x1, y2 - y1)
            u, v = [[(x * (x2 - x1) + y * (y2 - y1)) / n for x, y in s] for s in (p, q)]
            if min(max(u), max(v)) - max(min(u), min(v)) < 0.02:
                return False
    return True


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
    mx, my = 33.0, 19.5 + d                                                        # beside the NVMe, between the front and the rear holes
    top.fill(mx, my, 55, 40, 1)
    drawn.append(("CM5", "top", mx, my, 55, 40, "none"))
    for y in (my + 0.75, my + 34.75):                                              # its two connectors
        put("", "top", mx + 19.5, y, 21, 4.5)
    for hx, hy in ((3.5, 3.5), (51.5, 3.5), (3.5, 36.5), (51.5, 36.5)):
        for s in (top, bottom):
            s.fill(mx + hx - 3, my + hy - 3, 6, 6, 2)
    put("J54 NVMe socket", "top", 8.0, 10.0 + d, 23.5, 10.5)
    top.fill(8.5, 20 + d, 23, 41, 1)
    drawn.append(("NVMe 2242", "top", 9.0, 18.0 + d, 22, 42, "none"))
    screw("H%d" % (len(design.HOLES) + 1), "top", 19.75, 16.75 + d + design.CARD_SCREW["J54"])       # socket's pegs: 1.5 mm from its middle
    put("J53 Hailo socket", "bottom", 0.5, 28.0 + d, 10.5, 23.5)                      # runs across below NVMe and module, clear of the holes
    bottom.fill(9, 28.5 + d, 80, 23, 1)
    drawn.append(("Hailo-10H 2280", "bottom", 8.5, 28.75 + d, 80, 22, "none"))
    screw("H%d" % (len(design.HOLES) + 2), "bottom", 7.25 + design.CARD_SCREW["J53"], 39.75 + d)
    for s, x, y in ((bottom, 9.75, 16.75 + d), (bottom, 29.75, 16.75 + d), (top, 7.25, 29.75 + d), (top, 7.25, 49.75 + d)):      # the sockets' pegs go through
        s.fill(x - 1, y - 1, 2, 2, 2)
    for leg, x, y in (("RR", 21.5, 0.5), ("LR", 80.2, 0.5), ("RF", 10.0, h - 9.2), ("LF", 79.0, h - 9.2)):      # each leg's plugs at its own corner
        for i, channel in enumerate(design.CHANNELS[leg]):
            put("%s P%d" % (leg, channel), "top", x + 2.54 * i, y, 2.54, 8.7, True, "#ffb020")
        lx, ly = {"RF": (x + 9.1, y + 4.7), "LF": (x - 6.1, y + 4.7)}.get(leg, (x + 5.3, y + 10.8))      # in front: name and light beside the plug, behind it lie card and module
        put(LIGHT_REF[leg + " green"], "top", lx, ly, 3.2, 1.8)
        if y > h / 2:
            top.fill(lx, y, 3.6, 5, 2)
        top.fill(x - 2.5, y - 4.3 if y > h / 2 else y, 10.5, 13.0, 2)            # room for leg, channel numbers and S + -
    put("J50", "top", 0.0, 30.0 + d, 8.0, 17.2 + LABEL_ROOM)                      # the camera's flat cable leaves to the left and goes down there
    a, b = table["J56"][:2]                                                      # the distance sensor stands upright above the camera, in the middle of the robot
    put("J56", "top", 63.0 - b / 2, h - a, b, a, True)
    a, b = table["U13"][:2]                                                      # the IMU: on the centre line in front of the module, 4 cm from every coil
    top.fill(62.0 - a / 2, 67.8 - b / 2 + d - 5, a + 8, b + 2, 2)
    put("U13", "top", 63.0 - a / 2 - room, 68.8 - b / 2 + d - 5 - room, a + 2 * room, b + 2 * room)
    a, b = table["SW3"][:2]
    put("SW3", "top", 23.9, 66.5 - 5 + d, a + 2 * room, b + LABEL_ROOM + 2 * room)
    a, b = table["SW2"][:2]
    put("SW2", "top", 0.0, h - a - LABEL_ROOM - 2 * room - 3.0, b + 2 * room, a + LABEL_ROOM + 2 * room)      # at the edge, a finger gets there past the servo cables
    def plug(ref, x, y, turned=False, side="top"):
        a, b, through, _ = table[ref]
        a, b = (b, a) if turned else (a, b)
        put(ref, side, x, y, a + 2 * room, b + 2 * room + (LABEL_ROOM if ref in LABEL else 0), through)

    # the rear edge from the robot's right to its left, each with room for its name in front of it
    for ref, x in (("J2", 0.0), ("J51", 37.5), ("J1", 55.0), ("J55", 88.2)):
        plug(ref, x, 0.0)
        top.fill(x, table[ref][1] + 2 * room, table[ref][0], LABEL_ROOM, 2)
    plug("J41", 29.5, 0.0)
    top.fill(33.7, 0, 3.6, 13.5, 2)
    plug("J4", 70.3, 0.0, turned=True)
    plug("J49", 55.5, 12.0 + d)                                                  # behind the module: its cooler carries the fan
    top.fill(64, 12 + d, 3.4, 7.5, 2)
    top.fill(67.5, 10.3 + d, 19.5, 9.2, 2)                                       # title above, names below
    plug("J40", 67.5, 12.0 + d, turned=True)
    # left of the module: the two I2C plugs, then the digital pins
    for ref, y in (("J44", 19.2 + d), ("J42", 32.2 + d)):
        plug(ref, w - table[ref][0] - 2 * room, y)
        top.fill(92.6, y, 3.4, 13.0, 2)
    for title, x, y in (("DIGITAL", 88.4, 45.4 + d),):
        top.fill(x, y, 11.3, 13.0, 2)
        for i, ref in enumerate(GROUPS[title]):
            put(ref, "top", x + 2.6, y + 2.7 + 2.54 * i, 8.7, 2.54, True)
    top.fill(38.0, h - 11, 14.2, 11, 2)
    for i, ref in enumerate(ANALOG):
        put(ref, "top", 40.2 + 2.54 * i, h - 9.2, 2.54, 8.7, True)
    plug("J45", 51.95, 59.9 + d)
    plug("J31", w - table["J31"][0] - 2 * room, 11.3)
    plug("J47", w - table["J47"][0] - 2 * room, 61.5 + d)
    for i, value in enumerate(LIGHTS):
        put(LIGHT_REF[value], "top", 11.7, 0.3 + 2.05 * i, 3.2, 1.8)
    top.fill(11.7, 0, 7.3, 14.6, 2)
    done = {*LIGHT_REF.values(), "M1", "U13", "J56", "SW2", "SW3", "J50", "J53", "J54", "J1", "J2", "J4", "J31", "J40", "J41", "J42", "J44", "J45", "J47", "J49", "J51", "J55", *SERVO, *GROUPS["DIGITAL"], *ANALOG}

    free = [p["ref"] for p in design.PARTS if p["ref"][0] == "R" and p["fit"] and table[p["ref"]][3].startswith("R_0402") and any(FREE_NETS.fullmatch(n) for n in p["nets"].values())]
    a, b = table["R1"][:2]
    marks = [(WORD_AT[0] - x, WORD_AT[1] + y, 180 - turn) for x, y, turn in strokes(a, b)]
    shapes = [corners(*m, a, b) for m in marks]
    assert len(marks) <= len(free), "not enough resistors for the word"
    assert not [1 for i, s in enumerate(shapes) for t in shapes[:i] if overlap(s, t)], "strokes overlap"
    boxes = [(min(x for x, _ in s), min(y for _, y in s), max(x for x, _ in s), max(y for _, y in s)) for s in shapes]
    for x1, y1, x2, y2 in boxes:
        i1, j1, i2, j2 = bottom.cells(x1 + 0.02, y1 + 0.02, x2 - x1 - 0.04, y2 - y1 - 0.04)
        assert bottom.free(i1, j1, i2 - i1, j2 - j1, 1), "something lies where the word goes: %.1f %.1f" % (x1, y1)
    for k, ((x, y, turn), (x1, y1, x2, y2)) in enumerate(zip(marks, boxes)):      # noqa: B905  (KiCad's Python 3.9 knows no strict)
        ref = free[k]
        put(ref, "bottom", x1, y1, x2 - x1, y2 - y1, False, "#ffb020")
        TURN[ref] = (x, y, turn)
        done.add(ref)
    x1, x2 = min(q[0] for q in boxes), max(q[2] for q in boxes)
    bottom.fill(x1 - 0.6, WORD_AT[1] - 0.6, x2 - x1 + 1.2, 4 * a + 1.2, 2)                      # nothing else between the letters

    def to_imu(x, y):
        return math.hypot(x - 63.0, y - (63.8 + d))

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
                    if ref in NOISY and to_imu(i * STEP + i2 * STEP / 2, j * STEP + j2 * STEP / 2) < QUIET:
                        continue
                    if s.free(i, j, i2, j2, 1 if low else 0) and (not through or other.free(i, j, i2, j2, 0)):
                        put(ref, side, i * STEP, j * STEP, p + 2 * room, q + 2 * room, through, "#7fb685" if low else "#e58f8f")
                        return True
        return False

    order = sorted((r for r in table if r not in done), key=lambda r: (r not in EDGE, r not in NOISY, not table[r][2], -table[r][0] * table[r][1]))
    for ref in order:
        a, b, through, name = table[ref]
        b += LABEL_ROOM if ref in LABEL else 0
        low = name.startswith(HEIGHT_OK) and not through
        light = name.startswith("LED")
        sides = ("top",) if ref in TOP_ONLY or light or through else ("bottom", "top")
        if not search(ref, a, b, through, low, sides, ref in EDGE):
            left.append(ref)
    for ref, _, x, y, a, b, _ in drawn:
        assert ref not in NOISY or to_imu(x + a / 2, y + b / 2) >= QUIET, ref + " is too close to the IMU"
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
