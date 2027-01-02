"""design.py + placement.json -> main_board.kicad_pcb: parts, outline, labels.

    KICAD_PYTHON make_board.py place KICAD_SHARE      parts and fast pairs on six layers
    KICAD_PYTHON make_board.py power                  copper areas (planes.json), vias at the power and ground pads
    KICAD_PYTHON make_board.py route                  the traces of routes.json, fills the areas
    KICAD_PYTHON make_board.py copper OUT.json        the copper as polygons, for simulate_layout.py

placement.json holds side, x, y and turn of every part (mm, seen from above).
"""
import collections
import json
import math
import pathlib
import sys

import pcbnew

import design
import make_floorplan as plan
import make_library
import make_models

HERE = pathlib.Path(__file__).parent
FILE = str(HERE / "main_board.kicad_pcb")
F, B, IN1, IN2, IN3, IN4 = pcbnew.F_Cu, pcbnew.B_Cu, pcbnew.In1_Cu, pcbnew.In2_Cu, pcbnew.In3_Cu, pcbnew.In4_Cu
W, H = design.BOARD
F_FAB = pcbnew.F_Fab
SPACERS = (("J54", "top"), ("J53", "bottom"))


def mm(v):
    return pcbnew.FromMM(float(v))


def at(x, y):
    return pcbnew.VECTOR2I(mm(x), mm(y))


def outline(board, r=3.0):
    k = r * (1 - 0.70710678)
    for a, b in (((r, 0), (W - r, 0)), ((W, r), (W, H - r)), ((W - r, H), (r, H)), ((0, H - r), (0, r))):
        line = pcbnew.PCB_SHAPE(board, pcbnew.SHAPE_T_SEGMENT)
        line.SetStart(at(*a)), line.SetEnd(at(*b)), line.SetLayer(pcbnew.Edge_Cuts), line.SetWidth(mm(0.1))
        board.Add(line)
    for a, m, b in (((0, r), (k, k), (r, 0)), ((W - r, 0), (W - k, k), (W, r)), ((W, H - r), (W - k, H - k), (W - r, H)), ((r, H), (k, H - k), (0, H - r))):
        arc = pcbnew.PCB_SHAPE(board, pcbnew.SHAPE_T_ARC)
        arc.SetArcGeometry(at(*a), at(*m), at(*b)), arc.SetLayer(pcbnew.Edge_Cuts), arc.SetWidth(mm(0.1))
        board.Add(arc)


def load(share, name):
    lib, footprint = name.split(":")
    folder = HERE / "own.pretty" if lib == "own" else pathlib.Path(share) / "footprints" / (lib + ".pretty")
    f = pcbnew.FootprintLoad(str(folder), footprint)
    assert f, name
    f.SetFPID(pcbnew.LIB_ID(lib, footprint))
    if footprint in make_models.BODIES:
        body = pcbnew.FP_3DMODEL()
        body.m_Filename = "${KIPRJMOD}/own.3dshapes/%s.wrl" % footprint
        f.Models().clear(), f.Models().push_back(body)
    f.Reference().SetVisible(False), f.Value().SetVisible(False)
    return f


class Print:
    """White print: names of plugs, pins and lights."""

    def __init__(self, board):
        self.b = board

    def text(self, words, x, y, size=1.0, side="top", turn=0, align=None):
        t = pcbnew.PCB_TEXT(self.b)
        t.SetText(words), t.SetPosition(at(x, y)), t.SetTextSize(pcbnew.VECTOR2I(mm(size), mm(size))), t.SetTextThickness(mm(max(0.12, size * 0.16)))
        t.SetTextAngleDegrees(turn), t.SetLayer(pcbnew.F_SilkS if side == "top" else pcbnew.B_SilkS), t.SetMirrored(side != "top")
        if align:
            t.SetHorizJustify({"left": pcbnew.GR_TEXT_H_ALIGN_LEFT, "right": pcbnew.GR_TEXT_H_ALIGN_RIGHT}[align])
        self.b.Add(t)

    def pads(self, ref):
        return {q.GetNumber(): (pcbnew.ToMM(q.GetPosition().x), pcbnew.ToMM(q.GetPosition().y)) for q in self.b.FindFootprintByReference(ref).Pads()}

    def yard(self, ref):
        f = self.b.FindFootprintByReference(ref)
        f.BuildCourtyardCaches()
        c = f.GetCourtyard(pcbnew.B_CrtYd if f.IsFlipped() else pcbnew.F_CrtYd).BBox()
        return [pcbnew.ToMM(v) for v in (c.GetLeft(), c.GetTop(), c.GetRight(), c.GetBottom())]

    def everything(self):
        for leg, channels in design.CHANNELS.items():
            q = [self.pads("J%d" % (10 + c)) for c in channels]
            x, y = q[0]["1"]
            front = y > H / 2
            self.text(leg, *{"RF": (x + 9.4, y + 1.0), "LF": (x - 5.8, y + 1.0)}.get(leg, (x + 1.3, y + 10.1)), 1.5)
            for c, joint, p in zip(channels, "KTH", q):      # noqa: B905  (KiCad's Python 3.9 knows no strict)
                self.text("%d%s" % (c, joint), p["1"][0], y + 7.9 if not front else y - 3.98 if leg == "LF" else y - 3.0, 0.72 if leg == "RF" else 0.85)      # LF: above the capacitors of the module's 5 V
            for i, s in enumerate("S+-"):
                self.text(s, x - 2.55, y + 2.54 * i, 1.0)
        self.text("FRONT", 91.5, 73.6, 1.1), self.text("TOF", 76.15, 73.9, 0.7), self.text("KNEE THIGH HIP", 30.3, 73.4, 0.8)
        for words, x, y, size in (("PiCrawler main board  rev A", 63, 45, 1.2), ("CM5", 63, 41, 1.6), ("NVMe 2242", 20, 45, 1.6)):
            self.text(words, x, y, size)
        for ref, word in {**plan.LABEL, "J2": "CHARGE", "J1": "BATTERY", "J55": "HDMI", "J51": "USB", "J43": "I2C", "J30": "MCU USB", "J48": "CM5 BTN"}.items():
            x1, y1, x2, y2 = self.yard(ref)
            side = "bottom" if self.b.FindFootprintByReference(ref).IsFlipped() else "top"
            if ref == "J49":
                self.text(word, x2 + 1.6, (y1 + y2) / 2, 0.9)
            elif ref == "J51":                                                  # U15 is in the middle
                self.text(word, 43.2, y2 + 0.95, 0.9)
            elif ref in ("J2", "J1", "J55", "J43", "J30", "J48"):
                self.text(word, (x1 + x2) / 2, y2 + 0.75, 0.9 if side == "top" or ref == "J43" else 0.7, side)
            else:
                self.text(word, (x1 + x2) / 2, y1 - 0.65, min(1.0, max(0.65, (x2 - x1 + 1.0) / len(word) / 0.95)))
        x, y = self.pads("J1")["1"]
        self.text("+" if design.nets()["BAT"] and "J1.1" in design.nets()["BAT"] else "-", x - 2.8 if x < self.pads("J1")["2"][0] else x + 2.8, y, 1.4)
        x2, y = self.pads("J1")["2"]
        self.text("-" if "J1.1" in design.nets()["BAT"] else "+", x2 + 2.8 if x < x2 else x2 - 2.8, y, 1.4)
        x1, y1, x2, y2 = self.yard("U13")
        self.text("IMU", x2 + 2.2, (y1 + y2) / 2)
        for ref, (how, names) in plan.PIN_NAMES.items():
            q = self.pads(ref)
            for n, word in enumerate(names, 1):
                x, y = q[str(n)]
                if how == "below":
                    self.text(word, x, y + 1.75, 0.8, turn=90, align="right")
                else:
                    self.text(word, x + (1.75 if how == "right" else -1.75), y, 0.8, align="left" if how == "right" else "right")
        for value, word in plan.LIGHTS.items():
            x, y = self.pads(plan.LIGHT_REF[value])["2"]
            self.text(word, x + 1.0, y, 0.8, align="left")
        for ref, word in plan.ANALOG.items():
            x, y = self.pads(ref)["1"]
            self.text(word, x, y - 2.45, 0.85)
        x = self.pads("J36")["1"][0]
        for n, word in enumerate(plan.COLUMNS, 1):
            self.text(word, x - 1.6, self.pads("J36")[str(n)][1], 0.75, align="right")
        self.text("ANALOG", x + 9.92, self.pads("J36")["1"][1] + 0.7, 0.8, turn=90)
        x, y = self.pads("J40")["4"]
        self.text("SPI", x, y - 2.6, 1.1)
        for title, rows in plan.GROUPS.items():
            first = self.pads(next(iter(rows)))
            self.text(title, first["2"][0], first["2"][1] - 3.5, 1.1)
            for n, word in enumerate(plan.COLUMNS, 1):
                self.text(word, first[str(n)][0], first["1"][1] - 2.05, 0.7)
            for ref, word in rows.items():
                x, y = self.pads(ref)["1"]
                self.text(word, x - 1.6, y, 0.9, align="right")
        for x, y, turn in plan.TURN.values():                                    # rails beside every stroke of the word
            c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
            for v in (-0.52, 0.52):
                q = pcbnew.PCB_SHAPE(self.b, pcbnew.SHAPE_T_SEGMENT)
                q.SetStart(at(x - 0.975 * c - v * s, y - 0.975 * s + v * c)), q.SetEnd(at(x + 0.975 * c - v * s, y + 0.975 * s + v * c))
                q.SetWidth(mm(0.2)), q.SetLayer(pcbnew.B_SilkS)
                self.b.Add(q)


def fast_pairs(board):
    """Traces of the fast pairs from pairs.json (own router), locked for everything that follows."""
    pairs = json.loads((HERE / "pairs.json").read_text())
    for net, layer, width, x1, y1, x2, y2 in pairs["tracks"]:
        t = pcbnew.PCB_TRACK(board)
        t.SetStart(at(x1, y1)), t.SetEnd(at(x2, y2)), t.SetWidth(mm(width)), t.SetLayer(B if layer else F), t.SetNet(board.FindNet(net)), t.SetLocked(True)
        board.Add(t)
    for net, x, y, size in pairs["vias"]:
        v = pcbnew.PCB_VIA(board)
        v.SetPosition(at(x, y)), v.SetWidth(mm(size)), v.SetDrill(mm(0.2)), v.SetNet(board.FindNet(net)), v.SetLocked(True)
        board.Add(v)

    p = board.FindFootprintByReference("U15").FindPadByNumber("5")               # shut in by its pair: down through a via just above the pad
    v, t = pcbnew.PCB_VIA(board), pcbnew.PCB_TRACK(board)
    v.SetPosition(at(47.4, 20.35)), v.SetWidth(mm(0.4)), v.SetDrill(mm(0.2)), v.SetNet(p.GetNet()), v.SetLocked(True)
    t.SetStart(at(47.4, 20.35)), t.SetEnd(p.GetPosition()), t.SetWidth(mm(0.4)), t.SetLayer(F), t.SetNet(p.GetNet()), t.SetLocked(True)
    board.Add(v), board.Add(t)
    for number, dy in (("109", -0.21), ("111", 0.02)):                           # two pins of the module between the pairs: filled vias in the pads
        p = board.FindFootprintByReference("M1").FindPadByNumber(number)
        v = pcbnew.PCB_VIA(board)
        v.SetPosition(p.GetPosition() + pcbnew.VECTOR2I(0, mm(dy))), v.SetWidth(mm(0.35)), v.SetDrill(mm(0.2)), v.SetNet(p.GetNet()), v.SetLocked(True)
        board.Add(v)
    for ref, rows, width in (("U19", ((1, 10), (2, 9), (4, 7), (5, 6)), 0.11), ("U24", ((1, 10), (2, 9), (4, 7), (5, 6)), 0.11),
                             ("U2", ((1, 6), (3, 4)), 0.15), ("U15", ((1, 6), (3, 4)), 0.15)):      # straight through under the protection chips
        f = board.FindFootprintByReference(ref)
        for a, b in rows:
            p, q = f.FindPadByNumber(str(a)), f.FindPadByNumber(str(b))
            assert p.GetNetname() == q.GetNetname(), (ref, a, b)
            t = pcbnew.PCB_TRACK(board)
            t.SetStart(p.GetPosition()), t.SetEnd(q.GetPosition()), t.SetWidth(mm(width)), t.SetLayer(B if f.IsFlipped() else F), t.SetNet(p.GetNet()), t.SetLocked(True)
            board.Add(t)


def servo_ways(board):
    """From each plug's 5 V pin to its shunt, lower side: between the rows of pins, beside each other, never through the others' current."""
    def pin(ref, number):
        q = board.FindFootprintByReference(ref).FindPadByNumber(number).GetPosition()
        return pcbnew.ToMM(q.x), pcbnew.ToMM(q.y)

    for channels in design.CHANNELS.values():
        row = [pin("J%d" % (10 + ch), "2")[0] for ch in channels]
        for ch in channels:
            (x, y), (u, v) = pin("J%d" % (10 + ch), "2"), pin("RS%d" % ch, "2")
            if board.FindFootprintByReference("RS%d" % channels[0]).GetPosition().y > mm(y + 4):      # RR, the charging plug is beside it: past the ground pins, below them to the left
                lane = y + 3.95 + 0.72 * channels.index(ch)
                down = u + (0.0, 0.94, 1.69)[channels.index(ch)]
                way = [(x, y), (x - 1.27, y + 1.0), (x - 1.27, lane), (down, lane), (down, v), (u, v)]
            elif abs(v - y) < 0.1:
                way = [(x, y), (u, v)]
            else:
                side, last = (1, max(row)) if u > max(row) else (-1, min(row))
                lane = y + math.copysign(1.27, v - y)
                way = [(x, y), (x + side * 0.5, lane), (last + side * 1.0, lane), (u, v)]
            for a, b in zip(way, way[1:]):  # noqa: B905
                t = pcbnew.PCB_TRACK(board)
                t.SetStart(at(*a)), t.SetEnd(at(*b)), t.SetWidth(mm(0.55)), t.SetLayer(B), t.SetNet(board.FindNet("SV%d" % ch)), t.SetLocked(True)
                board.Add(t)


def clear_of_plugs(board):
    """Parts may lie under the module, but not in its two plugs: KiCad's check cannot tell, M1 covers both."""
    m1 = board.FindFootprintByReference("M1").GetPosition()
    w, h = design.MODULE_PLUG_SIZE
    for dx, dy in design.MODULE_PLUG[1]:
        plug = pcbnew.BOX2I(m1 + pcbnew.VECTOR2I(mm(dx - w / 2), mm(dy - h / 2)), pcbnew.VECTOR2I(mm(w), mm(h)))
        for f in board.GetFootprints():
            shapes = [*f.Pads(), *(g for g in f.GraphicalItems() if g.GetLayer() == F_FAB and g.GetClass() == "PCB_SHAPE")]
            if not f.IsFlipped() and f.GetReference() != "M1" and any(plug.Intersects(s.GetBoundingBox()) for s in shapes):
                sys.exit("%s is in a plug of the module" % f.GetReference())


def place(share):
    where = json.loads((HERE / "placement.json").read_text())
    plan.pack(W, H, 0.3, json.loads((HERE / "sizes.json").read_text()))          # for the strokes of the word
    board = pcbnew.CreateEmptyBoard()
    board.SetCopperLayerCount(6)
    s = board.GetDesignSettings()
    s.SetBoardThickness(mm(1.6))
    s.m_TrackMinWidth, s.m_MinClearance, s.m_ViasMinSize, s.m_ViasMinAnnularWidth = mm(0.1), mm(0.1), mm(0.35), mm(0.075)
    s.m_CopperEdgeClearance, s.m_HoleToHoleMin, s.m_MinThroughDrill, s.m_HoleClearance = mm(0.3), mm(0.25), mm(0.2), mm(0.18)
    normal = s.m_NetSettings.GetDefaultNetclass()
    normal.SetClearance(mm(0.1)), normal.SetTrackWidth(mm(0.13)), normal.SetViaDiameter(mm(0.45)), normal.SetViaDrill(mm(0.2))
    for name in sorted({n for p in design.PARTS for n in p["nets"].values() if n}):
        board.Add(pcbnew.NETINFO_ITEM(board, name))
    outline(board)
    for i, hole in enumerate(design.HOLES):
        f = load(share, "MountingHole:MountingHole_2.7mm_M2.5")
        f.SetReference("H%d" % (i + 1)), f.SetValue("M2.5"), f.SetPosition(at(*hole)), f.SetBoardOnly(True)
        board.Add(f)
    for p in design.PARTS:
        side, x, y, turn = where[p["ref"]]
        f = load(share, p["footprint"])
        f.SetReference(p["ref"]), f.SetValue(p["value"]), f.SetPosition(at(x, y))
        board.Add(f)
        if side == "bottom":
            f.Flip(f.GetPosition(), pcbnew.FLIP_DIRECTION_LEFT_RIGHT)
        f.SetOrientationDegrees(turn)
        f.SetPath(pcbnew.KIID_PATH("/" + make_library.uid(p["ref"])))
        f.SetDNP(not p["fit"])
        f.SetField("MPN", p["mpn"]), f.GetField("MPN").SetVisible(False)
        for pad in f.Pads():
            number = pad.GetNumber()
            net = p["nets"].get(number, "")
            if net is None:
                label = {no: n for no, n, _ in make_library.SYMBOLS.get(p["symbol"].split(":")[1], [])}.get(number, "Pin_%s" % number)
                net = "unconnected-(%s-%s-Pad%s)" % (p["ref"], label, number)
                board.Add(pcbnew.NETINFO_ITEM(board, net))
            if net:
                pad.SetNet(board.FindNet(net))
    for n, (ref, side) in enumerate(SPACERS):
        f = load(share, design.SPACER[0])
        f.SetReference("H%d" % (len(design.HOLES) + 1 + n)), f.SetValue("M2 spacer")
        pegs = [p.GetPosition() for p in board.FindFootprintByReference(ref).Pads() if p.GetAttribute() == pcbnew.PAD_ATTRIB_NPTH]
        x, y = (pcbnew.ToMM((pegs[0].x + pegs[1].x) // 2), pcbnew.ToMM((pegs[0].y + pegs[1].y) // 2))
        board.Add(f)
        if side == "bottom":
            f.Flip(f.GetPosition(), pcbnew.FLIP_DIRECTION_LEFT_RIGHT)
        f.SetPosition(at(x, y + design.CARD_SCREW[ref]) if ref == "J54" else at(x + design.CARD_SCREW[ref], y))
    clear_of_plugs(board)
    fast_pairs(board)
    servo_ways(board)
    Print(board).everything()
    pcbnew.SaveBoard(FILE, board)
    print("%d parts" % len(board.GetFootprints()))


LOCAL = ("PI_SW", "SRV_SW", "V33_SW", "V10_SW", "CHG_SW", "VREG_LX", "BAT", "BAT_F", "PMID", "+1V1", "+5V_LED")          # short nets with big currents
WIDE = ("VIN", "+5V_SERVO", "+5V_PI", "+3V3", "VBUS", "VBUS_OUT", "+5V_LF", "+5V_RF", "+5V_LR", "+5V_RR", "+1V0", "+3V3_MCU", "CM5_3V3", "+5V_CM5", "+5V_EXT")

# The ways between chip and coil, lower side: they carry the whole current of a converter. Nothing else may go through: no trace, no via.
SWITCH = {"PI_SW": [(44.4, 25.2), (47.85, 25.2), (48.0, 26.5), (49.9, 26.5), (50.1, 25.95), (52.3, 25.95), (52.85, 25.75), (52.85, 27.0), (52.2, 27.65), (52.2, 29.1), (44.4, 29.1)],
          "SRV_SW": [(65.35, 29.8), (65.35, 28.0), (66.0, 26.75), (71.45, 26.6), (71.45, 30.2), (68.4, 30.2), (68.0, 29.85)],
          "V33_SW": [(21.3, 22.0), (24.2, 22.0), (24.5, 20.6), (25.4, 20.6), (25.4, 22.6), (25.75, 23.3), (25.75, 23.85), (25.4, 24.6), (24.3, 24.6), (24.3, 25.5), (21.3, 25.5)],
          "PMID": [(5.6, 58.2), (8.6, 56.8), (15.75, 56.75), (15.75, 57.7), (14.7, 57.85), (11.3, 58.15), (8.45, 58.4), (8.45, 62.0), (5.6, 62.0)]}
# before and behind the two guards (U25 for the module, U26 for the 3.3 V): the same, on the side of the chip
SWITCH["+3V3_RAW"] = [(12.9, 16.1), (14.0, 16.1), (14.0, 19.2), (14.6, 19.9), (18.5, 19.9), (18.5, 26.9), (12.95, 26.9),
                      (12.95, 25.35), (13.3, 25.35), (13.3, 26.2), (15.2, 26.2), (15.2, 22.2), (13.3, 22.2), (13.3, 22.7), (12.95, 22.7)]
UPPER = {"+5V_CM5": [(68.2, 61.5), (70.4, 61.5), (70.8, 60.9), (74.65, 60.9), (74.65, 61.95), (74.9, 61.95), (74.9, 62.35), (73.9, 62.35), (73.9, 62.15), (70.6, 62.15), (70.6, 63.9), (68.2, 63.9)]}
FANOUT = [[(8.9, 22.5), (11.6, 22.5), (11.6, 25.05), (8.9, 25.05)]]                       # between U26 and its three small parts: no supply vias, its pins need the room
# no signal may cut a supply here: layer (0 = third, 1 = fourth), corners. All of leg RF's current leaves the vias beside U23 this way
UNCUT = [("+5V_RF", 0, [(24.5, 57.0), (29.7, 57.0), (29.7, 61.5), (24.5, 61.5)]),
         ("+3V3", 1, [(36.5, 63.2), (40.5, 63.2), (40.5, 68.8), (36.5, 68.8)]),               # R119
         ("+5V_EXT", 1, [(45.6, 27.6), (49.4, 27.6), (49.4, 31.0), (61.2, 31.0), (61.2, 33.6), (54.0, 33.6), (50.2, 31.9), (45.6, 31.9)]),      # USB, fan and sound: from U27
         ("VBUS_OUT", 1, [(49.8, 29.3), (60.8, 29.3), (60.8, 21.0), (62.2, 21.0), (62.2, 30.5), (49.8, 30.5)])]      # from U14 around the camera's pairs to the socket
# room for a supply on an inner layer, taken from its neighbour: net, layer (0 = third, 1 = fourth), corners
WIDER = [("+5V_RR", 0, [(14.9, 7.8), (23.5, 7.8), (23.5, 16.0), (14.9, 16.0)]),                     # to the shunts beside its plugs
         ("+5V_RR", 0, [(19.6, 20.0), (19.6, 26.3), (23.5, 27.4), (27.5, 29.8), (31.3, 30.6), (32.6, 33.5), (36.0, 36.0), (41.4, 36.0), (41.4, 31.2), (35.5, 25.3), (31.8, 25.0), (25.4, 25.0), (25.0, 20.0)]),
         ("+5V_PI", 1, [(71.0, 60.5), (79.2, 60.5), (79.2, 65.6), (71.0, 65.6)]),
         ("+5V_CM5", 0, [(73.7, 61.35), (74.8, 61.35), (74.8, 61.5), (77.5, 61.5), (77.5, 61.35), (78.6, 61.35), (78.6, 62.4), (73.7, 62.4)])]
# U25's output is 0.3 mm high at its end: the right end takes half of the current, through these vias and the strip above
BOTH_ENDS = [("+5V_CM5", x, y) for x, y in ((74.0, 61.7), (74.5, 61.45), (74.5, 61.95), (77.8, 61.65), (77.8, 62.15), (78.3, 61.65), (78.3, 62.15))]
BOTH_ENDS += [("+5V_EXT", x, y) for x, y in ((60.05, 32.65), (60.55, 32.65), (59.55, 33.15), (60.05, 33.15), (60.55, 33.15))]      # U27: fast pairs above its other end
BOTH_ENDS += [("VBUS_OUT", 50.1, 30.1), ("VBUS_OUT", 50.6, 30.1)]                # U14's output, else one via for 1.2 A
BOTH_ENDS += [("VIN", 60.9, 23.95), ("VIN", 61.25, 24.37)]                       # Q1: USB pairs separate it from U3 on the lower side, more goes down here

FLANK = ("U20", "U21", "U22", "U23", "U25", "U26", "U27")
FEED = {("J49", "+5V_EXT"), ("U12", "+5V_EXT"), ("U14", "+5V_EXT"), ("U18", "+5V_EXT"), ("U14", "VBUS_OUT"), ("D15", "VIN"), ("Q1", "VIN"), ("U1", "VBUS"), ("U1", "VIN"), ("J53", "+3V3"), ("J54", "+3V3"), ("L5", "+1V0"), ("U6", "+3V3"),
        ("U17", "+1V0"),
        *((u, "+5V_SERVO") for u in ("U20", "U21", "U22", "U23")), ("U20", "+5V_LR"), ("U21", "+5V_LF"), ("U22", "+5V_RR"), ("U23", "+5V_RF")}


def rectangle(x1, y1, x2, y2):
    s = pcbnew.SHAPE_POLY_SET()
    s.NewOutline()
    for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
        s.Append(mm(x), mm(y))
    return s


def polygon(points):
    s = pcbnew.SHAPE_POLY_SET()
    s.NewOutline()
    for x, y in points:
        s.Append(mm(x), mm(y))
    return s


def hull(points):
    points = sorted(set(points))
    sides = []
    for line in (points, points[::-1]):
        h = []
        for p in line:
            while len(h) > 1 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 0:
                h.pop()
            h.append(p)
        sides += h[:-1]
    s = pcbnew.SHAPE_POLY_SET()
    s.NewOutline()
    for p in sides:
        s.Append(mm(p[0]), mm(p[1]))
    return s


class Copper:
    """Areas and vias; knows what is in the way of a new via."""

    def __init__(self, board):
        self.b, self.near, self.hole = board, collections.defaultdict(list), []
        self.closed = [polygon(q) for q in [*SWITCH.values(), *UPPER.values(), *FANOUT]]
        for p in board.GetPads():
            q = p.GetBoundingBox()
            box = [pcbnew.ToMM(v) for v in (q.GetLeft(), q.GetTop(), q.GetRight(), q.GetBottom())]
            self.wall(p.GetNetname(), box, p.GetDrillSize().x > 0, p, [k for k in (F, B) if p.IsOnLayer(k)])
        for t in board.GetTracks():
            a, e, w = t.GetStart(), t.GetEnd(), pcbnew.ToMM(t.GetWidth(F) if t.Type() == pcbnew.PCB_VIA_T else t.GetWidth()) / 2
            x1, y1, x2, y2 = (pcbnew.ToMM(v) for v in (a.x, a.y, e.x, e.y))
            n = max(1, int(math.hypot(x2 - x1, y2 - y1) / 0.4))
            for i in range(n):
                p, q = [x1 + (x2 - x1) * i / n, y1 + (y2 - y1) * i / n], [x1 + (x2 - x1) * (i + 1) / n, y1 + (y2 - y1) * (i + 1) / n]
                self.wall(t.GetNetname(), [min(p[0], q[0]) - w, min(p[1], q[1]) - w, max(p[0], q[0]) + w, max(p[1], q[1]) + w], t.Type() == pcbnew.PCB_VIA_T, None, (F, B) if t.Type() == pcbnew.PCB_VIA_T else (t.GetLayer(),))
        for f in board.GetFootprints():
            for z in f.Zones():
                if z.GetIsRuleArea() and z.GetDoNotAllowVias():
                    q = z.GetBoundingBox()
                    self.wall("-", [pcbnew.ToMM(v) for v in (q.GetLeft(), q.GetTop(), q.GetRight(), q.GetBottom())], False, None)

    def wall(self, net, box, hole, pad, layers=(F, B)):
        for i in range(int(box[0] - 1), int(box[2] + 1) + 1):
            for j in range(int(box[1] - 1), int(box[3] + 1) + 1):
                self.near[i, j].append((net, box, hole, pad, layers))

    def free(self, net, x, y, r=0.225, lane=False):
        """Room for a via; with LANE also for one trace between it and the fine pins of a chip."""
        if not (0.6 + r < x < W - 0.6 - r and 0.6 + r < y < H - 0.6 - r):
            return False
        if any(q.Collide(at(x, y), mm(r + 0.15)) for q in self.closed) and net != "PMID":      # PMID's capacitors on the other side need vias there
            return False
        for other, (x1, y1, x2, y2), hole, pad, _ in self.near[int(x), int(y)]:
            d = math.hypot(max(x1 - x, 0, x - x2), max(y1 - y, 0, y - y2))
            if (other != net or not net) and d < r + (0.31 if lane and pad and not hole and min(x2 - x1, y2 - y1) < 0.26 else 0.11):
                return False
            if hole and d < 0.1 + 0.26 - (0.125 if x2 - x1 < 0.5 else 0):                                  # hole to hole
                return False
        return True

    def reach(self, net, layer, a, b):
        """No track or via of another net crosses the straight way between two points of one outer layer."""
        n = int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.1) + 1
        for i in range(n + 1):
            x, y = a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n
            for other, (x1, y1, x2, y2), _, pad, layers in self.near[int(x), int(y)]:
                if other != net and not pad and layer in layers and x1 - 0.2 < x < x2 + 0.2 and y1 - 0.2 < y < y2 + 0.2:
                    return False
        return True

    def via(self, net, x, y, size=0.45):
        v = pcbnew.PCB_VIA(self.b)
        v.SetPosition(at(x, y)), v.SetWidth(mm(size)), v.SetDrill(mm(0.2)), v.SetNet(self.b.FindNet(net)), v.SetLocked(True)
        self.b.Add(v)
        self.wall(net, [x - size / 2, y - size / 2, x + size / 2, y + size / 2], True, None)

    def zone(self, net, layer, shape, priority, solid=False):
        for i in range(shape.OutlineCount()):
            z = pcbnew.ZONE(self.b)
            z.Outline().BooleanAdd(shape.UnitSet(i))                              # not SetOutline: the zone would own what Python frees too
            z.SetLayer(layer), z.SetNet(self.b.FindNet(net)), z.SetAssignedPriority(priority), z.SetLocalClearance(mm(0.15)), z.SetMinThickness(mm(0.15))
            z.SetThermalReliefGap(mm(0.2)), z.SetThermalReliefSpokeWidth(mm(0.4)), z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
            z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL if solid else pcbnew.ZONE_CONNECTION_THERMAL)
            self.b.Add(z)


def power():
    board = pcbnew.LoadBoard(FILE)
    copper = Copper(board)
    plan_ = json.loads((HERE / "planes.json").read_text())
    everywhere = rectangle(0.4, 0.4, W - 0.4, H - 0.4)
    for layer in (IN1, IN4):
        board.SetLayerType(layer, pcbnew.LT_POWER)
        copper.zone("GND", layer, pcbnew.SHAPE_POLY_SET(everywhere), 0)
    p = board.FindFootprintByReference("U14").FindPadByNumber("3")               # between two fast pairs: its via first, before the supply takes the room
    t = pcbnew.PCB_TRACK(board)
    t.SetStart(at(49.1, 25.7)), t.SetEnd(p.GetPosition()), t.SetWidth(mm(0.2)), t.SetLayer(F), t.SetNet(p.GetNet()), t.SetLocked(True)
    board.Add(t)
    copper.via(p.GetNetname(), 49.1, 25.7, 0.4)
    for net, x, y in BOTH_ENDS:
        copper.via(net, x, y)
    g = plan_["grid"] / 2
    for net, k, runs in plan_["planes"]:
        shape = pcbnew.SHAPE_POLY_SET()
        for a, j, e in runs:
            shape.BooleanAdd(rectangle(a * 2 * g - g, j * 2 * g - g - 0.001, e * 2 * g + g, j * 2 * g + g + 0.001))
        shape.Deflate(mm(0.1), pcbnew.CORNER_STRATEGY_CHAMFER_ALL_CORNERS, mm(0.01))
        copper.zone(net, (IN2, IN3)[k], shape, 1)
    for net, k, points in UNCUT + WIDER:
        z = pcbnew.ZONE(board)
        z.Outline().BooleanAdd(polygon(points))
        z.SetIsRuleArea(True), z.SetDoNotAllowTracks(True), z.SetDoNotAllowVias(False), z.SetDoNotAllowPads(False), z.SetDoNotAllowFootprints(False), z.SetDoNotAllowZoneFills(False)
        z.SetLayer((IN2, IN3)[k]), z.SetZoneName("uncut " + net)
        board.Add(z)
    for net, k, points in WIDER:
        copper.zone(net, (IN2, IN3)[k], polygon(points), 2)
    for net, points in [*SWITCH.items(), *UPPER.items()]:
        side = F if net in UPPER else B
        copper.zone(net, side, polygon(points), 8, True)
        z = pcbnew.ZONE(board)
        z.Outline().BooleanAdd(polygon(points))
        for _, x, y in (q for q in BOTH_ENDS if q[0] == net):                   # its own vias are allowed
            z.Outline().BooleanSubtract(rectangle(x - 0.25, y - 0.25, x + 0.25, y + 0.25))
        boot = [p.GetBoundingBox() for p in board.GetPads() if p.GetNetname() == net.replace("_SW", "_BOOT") and p.IsOnLayer(B)] if net.endswith("_SW") else []
        if boot:                                                                # the pin beside SW and its capacitor need one short trace
            x1, y1, x2, y2 = (pcbnew.ToMM(v) for v in (min(q.GetLeft() for q in boot), min(q.GetTop() for q in boot), max(q.GetRight() for q in boot), max(q.GetBottom() for q in boot)))
            z.Outline().BooleanSubtract(rectangle(x1 - 0.12, y1 - 0.12, x2 + 0.12, y2 + 0.12))
            boot = [p.GetPosition() for p in board.GetPads() if p.GetNetname() == net.replace("_SW", "_BOOT") and p.IsOnLayer(B)]
            assert len(boot) == 2 and min(abs(boot[0].x - boot[1].x), abs(boot[0].y - boot[1].y)) < mm(0.05), net      # straight beside each other
            t = pcbnew.PCB_TRACK(board)
            t.SetStart(boot[0]), t.SetEnd(boot[1]), t.SetWidth(mm(0.25)), t.SetLayer(B), t.SetNet(board.FindNet(net.replace("_SW", "_BOOT"))), t.SetLocked(True)
            board.Add(t)
        z.SetIsRuleArea(True), z.SetDoNotAllowTracks(True), z.SetDoNotAllowVias(net != "PMID"), z.SetDoNotAllowPads(False), z.SetDoNotAllowFootprints(False), z.SetDoNotAllowZoneFills(False)
        z.SetLayer(side), z.SetZoneName("chip to coil " + net)
        board.Add(z)
    # areas around the pads of the big currents, on the side of the part
    pads = [(p, p.GetNetname(), p.GetParentFootprint().GetReference(), p.GetBoundingBox()) for p in board.GetPads() if p.GetNetname()]
    for layer in (F, B):
        copper.zone("GND", layer, pcbnew.SHAPE_POLY_SET(everywhere), 0)
        for net in LOCAL + WIDE:
            points, shape = [], pcbnew.SHAPE_POLY_SET()
            for p, name, ref, q in pads:
                if name != net or not p.IsOnLayer(layer):
                    continue
                x1, y1, x2, y2 = (pcbnew.ToMM(v) for v in (q.GetLeft(), q.GetTop(), q.GetRight(), q.GetBottom()))
                if net in LOCAL:
                    points += [(x1 - 0.2, y1 - 0.2), (x2 + 0.2, y1 - 0.2), (x2 + 0.2, y2 + 0.2), (x1 - 0.2, y2 + 0.2)]
                elif ref not in FLANK and (ref[0] in "ULQDFJM" or ref.startswith("RS")) or (ref[0] == "C" and max(x2 - x1, y2 - y1) > 0.8):
                    m = 0.9 if ref[0] not in "JR" else 0.5
                    if min(x2 - x1, y2 - y1) > 0.24 or ref[0] in "UM":
                        shape.BooleanAdd(rectangle(x1 - m, y1 - m, x2 + m, y2 + m))
            if points and max(p[0] for p in points) - min(p[0] for p in points) < 16:
                shape = hull(points)
            if shape.OutlineCount():
                copper.zone(net, layer, shape, 6 if net in LOCAL else 4, True)
    own = [{}, {}]
    for net, k, runs in plan_["planes"]:
        for a, j, e in runs:
            own[k].update({(i, j): net for i in range(a, e + 1)})
    for net, k, points in WIDER:
        shape = polygon(points)
        own[k].update({(i, j): net for i in range(int(W / 2 / g) + 1) for j in range(int(H / 2 / g) + 1) if shape.Contains(at(i * 2 * g, j * 2 * g))})

    def inside(net, x, y, need=all):                                            # an area of this net on both layers (or any), not just its border
        return need(all(own[k].get((round((x + a) / 2 / g), round((y + b) / 2 / g))) == net for a in (-0.4, 0, 0.4) for b in (-0.4, 0, 0.4)) for k in (0, 1))

    # vias: in the pads where they are big enough (filled and capped), else next to them
    count, lost, fed = collections.Counter(), collections.defaultdict(list), collections.Counter()
    feeds = collections.defaultdict(pcbnew.SHAPE_POLY_SET)
    ends, rails = set(), {}
    for ref in FLANK:                                                           # the two rails of a leg switch lie between its pins: copper and vias at both of their ends
        f = board.FindFootprintByReference(ref)
        layer, bars = B if f.IsFlipped() else F, []
        for number in ("5", "6"):
            q = f.FindPadByNumber(number)
            q, net = q.GetBoundingBox(), q.GetNetname()
            bars.append((net, [pcbnew.ToMM(v) for v in (q.GetLeft(), q.GetTop(), q.GetRight(), q.GetBottom())]))
        for (net, own_), (_, other) in (bars, bars[::-1]):
            k = 0 if own_[2] - own_[0] > own_[3] - own_[1] else 1                # the long direction: 0 = x, 1 = y
            side = 1 if own_[1 - k] > other[1 - k] else -1                       # away from the other rail
            inner = own_[1 - k] if side > 0 else own_[3 - k]
            for edge, way in ((own_[k], -1), (own_[k + 2], 1)):
                box = [0] * 4
                box[k], box[k + 2] = sorted((edge - 0.1 * way, edge + 1.0 * way))
                box[1 - k], box[3 - k] = sorted((inner, inner + side * 1.7))
                feeds[net, layer].BooleanAdd(rectangle(*box))
                mine = []
                for b in range(25, 150, 5):
                    for a in range(80, 15, -5):
                        q = [0, 0]
                        q[k], q[1 - k] = edge + a / 100 * way, inner + side * b / 100
                        if len(mine) < 8 and all(math.hypot(q[0] - x, q[1] - y) > 0.49 for x, y in mine) and inside(net, *q, any) and copper.free(net, *q):
                            copper.via(net, *q)
                            mine.append(q)
                fed[ref, net] += len(mine)
            rails[ref, net] = k, side, inner
            print("%s %s: %d vias at its ends" % (ref, net, fed[ref, net]))
            if fed[ref, net] >= 3:
                ends.add((ref, net))
    for p, net, ref, q in sorted(pads, key=lambda a: (not a[1].startswith(("+5V_L", "+5V_R")), (a[2], a[1]) not in FEED, a[2][0] == "C")):
        if net != "GND" and net not in WIDE + ("PMID",) or p.GetDrillSize().x > 0:
            continue
        x1, y1, x2, y2 = (pcbnew.ToMM(v) for v in (q.GetLeft(), q.GetTop(), q.GetRight(), q.GetBottom()))
        w, h, n = x2 - x1, y2 - y1, 0
        if (ref, net) in ends:
            continue
        heavy = ref[0] in "ULQF" or ref.startswith("RS") or ref in ("D1", "J2", "M1")
        most = 9 if heavy and w * h > 1 else 3 if w * h > 0.8 else 1
        if min(w, h) >= 0.44:
            a, e = max(1, int((w - 0.42) / 0.55) + 1), max(1, int((h - 0.42) / 0.55) + 1)
            spots = [(x1 + w / 2 + 0.55 * (i - (a - 1) / 2), y1 + h / 2 + 0.55 * (j - (e - 1) / 2)) for i in range(a) for j in range(e)]
            spots += [(x1 + w * i / 6, y1 + h * j / 6) for i in range(1, 6) for j in range(1, 6)]
            for x, y in spots:
                if n < most and (net in ("GND", "PMID") or inside(net, x, y, any)) and copper.free(net, x, y, lane=not heavy):
                    copper.via(net, x, y)
                    n += 1
        if heavy and n < 3 and net != "GND" and net not in ("+3V3_MCU", "CM5_3V3") and ref not in ("U8", "U17"):
            ring = [(x1 + w / 2 + r * math.cos(a / 12 * math.pi), y1 + h / 2 + r * math.sin(a / 12 * math.pi)) for r in (0.5, 0.6, 0.75, 0.9, 1.05, 1.2) for a in range(24)]
            for x, y in ring:
                if n < 3 and inside(net, x, y, any) and x1 - 0.65 < x < x2 + 0.65 and y1 - 0.65 < y < y2 + 0.65 and copper.free(net, x, y):
                    copper.via(net, x, y)
                    n += 1
        if n < 4 and (ref, net) in FEED and fed[ref, net] < 12:                                         # no room beside the pin: a wide area to the nearest free spot
            cx, cy = x1 + w / 2, y1 + h / 2
            spots = sorted((math.hypot(i, j) * 0.2, cx + 0.2 * i, cy + 0.2 * j) for i in range(-25, 26) for j in range(-25, 26))
            spots = [q for q in spots if inside(net, q[1], q[2], any) and copper.free(net, q[1], q[2], lane=ref[0] != "J" and ref not in FLANK)]
            if (ref, net) in rails:                                              # never behind the other rail
                k, away, inner = rails[ref, net]
                spots = [q for q in spots if (q[2 - k] - inner) * away > 0]
            side = F if p.IsOnLayer(F) else B
            spots = [q for q in spots if copper.reach(net, side, (min(max(q[1], x1), x2), min(max(q[2], y1), y2)), q[1:])]
            taken, least = [], 99
            for d, x, y in spots[:150]:                                          # the best group of six, near and complete
                group = [(x, y)]
                for _, u, v in sorted(spots, key=lambda q: math.hypot(q[1] - x, q[2] - y)):
                    if math.hypot(u - x, v - y) > 1.7 or len(group) > 5:
                        break
                    if all(math.hypot(u - a, v - b) > 0.5 for a, b in group):
                        group.append((u, v))
                if d + 0.8 * (6 - len(group)) < least:
                    least, taken = d + 0.8 * (6 - len(group)), group
            for x, y in taken:
                copper.via(net, x, y)
            n += len(taken)
            fed[ref, net] += len(taken)
            if taken:
                corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)] + [(x + a, y + b) for x, y in taken for a in (-0.35, 0.35) for b in (-0.35, 0.35)]
                feeds[net, side].BooleanAdd(hull(corners))
                print("%s.%s %s: fed from %.1f mm away" % (ref, p.GetNumber(), net, math.hypot(taken[0][0] - cx, taken[0][1] - cy)))
        count[net] += n
        if not n:
            lost[net].append(ref + "." + p.GetNumber())
    for net, x, y, ampere in plan_["changes"]:                                  # where a wide path changes the layer
        n = 0
        for a in range(0, 600):
            r = 0.17 * math.sqrt(a) * 1.6
            if n < 2 * ampere and inside(net, x + r * math.cos(2.4 * a), y + r * math.sin(2.4 * a)) and copper.free(net, x + r * math.cos(2.4 * a), y + r * math.sin(2.4 * a)):
                copper.via(net, x + r * math.cos(2.4 * a), y + r * math.sin(2.4 * a))
                n += 1
        count[net + " between the layers"] += n
        if n < ampere:
            print("%s changes the layer at %.0f, %.0f with only %d vias" % (net, x, y, n))
    for (net, layer), shape in feeds.items():
        copper.zone(net, layer, shape, 7, True)
    print(dict(count))
    print("without a via:", {k: len(v) for k, v in lost.items()}, "e.g.", lost["GND"][:12])
    for net, ampere, way in plan_["ways"]:                                       # signals must not cut the widest paths
        if ampere < 2 and net == "+3V3":
            continue
        half = ampere * 0.3 if ampere >= 2.5 else 0.35
        for k in (0, 1):
            shape = pcbnew.SHAPE_POLY_SET()
            for x, y, layer in way:
                if layer == k:
                    shape.BooleanAdd(rectangle(x - half, y - half, x + half, y + half))
            for i in range(shape.OutlineCount()):
                z = pcbnew.ZONE(board)
                z.Outline().BooleanAdd(shape.UnitSet(i))
                z.SetIsRuleArea(True), z.SetDoNotAllowTracks(True), z.SetDoNotAllowVias(False), z.SetDoNotAllowPads(False), z.SetDoNotAllowFootprints(False), z.SetDoNotAllowZoneFills(False)
                z.SetLayer((IN2, IN3)[k]), z.SetZoneName("wide path " + net)
                board.Add(z)
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    pcbnew.SaveBoard(FILE, board)


def route():
    """Puts routes.json (router.cpp) on the board and fills the areas around it."""
    board = pcbnew.LoadBoard(FILE)
    r = json.loads((HERE / "routes.json").read_text())
    layers = (F, IN1, IN2, IN3, IN4, B)
    for net, k, width, x1, y1, x2, y2 in r["tracks"]:
        t = pcbnew.PCB_TRACK(board)
        t.SetStart(at(x1, y1)), t.SetEnd(at(x2, y2)), t.SetWidth(mm(width)), t.SetLayer(layers[k]), t.SetNet(board.FindNet(net))
        board.Add(t)
    for net, x, y, size in r["vias"]:
        v = pcbnew.PCB_VIA(board)
        v.SetPosition(at(x, y)), v.SetWidth(mm(size)), v.SetDrill(mm(0.2)), v.SetNet(board.FindNet(net))
        board.Add(v)
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    board.BuildConnectivity()
    net, seen, loose = board.GetConnectivity(), set(), []
    for v in board.GetTracks():                                                  # vias and ends that lead to no pad: remove
        if v.m_Uuid.AsString() in seen:
            continue
        group, todo, pads = [], [v], 0
        seen.add(v.m_Uuid.AsString())
        while todo:
            u = todo.pop()
            group.append(u)
            for w in net.GetConnectedItems(u):
                if w.m_Uuid.AsString() not in seen:
                    pads += w.Type() == pcbnew.PCB_PAD_T
                    if w.Type() in (pcbnew.PCB_TRACE_T, pcbnew.PCB_VIA_T, pcbnew.PCB_ZONE_T):
                        seen.add(w.m_Uuid.AsString())
                        todo.append(w)
                elif w.Type() == pcbnew.PCB_ZONE_T:
                    pads += 1
        if not pads and not any(u.Type() == pcbnew.PCB_ZONE_T for u in group):
            loose += group
    for v in loose:
        board.Delete(v)
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    pcbnew.SaveBoard(FILE, board)
    print("%d traces, %d vias, %d loose ones removed" % (len(r["tracks"]), len(r["vias"]), len(loose)))


def copper(out):
    board = pcbnew.LoadBoard(FILE)
    layers = (F, IN1, IN2, IN3, IN4, B)
    r = {"size": [W, H], "polygons": [], "tracks": [], "vias": [], "pads": [], "keepouts": []}

    def put(net, k, shape):
        shape = pcbnew.SHAPE_POLY_SET(shape)
        shape.Fracture()
        for i in range(shape.OutlineCount()):
            line = shape.Outline(i)
            r["polygons"].append([net, k, [[round(pcbnew.ToMM(line.CPoint(j).x), 3), round(pcbnew.ToMM(line.CPoint(j).y), 3)] for j in range(line.PointCount())]])

    for z in list(board.Zones()) + [z for f in board.GetFootprints() for z in f.Zones()]:
        if z.GetIsRuleArea():
            line = z.Outline().Outline(0)
            r["keepouts"].append([[k for k, layer in enumerate(layers) if z.GetLayerSet().Contains(layer)], z.GetDoNotAllowTracks(), z.GetDoNotAllowVias(),
                                  [[round(pcbnew.ToMM(line.CPoint(j).x), 3), round(pcbnew.ToMM(line.CPoint(j).y), 3)] for j in range(line.PointCount())]])
        else:
            put(z.GetNetname(), layers.index(z.GetLayer()), z.GetFilledPolysList(z.GetLayer()))
    for t in board.GetTracks():
        a, e = t.GetStart(), t.GetEnd()
        if t.Type() == pcbnew.PCB_VIA_T:
            r["vias"].append([t.GetNetname(), round(pcbnew.ToMM(a.x), 4), round(pcbnew.ToMM(a.y), 4), pcbnew.ToMM(t.GetWidth(F)), pcbnew.ToMM(t.GetDrillValue())])
        else:
            r["tracks"].append([t.GetNetname(), layers.index(t.GetLayer()), pcbnew.ToMM(t.GetWidth())] + [round(pcbnew.ToMM(v), 4) for v in (a.x, a.y, e.x, e.y)])
    for p in board.GetPads():
        hole = p.GetAttribute() == pcbnew.PAD_ATTRIB_NPTH
        on = [k for k, layer in enumerate(layers) if hole or p.IsOnLayer(layer)]
        if on:
            shape = pcbnew.SHAPE_POLY_SET()
            p.TransformShapeToPolygon(shape, layers[on[0]], 0, mm(0.01), pcbnew.ERROR_INSIDE)
            line = shape.Outline(0)
            r["pads"].append([p.GetParentFootprint().GetReference(), p.GetNumber(), p.GetNetname(), on, p.GetDrillSize().x > 0,
                              [[round(pcbnew.ToMM(line.CPoint(j).x), 3), round(pcbnew.ToMM(line.CPoint(j).y), 3)] for j in range(line.PointCount())]])
    pathlib.Path(out).write_text(json.dumps(r, separators=(",", ":")))
    print({k: len(v) for k, v in r.items()})


if __name__ == "__main__":
    {"place": place, "power": power, "route": route, "copper": copper}[sys.argv[1]](*sys.argv[2:])
