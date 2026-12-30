"""design.py -> servo_board.kicad_pcb: parts, power areas, vias; the signal traces come from Freerouting.

Needs the Python that comes with KiCad (module pcbnew):
    PYTHON make_board.py place KICAD_SHARE     parts and areas, writes servo_board.dsn for the router
    java -jar freerouting.jar -de servo_board.dsn -do servo_board.ses
    PYTHON make_board.py finish                reads the traces, adds ground vias, fills the areas
"""
import math
import os
import pathlib
import sys

import pcbnew

import design
import make_library

HERE = pathlib.Path(__file__).parent
FILE, DSN, SES = (str(HERE / ("servo_board." + e)) for e in ("kicad_pcb", "dsn", "ses"))
F, B, IN1, IN2 = pcbnew.F_Cu, pcbnew.B_Cu, pcbnew.In1_Cu, pcbnew.In2_Cu
W, H = design.BOARD
VIA = tuple(float(v) for v in os.environ.get("SIGNAL_VIA", "0.45,0.2").split(","))      # smaller ones leave the router more room
WIDE = {"BAT", "BAT_F", "VIN", "SW", "+5V_SERVO"} | {"+5V_" + n for n in design.LEGS}


def mm(v):
    return pcbnew.FromMM(float(v))


def at(x, y):
    return pcbnew.VECTOR2I(mm(x), mm(y))


def box(x1, y1, x2, y2):
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def areas():
    """net, layer, outline, priority. Ground lies under everything."""
    e, c = 0.6, 1.9                                                             # board edge, cut corners
    whole = [(c, e), (W - c, e), (W - e, c), (W - e, H - c), (W - c, H - e), (c, H - e), (e, H - c), (e, c)]
    out = [("GND", layer, whole, 0) for layer in (F, IN1, B)]
    out += [("+3V3", IN2, [(c, e), (W - c, e), (W - e, c), (W - e, 32.3), (e, 32.3), (e, c)], 0),
            ("+5V_SERVO", IN2, [(e, 32.7), (75.0, 32.7), (75.0, H - e), (c, H - e), (e, H - c)], 0),
            ("GND", IN2, [(75.5, 32.7), (W - e, 32.7), (W - e, H - c), (W - c, H - e), (75.5, H - e)], 0),
            ("+5V_SERVO", F, box(62.2, 37.4, 71.4, 45.0), 3),
            ("+5V_SERVO", F, [(62.2, 40.9), (81.5, 40.9), (81.5, 47.2), (70.7, 47.2), (70.7, 45.0), (62.2, 45.0)], 2),
            ("SW", F, box(74.2, 34.0, 80.6, 40.4), 4),
            ("VIN", F, [(76.7, 23.2), (91.0, 23.2), (91.0, 36.3), (83.0, 36.3), (83.0, 34.4), (76.7, 34.4)], 5),
            ("BAT_F", F, box(82.9, 38.6, 91.2, 46.9), 5), ("BAT", F, box(71.2, 49.0, 91.2, 58.4), 5)]
    for n, name in enumerate(design.LEGS):
        x = 12.5 + 12.0 * n
        out.append(("+5V_" + name, F, [(x + 0.02, 38.0), (x + 0.55, 38.0), (x + 0.55, 40.3), (x + 1.5, 41.2), (x + 1.5, 43.0), (x - 0.7, 43.0), (x - 0.7, 48.2),
                                       (x + 5.0, 48.2), (x + 5.0, 50.0), (x + 3.9, 50.9), (x + 3.9, 56.0), (x - 3.9, 56.0), (x - 3.9, 50.9), (x - 5.6, 48.6),
                                       (x - 5.6, 42.0), (x + 0.02, 41.0)], 6))
        out.append(("+5V_SERVO", F, [(x + 0.1, 33.2), (x + 1.5, 33.2), (x + 1.5, 35.8), (x + 0.85, 36.4), (x - 0.02, 37.2), (x - 0.02, 40.0), (x - 0.5, 40.0),
                                     (x - 0.5, 36.6), (x - 1.3, 36.6), (x - 1.3, 35.15), (x + 0.1, 35.15)], 7))
    return out


def quiet():
    """Parts of the power areas on top that no signal may cut."""
    out = [box(74.6, 36.4, 80.4, 40.3), box(62.4, 37.5, 81.3, 45.2), box(70.9, 45.2, 81.3, 47.0), box(77.6, 23.4, 90.8, 28.0), box(83.2, 41.5, 91.0, 46.8), box(71.4, 49.2, 91.0, 58.2)]
    for n in range(len(design.LEGS)):
        x = 12.5 + 12.0 * n
        out += [box(x - 5.4, 42.4, x - 0.7, 47.6), box(x - 3.8, 53.6, x + 3.8, 55.9), box(x - 0.1, 40.3, x + 1.4, 42.4), box(x, 39.2, x + 0.55, 40.3), box(x - 3.0, 41.7, x - 0.1, 42.4),
                box(x + 0.15, 33.3, x + 1.45, 35.8), box(x - 1.2, 35.3, x + 0.15, 36.4), box(x - 0.45, 36.4, x - 0.05, 37.2), box(x - 1.9, 47.6, x - 0.6, 53.6), box(x + 0.6, 47.6, x + 1.9, 53.6)]
    return out


class Board:
    def __init__(self, board):
        self.b = board

    def net(self, name):
        return self.b.FindNet(name)

    def zone(self, name, layer, outline, priority):
        z = pcbnew.ZONE(self.b)
        z.SetLayer(layer)
        z.SetNet(self.net(name))
        z.SetAssignedPriority(priority)
        z.SetLocalClearance(mm(0.2))
        z.SetMinThickness(mm(0.2))
        z.SetThermalReliefGap(mm(0.25))
        z.SetThermalReliefSpokeWidth(mm(0.4))
        z.SetPadConnection(pcbnew.ZONE_CONNECTION_FULL if name in WIDE else pcbnew.ZONE_CONNECTION_THERMAL)
        z.SetIslandRemovalMode(pcbnew.ISLAND_REMOVAL_MODE_ALWAYS)
        line = z.Outline()
        line.NewOutline()
        for x, y in outline:
            line.Append(mm(x), mm(y))
        self.b.Add(z)

    def keep_traces_out(self, outline):
        z = pcbnew.ZONE(self.b)
        z.SetIsRuleArea(True)
        z.SetDoNotAllowTracks(True), z.SetDoNotAllowVias(False), z.SetDoNotAllowPads(False), z.SetDoNotAllowFootprints(False), z.SetDoNotAllowZoneFills(False)
        z.SetLayer(F)
        z.Outline().NewOutline()
        for x, y in outline:
            z.Outline().Append(mm(x), mm(y))
        self.b.Add(z)

    def via(self, name, x, y, size=0.6, drill=0.3):
        v = pcbnew.PCB_VIA(self.b)
        v.SetPosition(at(x, y))
        v.SetWidth(mm(size))
        v.SetDrill(mm(drill))
        v.SetNet(self.net(name))
        v.SetLocked(True)
        self.b.Add(v)

    def track(self, name, layer, start, end, width):
        t = pcbnew.PCB_TRACK(self.b)
        t.SetStart(at(*start)), t.SetEnd(at(*end))
        t.SetLayer(layer), t.SetWidth(mm(width)), t.SetNet(self.net(name))
        t.SetLocked(True)
        self.b.Add(t)

    def free(self, x, y, net, radius=0.3, gap=0.22):
        """Room for a via of this net here? (pads, traces, vias, holes, board edge)"""
        if not (1.0 < x < W - 1.0 and 1.0 < y < H - 1.0):
            return False
        p = at(x, y)
        for pad in self.b.GetPads():
            if pad.GetEffectiveShape(F).Collide(p, mm(radius + (gap if pad.GetNetname() != net else 0.1))):
                return False
        return not any(t.GetEffectiveShape(F if t.Type() == pcbnew.PCB_VIA_T else t.GetLayer()).Collide(p, mm(radius + (gap if t.GetNetname() != net or t.Type() == pcbnew.PCB_VIA_T else 0.05))) for t in self.b.GetTracks())


def text(board, words, x, y, size=1.0, turn=0):
    t = pcbnew.PCB_TEXT(board)
    t.SetText(words)
    t.SetPosition(at(x, y))
    t.SetTextSize(pcbnew.VECTOR2I(mm(size), mm(size)))
    t.SetTextThickness(mm(size * 0.15))
    t.SetTextAngleDegrees(turn)
    t.SetLayer(pcbnew.F_SilkS)
    board.Add(t)


def place(share):
    make_library.main()
    board = pcbnew.CreateEmptyBoard()
    board.SetCopperLayerCount(4)
    board.SetLayerType(IN1, pcbnew.LT_POWER), board.SetLayerType(IN2, pcbnew.LT_POWER)        # no signals in the planes
    s = board.GetDesignSettings()
    s.m_TrackMinWidth, s.m_MinClearance, s.m_ViasMinSize = mm(0.15), mm(0.15), mm(0.5)
    s.m_CopperEdgeClearance, s.m_HoleToHoleMin, s.m_MinThroughDrill = mm(0.4), mm(0.25), mm(0.2)
    normal = s.m_NetSettings.GetDefaultNetclass()
    normal.SetClearance(mm(0.15))
    normal.SetTrackWidth(mm(0.18))
    normal.SetViaDiameter(mm(VIA[0]))
    normal.SetViaDrill(mm(VIA[1]))
    for name in sorted({n for p in design.PARTS for n in p["nets"].values() if n}):
        board.Add(pcbnew.NETINFO_ITEM(board, name))
    r = 3.0
    edge = [((r, 0), (W - r, 0)), ((W, r), (W, H - r)), ((W - r, H), (r, H)), ((0, H - r), (0, r))]
    for a, b in edge:
        line = pcbnew.PCB_SHAPE(board, pcbnew.SHAPE_T_SEGMENT)
        line.SetStart(at(*a)), line.SetEnd(at(*b))
        line.SetLayer(pcbnew.Edge_Cuts), line.SetWidth(mm(0.1))
        board.Add(line)
    k = r * (1 - 0.70710678)
    for a, m, b in (((0, r), (k, k), (r, 0)), ((W - r, 0), (W - k, k), (W, r)), ((W, H - r), (W - k, H - k), (W - r, H)), ((r, H), (k, H - k), (0, H - r))):
        arc = pcbnew.PCB_SHAPE(board, pcbnew.SHAPE_T_ARC)
        arc.SetArcGeometry(at(*a), at(*m), at(*b))
        arc.SetLayer(pcbnew.Edge_Cuts), arc.SetWidth(mm(0.1))
        board.Add(arc)

    def load(name):
        lib, footprint = name.split(":")
        folder = HERE / "servo.pretty" if lib == "servo" else pathlib.Path(share) / "footprints" / (lib + ".pretty")
        f = pcbnew.FootprintLoad(str(folder), footprint)
        assert f, name
        f.SetFPID(pcbnew.LIB_ID(lib, footprint))
        return f

    for i, hole in enumerate(design.HOLES):
        f = load("MountingHole:MountingHole_2.7mm_M2.5")
        f.SetReference("H%d" % (i + 1)), f.SetValue("M2.5"), f.SetPosition(at(*hole))
        f.Reference().SetVisible(False)
        f.SetPath(pcbnew.KIID_PATH("/" + make_library.uid("hole", i)))
        board.Add(f)
    for p in design.PARTS:
        f = load(p["footprint"])
        f.SetReference(p["ref"]), f.SetValue(p["value"])
        f.SetPosition(at(*p["at"])), f.SetOrientationDegrees(p["turn"])
        f.SetPath(pcbnew.KIID_PATH("/" + make_library.uid(p["ref"])))
        f.SetDNP(not p["fit"])
        f.Reference().SetVisible(p["ref"][0] in "UQFJY")                       # no room for the small ones
        f.Reference().SetTextSize(pcbnew.VECTOR2I(mm(0.8), mm(0.8))), f.Reference().SetTextThickness(mm(0.12))
        shift = {"U1": (-3.0, -5.2), "U2": (-5.0, -4.6), "Y1": (0, 2.6), "U3": (-3.2, -0.2), "U4": (-3.2, -0.2), "U5": (-3.2, -0.2), "U6": (-3.2, -0.2)}.get(p["ref"])
        if shift:
            f.Reference().SetPosition(at(p["at"][0] + shift[0], p["at"][1] + shift[1]))
        f.SetField("MPN", p["mpn"])
        f.GetField("MPN").SetVisible(False)
        if p["ref"][1:].isdigit() and p["ref"][0] == "J" and int(p["ref"][1:]) >= 10:         # servo headers side by side
            f.Reference().SetVisible(False)
            for item in [i for i in f.GraphicalItems() if i.GetLayer() in (pcbnew.F_CrtYd, pcbnew.F_SilkS)]:
                f.Remove(item)
        for pad in f.Pads():
            number = pad.GetNumber()
            net = p["nets"].get(number, "")
            if net is None:                                                      # the name KiCad gives an open pin
                label = {no: n for no, n, _ in make_library.SYMBOLS.get(p["symbol"].split(":")[1], [])}.get(number, "Pin_%s" % number)
                net = "unconnected-(%s-%s-Pad%s)" % (p["ref"], label, number)
                board.Add(pcbnew.NETINFO_ITEM(board, net))
            if net:
                pad.SetNet(board.FindNet(net))
            if net == "GND" and p["ref"][0] == "U":
                pad.SetLocalZoneConnection(pcbnew.ZONE_CONNECTION_FULL)
        board.Add(f)
    b = Board(board)
    for area in areas():
        b.zone(*area)
    for outline in quiet():
        b.keep_traces_out(outline)
    for n, name in enumerate(design.LEGS):                                      # 5 V from the inner layer up to each fuse
        x = 12.5 + 12.0 * n
        for vx, vy in [(x + dx, y) for dx in (0.45, 1.15) for y in (33.7, 34.5, 35.3)]:
            b.via("+5V_SERVO", vx, vy)
        for start, end in (((x + 0.9, 38.725), (x + 1.65, 38.85)), ((x - 0.9, 38.275), (x - 1.75, 38.2))):       # GND and OVLO of the fuse
            b.via("GND", *end, 0.5, 0.25)
            b.track("GND", F, start, end, 0.2)
        for start, end in (((x + 0.725, 39.35), (x + 0.95, 39.35)), ((x + 0.95, 39.35), (x + 1.5, 39.9)), ((x + 1.5, 39.9), (x + 2.42, 39.9))):
            b.track("DVDT_" + name, F, start, end, 0.18)
        for i, ch in enumerate(design.CHANNELS[name]):                           # signals come from below and run straight to their pin
            px = x - 2.54 + 2.54 * i
            b.via("PWM%d" % ch, px, 48.3)
            b.track("PWM%d" % ch, F, (px, 48.3), (px, 49.09), 0.2)
            b.track("SERVO%d" % ch, F, (px, 50.11), (px, 52.4), 0.3)
        text(board, "%s  %d %d %d" % (name, *design.CHANNELS[name]), x, 59.6, 0.9)
        for words, y in (("S", 52.4), ("+", 54.94), ("-", 57.48)):
            text(board, words, x - 4.6, y, 0.9)
    for vx in (62.8, 65.1, 67.9, 70.7):                                         # and from the converter down to it
        for vy in (40.4, 41.2, 42.0):
            b.via("+5V_SERVO", vx, vy)
    for vx, vy in ((75.79, 32.3), (75.79, 33.1)):                               # heat and ground right under U1
        b.via("GND", vx, vy, 0.45, 0.2)
    b.via("GND", 72.0, 32.4)                                                    # R4, the converter's reference
    b.track("GND", F, (71.11, 32.9), (72.0, 32.4), 0.25)
    for f in board.GetFootprints():                                             # every small part gets its own way to the ground plane
        if f.GetReference()[0] not in "CRDY":
            continue
        for pad in [p for p in f.Pads() if p.GetNetname() == "GND"]:
            px, py = pcbnew.ToMM(pad.GetPosition().x), pcbnew.ToMM(pad.GetPosition().y)
            cx, cy = pcbnew.ToMM(f.GetPosition().x), pcbnew.ToMM(f.GetPosition().y)
            spots = [(px + dx * 0.1, py + dy * 0.1) for dx in range(-16, 17) for dy in range(-16, 17)]
            spots = [q for q in spots if b.free(*q, "GND", 0.25, 0.22)]
            if spots:                                                           # near the pad, on the side away from the part
                spot = min(spots, key=lambda q: math.hypot(q[0] - px, q[1] - py) - 0.3 * math.hypot(q[0] - cx, q[1] - cy))
                b.via("GND", *spot, 0.5, 0.25)
                b.track("GND", F, (px, py), spot, 0.25)
            else:
                print("no ground via for", f.GetReference())
    for words, x, y, size, turn in (("PiCrawler servo board  rev A", 46.0, 22.0, 0.9, 0), ("BATTERY", 66.0, 18.1, 0.8, 0), ("CHG", 72.0, 18.1, 0.8, 0),
                                    ("ON / 2 s OFF", 68.0, 26.6, 0.8, 0), ("PACK", 71.0, 51.7, 0.8, 0), ("TO HAT", 81.0, 51.7, 0.8, 0),
                                    ("GND 3V3 SDA SCL INT RUN", 5.6, 18.3, 0.6, 90)):
        text(board, words, x, y, size, turn)
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    pcbnew.SaveBoard(FILE, board)
    pcbnew.ExportSpecctraDSN(board, DSN)


def finish():
    board = pcbnew.LoadBoard(FILE)
    assert pcbnew.ImportSpecctraSES(board, SES)
    for t in board.GetTracks():                                                 # the router narrows some traces at small pads
        if t.Type() == pcbnew.PCB_TRACE_T and t.GetWidth() < mm(0.13):
            t.SetWidth(mm(0.13))
    b = Board(board)
    count, step = 0, 2.5
    for i in range(1, int(W / step)):                                            # ground of all layers together
        for j in range(1, int(H / step)):
            x, y = i * step, j * step
            hot = any(net != "GND" and layer == F and x > min(q[0] for q in o) - 0.6 and x < max(q[0] for q in o) + 0.6
                      and y > min(q[1] for q in o) - 0.6 and y < max(q[1] for q in o) + 0.6 for net, layer, o, _ in areas())
            if not hot and b.free(x, y, "GND"):
                b.via("GND", x, y)
                count += 1
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    for z in [z for z in board.Zones() if not z.GetIsRuleArea() and z.GetNetname() == "GND"]:      # islands the grid missed
        layer = z.GetLayer()
        fill = z.GetFilledPolysList(layer)
        for i in range(fill.OutlineCount()):
            line = fill.Outline(i)
            anchors = [t.GetPosition() for t in board.GetTracks() if t.Type() == pcbnew.PCB_VIA_T and t.GetNetname() == "GND"]
            anchors += [p.GetPosition() for p in board.GetPads() if p.GetNetname() == "GND" and p.GetAttribute() == pcbnew.PAD_ATTRIB_PTH]
            if any(line.PointInside(p) for p in anchors):
                continue
            bb = line.BBox()
            x1, y1, x2, y2 = (pcbnew.ToMM(v) for v in (bb.GetLeft(), bb.GetTop(), bb.GetRight(), bb.GetBottom()))
            spots = [(x1 + 0.1 * a, y1 + 0.1 * c) for a in range(int((x2 - x1) * 10) + 1) for c in range(int((y2 - y1) * 10) + 1)]
            spot = next((q for q in spots if line.PointInside(at(*q)) and b.free(*q, "GND", 0.25, 0.2)), None)
            if spot:
                b.via("GND", *spot, 0.5, 0.25)
                count += 1
            else:
                print("no room for a via: island at %.1f..%.1f, %.1f..%.1f" % (x1, x2, y1, y2))
    pcbnew.ZONE_FILLER(board).Fill(board.Zones())
    inner = sum(t.GetLayer() in (IN1, IN2) for t in board.GetTracks() if t.Type() == pcbnew.PCB_TRACE_T)
    pcbnew.SaveBoard(FILE, board)
    print("traces in the inner planes: %d" % inner)
    print("%d ground vias, %d traces" % (count, len(board.GetTracks())))


if __name__ == "__main__":
    place(sys.argv[2]) if sys.argv[1] == "place" else finish()
