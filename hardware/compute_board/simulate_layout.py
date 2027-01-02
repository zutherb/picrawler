"""What the real copper does: voltage lost on the way, current in the vias, heat, and the fast pairs.

    KICAD_PYTHON make_board.py copper copper.json
    python3 simulate_layout.py copper.json [resistance.json]        (needs numpy and a C compiler)

Every area, trace, via and pad of a supply becomes a net of small resistors (0.2 mm squares on all six layers) that is
solved for the currents of full load. The same squares, now conducting heat, give the temperature. The fast pairs are
checked for length, difference in length, impedance along the way, loss and neighbours.
Marked (e) = estimated.
"""
import collections
import concurrent.futures
import ctypes
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile

import numpy as np

import design

G = 0.2                                                                          # mm
HOT = 60                                                                         # deg C of the copper, for its resistance
RHO = 1.72e-8 * (1 + 0.0039 * (HOT - 20))                                        # Ohm m
THICK = [35e-6] + [15.2e-6] * 4 + [35e-6]                                        # JLC06161H-3313: 1 oz outside, 0.5 oz inside
GAP = [0.0994, 0.55, 0.1088, 0.55, 0.0994]                                       # mm of insulation between the layers
PLATING = 18e-6
SERVO_LEG, LEGS = 2.5, ("LF", "RF", "LR", "RR")                                  # A: what a leg's fuse lets through for long
VBAT = 7.0
# A at full load, everything at once
PI = {"M1": 5.0, "U14": 1.2, "U18": 0.2, "U12": 0.5, "J49": 0.6, "J45": 0.1, "U29": 0.17}
EXT = {"F2" if k == "J45" else k: a for k, a in PI.items() if k != "M1"}         # the lights sit behind a fuse
PI_WAYS = {"U25": PI["M1"], "U27": sum(EXT.values())}                            # the guards
V33 = {"J53": 2.5, "J54": 1.2, "U17": 0.5, "U6": 0.3, "J40": 0.1, "J36": 0.1, "J32": 0.1}
SERVO = 4 * SERVO_LEG
IN = {"U4": 5.09 * SERVO / 0.93 / VBAT, "U3": 5.1 * sum(PI.values()) / 0.93 / VBAT, "U5": 3.3 * sum(V33.values()) / 0.93 / VBAT}
CASES = {
    "BAT": ("J1", {"F1": sum(IN.values())}, 7.0), "BAT_F": ("F1", {"Q1": sum(IN.values())}, 7.0), "VIN": ("Q1", IN, VBAT),
    "+5V_SERVO": ("L3", {"U20": SERVO_LEG, "U21": SERVO_LEG, "U22": SERVO_LEG, "U23": SERVO_LEG}, 5.09),
    **{"+5V_" + leg: ("U%d" % (20 + i), {"RS%d" % ch: 0.83 for ch in design.CHANNELS[leg]}, 5.0) for i, leg in enumerate(design.LEGS)},
    **{"SV%d" % ch: ("RS%d" % ch, {"J%d" % (10 + ch): 1.1}, 5.0) for ch in range(12)},                    # from the shunt to the plug: a jammed servo
    "+5V_PI": ("L2", PI_WAYS, 5.1), "+5V_CM5": ("U25", {"M1": PI["M1"]}, 5.1), "+5V_EXT": ("U27", EXT, 5.1), "+3V3_RAW": ("L4", {"U26": sum(V33.values())}, 3.38), "+3V3": ("U26", V33, 3.35), "+1V0": ("L5", {"U17": 0.8}, 1.0), "VBUS": ("J2", {"U1": 3.0}, 9.0), "VBUS_OUT": ("U14", {"J51": 1.2}, 5.0),
}
# charging current flows back through VIN: from U1 to Q1
CASES["VIN charging"] = ("U1", {"Q1": 2.0}, 8.4)
# the short ways between chip and coil carry the whole current (a name with a space stays out of resistance.json's use)
CASES.update({"PMID coil": ("U1", {"L1": 3.0}, 5.0), "CHG_SW coil": ("L1", {"U1": 3.0}, 5.0), "SRV_SW coil": ("U4", {"L3": SERVO}, 5.0), "PI_SW coil": ("U3", {"L2": sum(PI.values())}, 5.0),
              "V33_SW coil": ("U5", {"L4": sum(V33.values())}, 3.3), "V10_SW coil": ("U6", {"L5": 0.8}, 1.0)})
NECK = 25                                                                        # A per mm of width at one spot: more than a short neck of 35 um stands (e)


def fill(polygon, shape):
    """Cells whose middle is inside; even-odd, line by line."""
    p = np.asarray(polygon)
    mask = np.zeros(shape, bool)
    y1, y2 = max(0, int(p[:, 1].min() / G)), min(shape[0] - 1, int(p[:, 1].max() / G) + 1)
    a, b = p, np.roll(p, -1, axis=0)
    for j in range(y1, y2 + 1):
        y = (j + 0.5) * G
        hit = (a[:, 1] > y) != (b[:, 1] > y)
        x = np.sort(a[hit, 0] + (y - a[hit, 1]) * (b[hit, 0] - a[hit, 0]) / (b[hit, 1] - a[hit, 1]))
        for u, v in zip(x[::2], x[1::2], strict=True):
            mask[j, max(0, math.ceil(u / G - 0.5)):max(0, math.floor(v / G - 0.5) + 1)] = True
    return mask


def line(x1, y1, x2, y2):
    """Squares under a trace, each one sharing an edge with the next: only such neighbours conduct, a step over a corner would cut the trace."""
    n = max(1, int(math.hypot(x2 - x1, y2 - y1) / G * 2))
    out, last = {}, None
    for i in range(n + 1):
        j, k = int((y1 + (y2 - y1) * i / n) / G + 1e-6), int((x1 + (x2 - x1) * i / n) / G + 1e-6)
        if last:
            a, b = last
            while a != j and b != k:
                a += 1 if j > a else -1
                out[a, b] = True
        out[j, k] = True
        last = j, k
    return list(out)


def library():
    folder = pathlib.Path(tempfile.gettempdir()) / ("picrawler_solve_%d" % os.getuid())
    folder.mkdir(mode=0o700, exist_ok=True)
    source, out = pathlib.Path(__file__).with_name("solve.c"), folder / "solve.so"
    if not out.exists() or out.stat().st_mtime < source.stat().st_mtime:
        new = folder / ("solve%d.so" % os.getpid())
        subprocess.run(["cc", "-O3", "-ffast-math", "-shared", "-fPIC", "-o", str(new), str(source), "-lm"], check=True)
        new.replace(out)
    both = ctypes.CDLL(str(out))
    f = both.solve
    d, i = np.ctypeslib.ndpointer(np.float64, flags="C"), np.ctypeslib.ndpointer(np.int32, flags="C")
    f.argtypes = [ctypes.c_long, i, d, d, d, d, ctypes.c_double, ctypes.c_int]
    both.reach.argtypes = [ctypes.c_long, i, np.ctypeslib.ndpointer(np.uint8, flags="C")]
    both.reach.restype = None
    return both


def solve(gx, gy, gz, load, fixed, extra=None, tol=1e-6):
    """Conductances between neighbours, currents into the cells, cells held at zero -> voltage of every cell."""
    diag = np.zeros(load.shape)
    for g, a, b in ((gx, np.s_[:, :, :-1], np.s_[:, :, 1:]), (gy, np.s_[:, :-1], np.s_[:, 1:]), (gz, np.s_[:-1], np.s_[1:])):
        diag[a] += g
        diag[b] += g
    if extra is not None:
        diag += extra
    free = (diag > 0) & ~fixed
    n = int(free.sum())
    index = np.full(load.shape, -1, np.int32)
    index[free] = np.arange(n)
    link, g6 = np.full((n, 6), -1, np.int32), np.zeros((n, 6))
    for k, (g, a, b) in enumerate(((gx, np.s_[:, :, :-1], np.s_[:, :, 1:]), (gy, np.s_[:, :-1], np.s_[:, 1:]), (gz, np.s_[:-1], np.s_[1:]))):
        for m, (u, v) in enumerate(((a, b), (b, a))):
            ok = (index[u] >= 0) & (g > 0)
            link[index[u][ok], 2 * k + m] = index[v][ok]
            g6[index[u][ok], 2 * k + m] = g[ok]
    x, lib = np.zeros(n), library()
    # what has no way to a held cell (or to the air) would float: it gets no current
    held = np.zeros(load.shape, bool)
    for g, a, b in ((gx, np.s_[:, :, :-1], np.s_[:, :, 1:]), (gy, np.s_[:, :-1], np.s_[:, 1:]), (gz, np.s_[:-1], np.s_[1:])):
        held[a] |= (g > 0) & fixed[b]
        held[b] |= (g > 0) & fixed[a]
    mark = (held[free] if extra is None else np.ones(n, bool)).astype(np.uint8)
    lib.reach(n, link, mark)
    reached = np.zeros(load.shape, bool)
    reached[free] = mark > 0
    load = np.where(reached, load, 0)
    used = lib.solve(n, link, g6, diag[free].copy(), load[free].copy(), x, tol, 40000)
    assert used < 40000, "no solution"
    out = np.zeros(load.shape)
    out[free] = x
    out[free & ~reached] = np.nan
    return out


class Net:
    def __init__(self, c, name):
        w, h = c["size"]
        shape = (int(h / G) + 1, int(w / G) + 1)
        self.cells = np.zeros((6, *shape), bool)
        thin = np.ones((6, *shape))                                              # traces are narrower than a cell or wider
        for net, k, polygon in c["polygons"]:
            if net == name:
                self.cells[k] |= fill(polygon, shape)
        self.pads = collections.defaultdict(list)
        self.z = np.zeros((5, *shape))
        self.via_list = []
        for ref, number, net, on, hole, polygon in c["pads"]:
            if net == name:
                m = fill(polygon, shape)
                if not m.any():
                    q = np.mean(polygon, axis=0)
                    m[int(q[1] / G), int(q[0] / G)] = True
                for k in on:
                    self.cells[k] |= m
                self.pads[ref].append((number, on, m))
                if hole:
                    j, i = np.argwhere(m).mean(axis=0).astype(int)
                    self.barrel(j, i, 0.5)
        for net, k, width, x1, y1, x2, y2 in c["tracks"]:
            if net == name:
                way = line(x1, y1, x2, y2)
                longer = max(1.0, (len(way) - 1) * G / max(math.hypot(x2 - x1, y2 - y1), G))     # the stairs of a slanting trace are longer than the trace
                for j, i in way:
                    if not self.cells[k, j, i]:
                        self.cells[k, j, i], thin[k, j, i] = True, width / G * longer
        for net, x, y, _, drill in c["vias"]:
            if net == name:
                j, i = int(y / G + 1e-6), int(x / G + 1e-6)                         # rounded as in line()
                self.barrel(j, i, drill)
                self.via_list.append((x, y, j, i))
        self.thin = np.where(self.cells, thin, 1)
        s = np.array([t / RHO for t in THICK])[:, None, None] * self.cells * thin
        self.x = np.where((s[:, :, 1:] > 0) & (s[:, :, :-1] > 0), 2 / (1 / np.maximum(s[:, :, 1:], 1e-9) + 1 / np.maximum(s[:, :, :-1], 1e-9)), 0)
        self.y = np.where((s[:, 1:] > 0) & (s[:, :-1] > 0), 2 / (1 / np.maximum(s[:, 1:], 1e-9) + 1 / np.maximum(s[:, :-1], 1e-9)), 0)

    def barrel(self, j, i, drill):
        self.cells[0, j, i] = self.cells[:, j, i].any() or self.cells[0, j, i]
        for k, gap in enumerate(GAP):
            self.z[k, j, i] += math.pi * drill * 1e-3 * PLATING / (RHO * gap * 1e-3)

    def run(self, source, sinks):
        load, fixed = np.zeros(self.cells.shape), np.zeros(self.cells.shape, bool)

        def spread(ref):
            m = np.zeros(self.cells.shape, bool)
            for _, on, q in self.pads[ref]:
                m[on[0]] |= q
            return m

        assert self.pads[source], source
        fixed |= spread(source)
        there = ~np.isnan(solve(self.x, self.y, self.z, load, fixed))             # no current yet: only shows what is connected
        self.open = []
        for ref, ampere in sinks.items():
            for number, on, q in self.pads[ref]:
                if not there[on[0]][q].any():
                    self.open.append(ref + "." + number)
            m = spread(ref) & there
            if m.any():
                load[m] -= ampere / m.sum()
        v = solve(self.x, self.y, self.z, load, fixed)
        drop = {ref: -float(v[spread(ref) & there].mean()) if (spread(ref) & there).any() else math.nan for ref in sinks}
        v = np.nan_to_num(v)
        lost = float((self.x * (v[:, :, 1:] - v[:, :, :-1]) ** 2).sum() + (self.y * (v[:, 1:] - v[:, :-1]) ** 2).sum() + (self.z * (v[1:] - v[:-1]) ** 2).sum())
        flow = np.abs(self.z * (v[1:] - v[:-1]))
        vias = max(((float(flow[:, j, i].max()), x, y) for x, y, j, i in self.via_list), default=(0, 0, 0))
        sheet = np.zeros(self.cells.shape)
        sheet[:, :, :-1] = np.maximum(sheet[:, :, :-1], np.abs(self.x * (v[:, :, 1:] - v[:, :, :-1])) / G)
        sheet[:, :-1] = np.maximum(sheet[:, :-1], np.abs(self.y * (v[:, 1:] - v[:, :-1])) / G)
        sheet /= np.minimum(self.thin, 1)                                         # in a trace narrower than a square
        if sheet.max() > NECK:
            k, j, i = np.unravel_index(sheet.argmax(), sheet.shape)
            self.open.append("NARROW: %.0f A per mm on layer %d at %.1f, %.1f" % (sheet.max(), k + 1, (i + 0.5) * G, (j + 0.5) * G))
        heat = np.zeros(self.cells.shape)
        qx, qy = self.x * (v[:, :, 1:] - v[:, :, :-1]) ** 2, self.y * (v[:, 1:] - v[:, :-1]) ** 2
        heat[:, :, 1:] += qx
        heat[:, 1:] += qy
        dense = [float(np.quantile(sheet[k][self.cells[k]], 0.995)) if self.cells[k].any() else 0 for k in range(6)]
        return drop, lost, vias, dense, heat.sum(axis=0), self.open


def supply(args):
    path, case = args
    with open(path, encoding="utf-8") as f:
        c = json.load(f)
    source, sinks, volt = CASES[case]
    return (case, source, sinks, volt, *Net(c, case.split(" ")[0]).run(source, sinks))


def alone(args):
    """Ohm of one way with no other load on: what the copper itself is worth. The values with all loads on are the voltage that part
    really loses, divided by its own small current: right for simulate_board.py, but no measure for one trace."""
    path, case, sink = args
    with open(path, encoding="utf-8") as f:
        c = json.load(f)
    return Net(c, case).run(CASES[case][0], {sink: 1.0})[0][sink]


def ground(path):
    """All return currents at once: loads -> their converter -> battery plug."""
    with open(path, encoding="utf-8") as f:
        c = json.load(f)
    n = Net(c, "GND")
    flows = collections.Counter()
    for leg, plugs in (("LR", (10, 11, 12)), ("LF", (13, 14, 15)), ("RR", (16, 17, 18)), ("RF", (19, 20, 21))):
        for p in plugs:
            flows["J%d" % p] += SERVO_LEG / 3
    for loads, chip in ((PI, "U3"), (V33, "U5")):
        for ref, a in loads.items():
            flows[ref] += a
            flows[chip] -= a
    flows["U4"] -= SERVO
    for chip, a in IN.items():
        flows[chip] += a
    return n.run("J1", {k: -v for k, v in flows.items() if n.pads[k]})


def temperature(c, copper_heat, chips, air=25.0):
    """Steady state: every layer spreads heat, both faces give it to still air (10 W/m2K with radiation, e)."""
    w, h = c["size"]
    shape = (int(h / G) + 1, int(w / G) + 1)
    cover = np.zeros((6, *shape), bool)
    for _, k, polygon in c["polygons"]:
        cover[k] |= fill(polygon, shape)
    sheet = sum(np.where(cover[k], 390 * THICK[k], 0) for k in range(6)) + 0.3 * 1.6e-3      # W/K per square, copper and glass
    q = 4                                                                        # coarser squares are enough here
    rows, columns = shape[0] // q, shape[1] // q
    s = sheet[:rows * q, :columns * q].reshape(rows, q, columns, q).mean(axis=(1, 3))[None]
    load = copper_heat[:rows * q, :columns * q].reshape(rows, q, columns, q).sum(axis=(1, 3))[None].copy()
    place = {}
    for ref, _, _, _, _, polygon in c["pads"]:
        place.setdefault(ref, []).append(np.mean(polygon, axis=0))
    for ref, watt in chips.items():
        x, y = np.mean(place[ref], axis=0)
        j, i = int(y / G / q), int(x / G / q)
        load[0, max(0, j - 2):j + 3, max(0, i - 2):i + 3] += watt / load[0, max(0, j - 2):j + 3, max(0, i - 2):i + 3].size
    x, y = 2 / (1 / s[:, :, 1:] + 1 / s[:, :, :-1]), 2 / (1 / s[:, 1:] + 1 / s[:, :-1])
    lose = np.full(s.shape, 2 * 10 * (G * q * 1e-3) ** 2)
    t = air + solve(x, y, np.zeros((0, *s.shape[1:])), load, np.zeros(s.shape, bool), extra=lose)[0]

    def near(ref):
        px, py = np.mean(place[ref], axis=0)
        j, i = int(py / G / q), int(px / G / q)
        return float(t[max(0, j - 2):j + 3, max(0, i - 2):i + 3].max())

    return t, {ref: near(ref) for ref in list(chips) + ["U13", "J53", "J54", "U17", "U8"]}


def impedance(width, gap):
    """Pair on an outer layer 0.0994 mm above ground, under solder mask; table from a field solution."""
    table = {0.12: (100.4, 93.8, 88.3, 83.4, 79.1), 0.16: (107.7, 100.3, 94.1, 88.6, 83.9), 0.20: (112.4, 104.5, 97.8, 92.0, 86.9)}
    widths = (0.09, 0.11, 0.13, 0.15, 0.17)
    rows = [float(np.interp(width, widths, table[g])) for g in (0.12, 0.16, 0.20)]
    return float(np.interp(gap, (0.12, 0.16, 0.20), rows))


# GHz, Ohm, allowed difference in mm: 5 % of a bit (5 GT/s: 1.7 mm, HDMI 6 Gbit/s: 1.4 mm); for a clock half a millimetre more does not matter at all
RATE = {"HDMI": (3.0, 100, 1.4), "CAM": (0.75, 100, 5.0), "SS": (2.5, 90, 1.7), "USB": (0.24, 90, 10.0), "CLK": (0.1, 100, 3.0)}


def fast(c):
    pairs = collections.defaultdict(lambda: collections.defaultdict(list))
    for net, k, width, *q in c["tracks"]:
        m = re.fullmatch(r"(.*)_([PN])", net)
        if m and not m[1].startswith(("SPK", "BATI")):
            pairs[m[1]][m[2]].append((k, width, *q))
    vias = collections.Counter(v[0] for v in c["vias"])
    out = []
    for name, ways in sorted(pairs.items()):
        length = {s: sum(math.hypot(q[4] - q[2], q[5] - q[3]) for q in ways[s]) for s in "PN"}
        ghz, want, allowed = next((v for k, v in RATE.items() if (k in name if k == "CLK" else name.startswith(k))), (2.5, 85, 1.7))
        coupled = total = 0.0
        for k, width, x1, y1, x2, y2 in ways["P"]:
            d = math.hypot(x2 - x1, y2 - y1)
            total += d
            for kk, w2, u1, v1, u2, v2 in ways["N"]:
                e = math.hypot(u2 - u1, v2 - v1)
                if kk == k and d > 0.3 and e > 0.3 and abs((x2 - x1) * (v2 - v1) - (y2 - y1) * (u2 - u1)) < 0.02 * d * e:
                    apart = abs((x2 - x1) * (v1 - y1) - (y2 - y1) * (u1 - x1)) / d
                    along = sorted(((u - x1) * (x2 - x1) + (v - y1) * (y2 - y1)) / d for u, v in ((u1, v1), (u2, v2)))
                    if apart - width / 2 - w2 / 2 < 0.21:
                        coupled += max(0, min(d, along[1]) - max(0, along[0]))
        width = collections.Counter()
        for q in ways["P"]:
            width[q[1]] += math.hypot(q[4] - q[2], q[5] - q[3])
        w = width.most_common(1)[0][0]
        z = impedance(w, 0.17 if w > 0.13 else 0.16)
        # loss: skin effect in copper with some roughness (e) and dielectric (4.1, 0.02)
        skin = 1.3 * 8.686 * math.sqrt(math.pi * ghz * 1e9 * 4e-7 * math.pi * 1.72e-8) / (w * 1e-3 * z) * 1e-3
        glass = 8.686 * math.pi * ghz * 1e9 * math.sqrt(2.96) / 3e8 * 0.02 * 1e-3
        out.append((name, max(length.values()), length["P"] - length["N"], vias[name + "_P"], 100 * coupled / total, z, want, (skin + glass) * max(length.values()), ghz, allowed))
    return out


def main(path, resistance=None):
    with open(path, encoding="utf-8") as f:
        c = json.load(f)
    heat, ohm, faults = 0, {}, []
    with concurrent.futures.ProcessPoolExecutor(5) as pool:
        back = pool.submit(ground, path)
        print("%-13s %-5s %-46s %7s %14s   %s" % ("supply", "from", "voltage lost on the way, mV", "watt", "busiest via", "A per mm of width, layer by layer"))
        for case, source, sinks, volt, drop, lost, via, dense, q, missing in pool.map(supply, [(path, k) for k in CASES]):
            bad = "  <-- more than 3 %" if max(drop.values()) > 0.03 * volt else ""
            print("%-13s %-5s %-46s %7.2f %5.2f A %3.0f,%2.0f   %s%s" % (case, source, " ".join("%s %s" % (k, "OPEN" if math.isnan(v) else "%.0f" % (1000 * v)) for k, v in drop.items()), lost, *via, " ".join("%.1f" % d for d in dense), bad))
            faults += [case + ": " + q for q in missing if q.startswith("NARROW") or math.isnan(max(drop.values(), key=lambda v: (math.isnan(v), v)))]
            if missing:
                print("              look at: %s" % " ".join(missing))
            if case != "VIN charging" and not case.startswith(("PMID", "CHG")):
                heat = heat + q
            ohm[case] = {k: v / sinks[k] for k, v in drop.items()}
        ways = [(path, case, sink) for case, (_, sinks, _) in CASES.items() if " " not in case and len(sinks) > 1 for sink in sinks]
        print("\nmOhm of one way with no other load on")
        for (_, case, sink), v in zip(ways, pool.map(alone, ways), strict=True):
            ohm.setdefault(case + " alone", {})[sink] = v                        # the space keeps it out of simulate_board.py
        for case in dict.fromkeys(w[1] for w in ways):
            print("%-13s %s" % (case, " ".join("%s %.1f" % (k, 1000 * v) for k, v in ohm[case + " alone"].items())))
        print()
        drop, lost, via, dense, q, missing = back.result()
        heat = heat + q
        if missing:
            print("              GND not connected: %s" % " ".join(missing))
        worst = sorted(drop.items(), key=lambda a: -abs(a[1]))[:9]
        print("%-13s %-5s %-46s %7.2f %5.2f A %3.0f,%2.0f   %s" % ("GND", "J1", " ".join("%s %.0f" % (k, 1000 * abs(v)) for k, v in worst), lost, *via, " ".join("%.1f" % d for d in dense)))
    if resistance:
        with open(resistance, "w", encoding="utf-8") as f:
            json.dump({**ohm, "faults": {q: 0 for q in faults}}, f, indent=1)

    def buck(volt, ampere, high, low, coil, switching):
        d = volt / VBAT
        return ampere ** 2 * (high * d + low * (1 - d)) + switching, ampere ** 2 * coil

    for title, part in (("everything at full load for long", 1.0), ("walking: legs a third, module and cards half (e)", None)):
        servo, pi, v33 = (SERVO, sum(PI.values()), sum(V33.values())) if part else (SERVO / 3, sum(PI.values()) / 2, sum(V33.values()) / 2)
        (u4, l3), (u3, l2), (u5, l4) = buck(5.09, servo, 0.0204, 0.0095, 0.0166, 0.5), buck(5.1, pi, 0.0204, 0.0095, 0.0166, 0.5), buck(3.38, v33, 0.026, 0.012, 0.0074, 0.4)
        share = 1.0 if part else 0.2
        total = (5.09 * servo + 5.1 * pi + 3.3 * v33) / 0.93 / VBAT
        chips = {"U4": u4, "L3": l3, "U3": u3, "L2": l2, "U5": u5, "L4": l4, "Q1": total ** 2 * 0.013, "F1": total ** 2 * 0.0056, "U17": 1.0, "U6": 0.1, "U8": 0.2,
                 **{u: (servo / 4) ** 2 * 0.0283 for u in ("U20", "U21", "U22", "U23")},
                 "U25": (PI["M1"] * (1 if part else 0.5)) ** 2 * 0.0283, "U26": v33 ** 2 * 0.0283, "U27": (sum(EXT.values()) * (1 if part else 0.5)) ** 2 * 0.0283}
        t, at = temperature(c, heat * share, chips)
        print("\n%s: %.1f W in the board (without module and cards), 25 deg C still air" % (title, sum(chips.values()) + share * float(np.sum(heat))))
        print("  hottest spot %.0f deg C at x %.0f y %.0f;" % (t.max(), np.unravel_index(t.argmax(), t.shape)[1] * G * 4, np.unravel_index(t.argmax(), t.shape)[0] * G * 4),
              " ".join("%s %.0f" % a for a in sorted(at.items(), key=lambda a: -a[1])))
    print("\n%-9s %7s %8s %5s %8s %9s %15s" % ("pair", "mm", "P-N mm", "vias", "coupled", "Ohm", "loss at"))
    for name, mm, skew, vias, coupled, z, want, loss, ghz, allowed in fast(c):
        print("%-9s %7.1f %8.2f %5d %6.0f %% %4.0f (%3.0f) %5.2f dB %4.2f GHz%s" % (name, mm, skew, vias, coupled, z, want, loss, ghz, "  <-- lengths differ too much" if abs(skew) > allowed else ""))


if __name__ == "__main__":
    main(*sys.argv[1:])
