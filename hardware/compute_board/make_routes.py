"""copper.json (make_board.py copper) -> board.txt for router.cpp, and its answer -> routes.json

    python3 make_routes.py board COPPER_JSON BOARD_TXT
    python3 make_routes.py take BOARD_TXT ROUTES_TXT COPPER_JSON
    python3 make_routes.py wide COPPER_JSON          last: supply traces as wide as there is room (COPPER_JSON without routes)

The first two with "patch" at the end: a second pass on the board with its traces, for pieces that are still apart.
"""
import collections
import json
import math
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).parent
G, NX, NY = 0.1, 1000, 750
OFF = 0.05                                                                       # as in router.cpp


def runs(polygon):
    """Grid points inside a polygon, as (line, first, last)."""
    polygon = [(x - OFF, y - OFF) for x, y in polygon]
    ys = [p[1] for p in polygon]
    edges = list(zip(polygon, polygon[1:] + polygon[:1], strict=True))
    for j in range(max(0, math.ceil(min(ys) / G)), min(NY - 1, int(max(ys) / G)) + 1):
        y = j * G + 1e-7
        x = sorted(a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) for a, b in edges if (a[1] > y) != (b[1] > y))
        for u, v in zip(x[::2], x[1::2], strict=True):
            if math.ceil(u / G) <= int(v / G):
                yield j, math.ceil(u / G), int(v / G)


def runs_cells(polygon):
    return ((i, j) for j, a, b in runs(polygon) for i in range(a, b + 1))


def box(p):
    return min(q[0] for q in p), min(q[1] for q in p), max(q[0] for q in p), max(q[1] for q in p)


def board(source, out, patch=""):
    c = json.loads(pathlib.Path(source).read_text())
    number = {name: k + 1 for k, name in enumerate(sorted({q[2] for q in c["pads"]} - {""}))}       # the same on every board: saved routes stay valid

    def net(name):
        return number.setdefault(name, len(number) + 1) if name else 0

    boxes, closed, copper, price, vias, pads = [], [], [], [], [], []
    for ref, _, name, on, hole, polygon in c["pads"]:
        bits = sum(1 << k for k in on)
        if name:
            boxes.append((net(name), bits, *box(polygon), int(hole)))
            for k in on:
                x, y = (sum(q) / len(polygon) for q in zip(*polygon, strict=True))
                i, j = round((x - OFF) / G), round((y - OFF) / G)
                inner = list(runs(polygon))
                if inner and not any(r[0] == j and r[1] <= i <= r[2] for r in inner):          # a ring: its middle is a hole
                    i, j = inner[len(inner) // 2][1], inner[len(inner) // 2][0]
                copper.append((net(name), k, j, i, i))
                copper += [(net(name), k, *r) for r in inner]
                if hole and k == 0:                                              # its barrel joins all layers
                    vias.append((net(name), i, j))
                if not name.startswith("unconnected-"):
                    pads.append((net(name), k, i, j))
        else:
            boxes.append((0, bits, *box(polygon), 2 if hole else 0))
    for name, k, width, x1, y1, x2, y2 in c["tracks"]:
        n = max(1, int(math.hypot(x2 - x1, y2 - y1) / 0.08))
        fast = re.search("_[PN]$", name)
        for m in range(n):
            a, b = (x1 + (x2 - x1) * m / n, y1 + (y2 - y1) * m / n), (x1 + (x2 - x1) * (m + 1) / n, y1 + (y2 - y1) * (m + 1) / n)
            boxes.append((net(name), 1 << k, min(a[0], b[0]) - width / 2, min(a[1], b[1]) - width / 2, max(a[0], b[0]) + width / 2, max(a[1], b[1]) + width / 2, 0))
            if fast and m % 3 == 0:                                              # keep away from the fast pairs where there is room
                price += [(k, j, int((a[0] - OFF) / G) - 4, int((a[0] - OFF) / G) + 5, 2.5) for j in range(max(0, int((a[1] - OFF) / G) - 4), min(NY - 1, int((a[1] - OFF) / G) + 5) + 1)]
        i, j = round((x1 - OFF) / G), round((y1 - OFF) / G)
        for m in range(4 * n + 1):
            u, v = round((x1 - OFF + (x2 - x1) * m / 4 / n) / G), round((y1 - OFF + (y2 - y1) * m / 4 / n) / G)
            copper.append((net(name), k, j, min(i, u), max(i, u)))               # step by step along the edges of the grid
            i, j = u, v
            copper.append((net(name), k, j, i, i))
    for name, x, y, size, _ in c["vias"]:
        boxes.append((net(name), 63, x - size / 2, y - size / 2, x + size / 2, y + size / 2, 1))
        vias.append((net(name), round((x - OFF) / G), round((y - OFF) / G)))
    for name, k, polygon in c["polygons"]:
        if name == "GND" and k in (0, 5) and not patch:                                        # the ground outside is refilled later, it cannot be relied on
            continue
        x1, y1, x2, y2 = box(polygon)
        if k in (0, 5) and not patch and not STRONG.match(name):                                # may be cut later: its pads get traces of their own
            continue
        for r in runs(polygon):
            copper.append((net(name), k, *r))
            price.append((k, *r, 2.2 if k in (2, 3) else 12))       # do not cut the supplies without need, least of all where they start
    for on, tracks, no_vias, polygon in c["keepouts"]:
        bits = sum(1 << k for k in on)
        for j, a, b in runs(polygon):
            closed.append((bits if tracks else 0, int(no_vias), a * G + OFF, j * G + OFF, b * G + OFF, j * G + OFF))
    for net_, ampere, way in json.loads((HERE / "planes.json").read_text())["ways"]:
        h = max(0.5, 0.3 * ampere) if net_ != "GND" else 0
        for x, y, k in way:
            price += [(k + 2, j, max(0, round((x - h) / G)), round((x + h) / G), 4) for j in range(max(0, round((y - h) / G)), min(NY - 1, round((y + h) / G)) + 1)]
    lines = ["%d %d" % (len(number) + 1, len(boxes)), *("%d %d %.3f %.3f %.3f %.3f %d" % b for b in boxes), str(len(closed)), *("%d %d %.2f %.2f %.2f %.2f" % q for q in closed),
             str(len(copper)), *("%d %d %d %d %d" % q for q in copper), str(len(vias)), *("%d %d %d" % q for q in vias),
             str(len(price)), *("%d %d %d %d %g" % q for q in price), str(len(pads)), *("%d %d %d %d" % q for q in pads)]
    pathlib.Path(out).write_text("\n".join(lines) + "\n")
    pathlib.Path(out + ".nets").write_text(json.dumps({v: k for k, v in number.items()}))


STRONG = re.compile(r"VIN$|\+5V_(SERVO|L|R)|BAT|PMID|VBUS$|.*_(SW|LX)$")
SUPPLY = re.compile(r"GND$|\+|VIN$|VBUS|PMID|BAT|CM5_3V3|SPK_|.*_(SW|LX)$|SERVO|CHG_BTST")


def away(p, a, b):
    """Distance of a point from a line."""
    u = max(0, min(1, ((p[0] - a[0]) * (b[0] - a[0]) + (p[1] - a[1]) * (b[1] - a[1])) / (math.dist(a, b) ** 2 or 1)))
    return math.hypot(p[0] - a[0] - u * (b[0] - a[0]), p[1] - a[1] - u * (b[1] - a[1]))


def widen(tracks, vias, copper):
    """Supply traces as wide as the room allows, up to 0.4 mm."""
    near = collections.defaultdict(list)

    def wall(net, layers, a, b, r):
        n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.5))
        for m in range(n):
            p, q = ([a[k] + (b[k] - a[k]) * u / n for k in (0, 1)] for u in (m, m + 1))
            for i in range(int(min(p[0], q[0]) - r - 0.5), int(max(p[0], q[0]) + r + 0.5) + 1):
                for j in range(int(min(p[1], q[1]) - r - 0.5), int(max(p[1], q[1]) + r + 0.5) + 1):
                    for k in layers:
                        near[k, i, j].append((net, *p, *q, r))

    for _, _, net, on, hole, polygon in copper["pads"]:
        x1, y1, x2, y2 = box(polygon)
        r = 0.1 if hole and not net else 0
        for a, b in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
            wall(net, on, a, b, r)
    for net, k, width, x1, y1, x2, y2 in copper["tracks"] + tracks:
        wall(net, (k,), (x1, y1), (x2, y2), width / 2)
    for v in copper["vias"] + vias:
        wall(v[0], range(6), v[1:3], v[1:3], v[3] / 2)

    for on, no_tracks, _, polygon in copper["keepouts"]:
        if no_tracks:
            for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=True):
                wall("-", on, a, b, 0)

    def room(net, k, x, y):
        d = min(x, y, 100 - x, 75 - y) - 0.3
        for other, x1, y1, x2, y2, r in near[k, int(x), int(y)]:
            if other != net:
                u = max(0, min(1, ((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / ((x2 - x1) ** 2 + (y2 - y1) ** 2 or 1)))
                d = min(d, math.hypot(x - x1 - u * (x2 - x1), y - y1 - u * (y2 - y1)) - r - 0.105)
        return d

    out = []
    for t in tracks:
        if not SUPPLY.match(t[0]):
            out.append(t)
            continue
        n = max(1, int(math.hypot(t[5] - t[3], t[6] - t[4]) / 0.1 + 0.5))        # piece by piece, a narrow spot does not thin the rest
        free = [min(0.2, max(0.05, room(t[0], t[1], t[3] + (t[5] - t[3]) * m / n, t[4] + (t[6] - t[4]) * m / n))) for m in range(n + 1)]
        size = [int(2 * min(a, b) * 20 + 1e-6) / 20 for a, b in zip(free, free[1:])]  # noqa: B905
        a = 0
        for b in range(1, n + 1):
            if b == n or size[b] != size[a]:
                out.append([t[0], t[1], max(0.1, size[a]), *(round(v, 4) for u in (a, b) for v in (t[3] + (t[5] - t[3]) * u / n, t[4] + (t[6] - t[4]) * u / n))])
                if size[a] > 0.1:                                                # the next one sees the new width
                    wall(t[0], (t[1],), out[-1][3:5], out[-1][5:7], size[a] / 2)
                a = b
    return out


def take(source, answer, copper, patch=""):
    name = json.loads(pathlib.Path(source + ".nets").read_text())
    r = {"tracks": [], "vias": []}
    for line in pathlib.Path(answer).read_text().split("\n"):
        q = line.split()
        if q and q[0] == "T":
            r["tracks"].append([name[q[1]], int(q[2]), 0.1, *map(float, q[3:])])
        elif q:
            r["vias"].append([name[q[1]], *map(float, q[2:]), 0.4])
    # two vias of one net too close to drill: one is enough, short pieces lead to it
    c = json.loads(pathlib.Path(copper).read_text())
    closed = [(set(on), set(runs_cells(polygon))) for on, tracks, _, polygon in c["keepouts"] if tracks]
    size, first = 0.44, []
    while True:                      # a piece must not enter a closed area: then the via at its start is the one that stays
        kept, more, vias, blocked = [v[:3] for v in c["vias"]], [], [], []
        for v in first + [v for v in r["vias"] if v not in first]:
            near = next((k for k in kept if k[0] == v[0] and math.hypot(k[1] - v[1], k[2] - v[2]) < size), None)
            if near is None:
                kept.append(v[:3]), vias.append(v)
            elif near[1:] != v[1:3]:
                for layer in sorted({t[1] for t in r["tracks"] if t[0] == v[0] and away(v[1:3], t[3:5], t[5:7]) < 0.05}):
                    more.append([v[0], layer, 0.1, v[1], v[2], near[1], near[2]])
                    line = {(round((v[1] + (near[1] - v[1]) * k / 9 - OFF) / G), round((v[2] + (near[2] - v[2]) * k / 9 - OFF) / G)) for k in range(10)}
                    if any(layer in on and line & cells for on, cells in closed):
                        blocked.append(v)
        if not blocked or all(v in first for v in blocked):
            break
        first = [v for v in blocked if v not in first] + first
    r["tracks"] += more
    r["vias"] = vias
    if patch:
        old = json.loads((HERE / "routes.json").read_text())
        r = {k: old[k] + r[k] for k in r}
    (HERE / "routes.json").write_text(json.dumps(r, separators=(",", ":")))
    print(len(r["tracks"]), "traces", len(r["vias"]), "vias")


def wide(copper):
    r = json.loads((HERE / "routes.json").read_text())
    r["tracks"] = widen(r["tracks"], r["vias"], json.loads(pathlib.Path(copper).read_text()))
    (HERE / "routes.json").write_text(json.dumps(r, separators=(",", ":")))
    print(len(r["tracks"]), "traces after widening the supplies")


if __name__ == "__main__":
    {"board": board, "take": take, "wide": wide}[sys.argv[1]](*sys.argv[2:])
