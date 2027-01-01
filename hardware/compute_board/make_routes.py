"""copper.json (make_board.py copper) -> board.txt for router.cpp, and its answer -> routes.json

    python3 make_routes.py board COPPER_JSON BOARD_TXT
    python3 make_routes.py take BOARD_TXT ROUTES_TXT COPPER_JSON
    python3 make_routes.py mend COPPER_JSON          after a small change of the board (COPPER_JSON: placed, with areas, without routes): takes out of
                                                     routes.json what is in the way now and what led there; then "board" and "take" with "patch"
    python3 make_routes.py start BOARD_TXT OUT       routes.json for router.cpp's ROUTES=OUT: it goes on from there and may move everything ("board" and "take" without "patch")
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


STRONG = re.compile(r"VIN$|\+3V3_RAW$|\+5V_CM5$|\+5V_(SERVO|L|R)|BAT(?!I)|PMID|VBUS$|.*_(SW|LX)$")
SUPPLY = re.compile(r"GND$|\+|VIN$|VIN_MCU$|VBUS|PMID|BAT(?!I)|CM5_3V3|SPK_|.*_(SW|LX)$|SERVO|CHG_BTST")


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


def gap(a, b, c, d):
    """Distance of two lines."""
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    if side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0:
        return 0.0
    return min(away(a, c, d), away(b, c, d), away(c, a, b), away(d, a, b))


def crossings(p, edges):
    return sum((a[1] > p[1]) != (b[1] > p[1]) and p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) for a, b in edges)


def within(p, polygon):
    return crossings(p, zip(polygon, polygon[1:] + polygon[:1], strict=True)) % 2 == 1


def mend(copper, *free):
    """Removes routes that collide with the board as it is now, then every end that leads nowhere any more. FREE: "x1,y1,x2,y2",
    also takes out the signals in this rectangle, so that router.cpp can lay them anew together with the others."""
    free = [tuple(map(float, q.split(","))) for q in free]
    c, r = json.loads(pathlib.Path(copper).read_text()), json.loads((HERE / "routes.json").read_text())
    things = collections.defaultdict(list)                                       # layer, mm, mm -> net, polygon or line, half width, keep-out?

    def put(layers, box_, thing):
        for i in range(int(box_[0] - 0.7), int(box_[2] + 0.7) + 1):
            for j in range(int(box_[1] - 0.7), int(box_[3] + 0.7) + 1):
                for k in layers:
                    things[k, i, j].append(thing)

    for ref, number, net, on, hole, q in c["pads"]:
        put(range(6) if hole else on, box(q), (net or "-" + ref + number, q, 0.08 if hole and not net else 0.0, ""))
    for net, k, width, *q in c["tracks"]:
        put((k,), box([q[:2], q[2:]]), (net, [q[:2], q[2:]], width / 2, ""))
    for net, x, y, size, _ in c["vias"]:
        put(range(6), (x, y, x, y), (net, [[x, y], [x, y]], size / 2, "via"))
    for on, tracks, vias, q in c["keepouts"]:
        put(on, box(q), ("", q, 0.0, "tracks" * tracks + "vias" * vias))
    boxes, known, areas = {}, {}, collections.defaultdict(list)
    for net, k, q in c["polygons"]:
        rows = collections.defaultdict(list)                                     # its edges, by the millimetres they pass: the ground has thousands
        for a, b in zip(q, q[1:] + q[:1], strict=True):
            for j in range(int(min(a[1], b[1])), int(max(a[1], b[1])) + 1):
                rows[j].append((a, b))
        areas[net, k].append((box(q), rows))

    def far(a, b, q, need):
        x1, y1, x2, y2 = boxes.get(id(q)) or boxes.setdefault(id(q), box(q))
        if max(x1 - max(a[0], b[0]), min(a[0], b[0]) - x2, y1 - max(a[1], b[1]), min(a[1], b[1]) - y2) > need:
            return 9.0
        if len(q) > 2 and (within(a, q) or within(b, q)):
            return 0.0
        return min(gap(a, b, u, v) for u, v in zip(q, q[1:] + q[:1], strict=True))

    def clash(net, k, a, b, half, via):
        for i, j in {(int(a[0] + (b[0] - a[0]) * m / 8), int(a[1] + (b[1] - a[1]) * m / 8)) for m in range(9)}:
            for other, q, w, kind in things[k, i, j]:
                need = half + w + (0.0 if kind and kind != "via" else 0.098)
                if kind == "via" and via:                                        # hole to hole, also in the same net
                    if 1e-3 < math.dist(a, q[0]) < 0.44:
                        return True
                if other == net or kind not in ("", "via") and ("vias" if via else "tracks") not in kind:
                    continue
                if far(a, b, q, need) < need - 1e-4:
                    return True
        return False

    def inside(net, *points):
        return not SUPPLY.match(net) and any(x1 < x < x2 and y1 < y < y2 for x1, y1, x2, y2 in free for x, y in points)

    tracks = [t for t in r["tracks"] if not inside(t[0], t[3:5], t[5:7]) and not clash(t[0], t[1], t[3:5], t[5:7], t[2] / 2, False)]
    vias = [v for v in r["vias"] if not inside(v[0], v[1:3]) and not any(clash(v[0], k, v[1:3], v[1:3], v[3] / 2, True) for k in range(6))]
    print("in the way: %d traces, %d vias" % (len(r["tracks"]) - len(tracks), len(r["vias"]) - len(vias)))

    while True:                                                                  # ends that touch nothing
        ends = collections.defaultdict(list)
        for n, t in enumerate(tracks):
            for i in range(int(min(t[3], t[5]) - 0.3), int(max(t[3], t[5]) + 0.3) + 1):
                for j in range(int(min(t[4], t[6]) - 0.3), int(max(t[4], t[6]) + 0.3) + 1):
                    ends[t[0], t[1], i, j].append((n, t))
        holes = collections.defaultdict(list)
        for v in vias:
            holes[v[0], int(v[1]), int(v[2])].append(v)

        def fixed(net, k, p):
            spot = net, k, *p
            if spot not in known:
                known[spot] = reaches(net, k, p)
            return known[spot]

        def reaches(net, k, p):
            return (any(other == net and not (kind and kind != "via") and far(p, p, q, w + 0.03) < w + 0.03 for other, q, w, kind in things[k, int(p[0]), int(p[1])])
                    or any(b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3] and crossings(p, rows[int(p[1])]) % 2 for b, rows in areas[net, k]))

        def held(net, k, p, me, ends=ends, holes=holes):
            return (fixed(net, k, p) or any(m != me and away(p, t[3:5], t[5:7]) < t[2] / 2 + 0.02 for m, t in ends[net, k, int(p[0]), int(p[1])])
                    or any(math.dist(p, v[1:3]) < v[3] / 2 for i in (-1, 0, 1) for j in (-1, 0, 1) for v in holes[net, int(p[0]) + i, int(p[1]) + j]))

        kept = [t for n, t in enumerate(tracks) if held(t[0], t[1], t[3:5], n) and held(t[0], t[1], t[5:7], n)]
        good = [v for v in vias if sum(fixed(v[0], k, v[1:3]) or any(away(v[1:3], t[3:5], t[5:7]) < v[3] / 2 for _, t in ends[v[0], k, int(v[1]), int(v[2])]) for k in range(6)) > 1]
        if len(kept) == len(tracks) and len(good) == len(vias):
            break
        tracks, vias = kept, good
    print("left: %d of %d traces, %d of %d vias; nets to finish: %s" % (len(tracks), len(r["tracks"]), len(vias), len(r["vias"]), " ".join(sorted(k for k, n in collections.Counter(q[0] for q in r["tracks"] + r["vias"]).items() if n > sum(q[0] == k for q in tracks + vias)))))
    (HERE / "routes.json").write_text(json.dumps({"tracks": tracks, "vias": vias}, separators=(",", ":")))


def start(source, out):
    number = {v: k for k, v in json.loads(pathlib.Path(source + ".nets").read_text()).items()}
    r = json.loads((HERE / "routes.json").read_text())
    lines = ["T %s %d %g %g %g %g" % (number[t[0]], t[1], *t[3:]) for t in r["tracks"]] + ["V %s %g %g" % (number[v[0]], *v[1:3]) for v in r["vias"]]
    pathlib.Path(out).write_text("\n".join(lines) + "\n")


def wide(copper):
    r = json.loads((HERE / "routes.json").read_text())
    r["tracks"] = widen(r["tracks"], r["vias"], json.loads(pathlib.Path(copper).read_text()))
    (HERE / "routes.json").write_text(json.dumps(r, separators=(",", ":")))
    print(len(r["tracks"]), "traces after widening the supplies")


if __name__ == "__main__":
    {"board": board, "take": take, "mend": mend, "start": start, "wide": wide}[sys.argv[1]](*sys.argv[2:])
