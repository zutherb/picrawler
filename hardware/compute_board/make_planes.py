"""Wide paths for the big currents on the two inner power layers -> planes.json

    python make_planes.py PADS_JSON COPPER_JSON          (COPPER_JSON: of the board with the fast pairs, before the areas)

Every demand (from, to, ampere) gets a corridor about one millimetre wide per ampere. Corridors of different nets may
overlap at first and get dearer every round until each has its own room; what is left over goes to the nearest net.
"""
import collections
import heapq
import json
import math
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).parent
G, W, H = 0.5, 100, 75
NX, NY = int(W / G) + 1, int(H / G) + 1
CHANGE = 6                                                                      # cost of changing the layer, in mm


def demands(pads):
    by = collections.defaultdict(list)
    for p in pads:
        by[p[0]].append(p)

    def spot(ref, net, number=None):
        q = [p for p in by[ref] if p[2] == net and (number is None or p[1] == number)]
        assert q, (ref, net)
        return sum(p[3] for p in q) / len(q), sum(p[4] for p in q) / len(q)

    out = []
    for net, ref, sinks in (("VIN", "Q1", {"U4": 7, "U3": 4, "U5": 2.5, "U1": 3, "U7": 1.5}),
                            ("+5V_SERVO", "L3", {"U20": 4, "U21": 4, "U22": 4, "U23": 4}),
                            ("+5V_PI", "L2", {"U25": 5, "U27": 2.5}), ("+5V_EXT", "U27", {"U14": 2, "U12": 1.5, "J49": 1.5}),
                            ("+3V3", "L4", {"J54": 3, "J53": 3, "U17": 2}), ("VBUS", "J2", {"U1": 3}), ("+1V0", "L5", {"U17": 2}),
                            ("VBUS_OUT", "U14", {"J51": 1.5, "J52": 1.5}),
                            ("+5V_LR", "U20", {"J11": 3}), ("+5V_LF", "U21", {"J14": 3}), ("+5V_RR", "U22", {"J17": 3}), ("+5V_RF", "U23", {"J20": 3})):
        for sink, ampere in sinks.items():
            out.append((net, spot(ref, net), spot(sink, net), ampere))
    for p in pads:
        if p[2] == "+3V3" and re.match(r"J\d", p[0]) and p[0] not in ("J53", "J54"):
            out.append(("+3V3", spot("L4", "+3V3"), (p[3], p[4]), 1.5))
    return out


def disc(r):
    n = int(r / G) + 1
    return [(i, j) for i in range(-n, n + 1) for j in range(-n, n + 1) if math.hypot(i, j) * G <= r + 1e-6]


def room(copper):
    """How many vias fit around every cell: a wide path can change the layer only there."""
    near = collections.defaultdict(list)

    def wall(x1, y1, x2, y2, r):
        for i in range(int(min(x1, x2) - r - 1), int(max(x1, x2) + r + 1) + 1):
            for j in range(int(min(y1, y2) - r - 1), int(max(y1, y2) + r + 1) + 1):
                near[i, j].append((x1, y1, x2, y2, r))

    boxes = collections.defaultdict(list)
    for p in copper["pads"]:
        x, y = [q[0] for q in p[5]], [q[1] for q in p[5]]
        box = min(x), min(y), max(x), max(y)
        for i in range(int(box[0] - 1), int(box[2] + 1) + 1):
            for j in range(int(box[1] - 1), int(box[3] + 1) + 1):
                boxes[i, j].append(box)
    for t in copper["tracks"]:
        wall(*t[3:7], t[2] / 2)
    for v in copper["vias"]:
        wall(v[1], v[2], v[1], v[2], v[3] / 2)

    def free(x, y):
        for a, b, c, d in boxes[int(x), int(y)]:
            if math.hypot(max(a - x, 0, x - c), max(b - y, 0, y - d)) < 0.34:
                return False
        for a, b, c, d, r in near[int(x), int(y)]:
            u = max(0, min(1, ((x - a) * (c - a) + (y - b) * (d - b)) / ((c - a) ** 2 + (d - b) ** 2 or 1)))
            if math.hypot(x - a - u * (c - a), y - b - u * (d - b)) < 0.34 + r:
                return False
        return True

    spots = {(i, j) for i in range(2, NX - 2) for j in range(2, NY - 2) if free(i * G, j * G)}
    return {(i, j): sum((i + a, j + b) in spots for a, b in disc(1.3)) for i in range(NX) for j in range(NY)}


def main(pads, copper):
    want = demands(pads)
    fits = room(copper)
    walls = [set(), set()]
    for p in pads:                                                              # holes of other parts: the copper flows around them
        if p[10]:
            for i in range(math.ceil((p[5] - 0.2) / G), int((p[7] + 0.2) / G) + 1):
                for j in range(math.ceil((p[6] - 0.2) / G), int((p[8] + 0.2) / G) + 1):
                    walls[0].add((i, j, p[2])), walls[1].add((i, j, p[2]))
    holes = {(i, j): n for i, j, n in walls[0]}
    use = [collections.defaultdict(collections.Counter) for _ in range(2)]      # cell -> net -> how often
    history = [collections.Counter(), collections.Counter()]
    path, press = {}, 0.5

    def cells(way, r):
        q = {(i + a, j + b, k) for i, j, k in way for a, b in disc(r)}
        for u, v in zip(way, way[1:]):  # noqa: B905
            if u[2] != v[2]:                                                    # here both layers are needed, with room for the vias
                q |= {(u[0] + a, u[1] + b, k) for a, b in disc(1.5) for k in (0, 1)}
        return {(i, j, k) for i, j, k in q if 0 < i < NX - 1 and 0 < j < NY - 1}

    def search(net, a, b, r, ampere):
        # cost of standing on a cell with a corridor of this width: how much of it others use
        ring = [(x, y) for x, y in disc(r) if (x + y) % 2 == 0]
        cache = {}

        def dear(i, j, k):
            v = cache.get((i, j, k))
            if v is None:
                v = 0
                for x, y in ring:
                    c = (i + x, j + y)
                    u = use[k].get(c)
                    if u:
                        v += press * sum(n != net for n in u)
                    v += history[k].get(c, 0)
                    if holes.get(c, net) != net:
                        v += 0.7
                own = use[k].get((i, j))
                v = 1 + 8 * v / len(ring) - (0.5 if own and net in own else 0)
                cache[i, j, k] = v
            return v

        s, t = ((round(q[0] / G), round(q[1] / G)) for q in (a, b))
        best, back, heap = {}, {}, []
        for k in (0, 1):
            best[(*s, k)] = 0
            heapq.heappush(heap, (0, (*s, k)))
        while heap:
            f, u = heapq.heappop(heap)
            i, j, k = u
            if (i, j) == t:
                break
            if f > best[u] + 0.5 * G * math.hypot(i - t[0], j - t[1]) + 1e-6:
                continue
            for x in (-1, 0, 1):
                for y in (-1, 0, 1):
                    v = (i + x, j + y, k) if x or y else (i, j, 1 - k)
                    if not (1 < v[0] < NX - 2 and 1 < v[1] < NY - 2):
                        continue
                    if not (x or y) and fits[i, j] < max(4, 2 * ampere):
                        continue
                    c = best[u] + (G * math.hypot(x, y) * dear(*v) if x or y else CHANGE)
                    if c < best.get(v, 1e9) - 1e-9:
                        best[v], back[v] = c, u
                        heapq.heappush(heap, (c + 0.5 * G * math.hypot(v[0] - t[0], v[1] - t[1]), v))
        way = [u]
        while way[-1] in back:
            way.append(back[way[-1]])
        return way[::-1]

    def book(n, sign):
        net, _, _, ampere = want[n]
        for i, j, k in cells(path[n], max(0.75, ampere / 2)):
            use[k][i, j][net] += sign
            if not use[k][i, j][net]:
                del use[k][i, j][net]

    for turn in range(18):
        for n, (net, a, b, ampere) in enumerate(want):
            if n in path:
                book(n, -1)
            path[n] = search(net, a, b, max(0.75, ampere / 2), ampere)
            book(n, 1)
        clash = [[c for c, u in use[k].items() if len(u) > 1] for k in (0, 1)]
        for k in (0, 1):
            for c in clash[k]:
                history[k][c] += 0.3
        print("round %d: %d cells wanted twice" % (turn + 1, sum(map(len, clash))), flush=True)
        if not any(clash):
            break
        press *= 1.6

    owner = [{}, {}]
    for k in (0, 1):
        heap = []
        for n in range(len(want)):                                              # the middle of a corridor wins over its border
            net, _, _, ampere = want[n]
            turns = {u[:2] for u, v in zip(path[n], path[n][1:]) if u[2] != v[2]}  # noqa: B905
            for i, j, kk in path[n]:
                if kk == k:
                    heapq.heappush(heap, (-max(ampere / 2, 1.5 if (i, j) in turns else 0), i, j, net))
        while heap:
            d, i, j, net = heapq.heappop(heap)
            if (i, j) in owner[k]:
                continue
            owner[k][i, j] = net
            for x, y in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if 0 < i + x < NX - 1 and 0 < j + y < NY - 1 and (i + x, j + y) not in owner[k]:
                    heapq.heappush(heap, (d + G, i + x, j + y, net))
    planes, changes = [], []
    for k in (0, 1):
        for net in sorted(set(owner[k].values())):
            rows = collections.defaultdict(list)
            for (i, j), n in owner[k].items():
                if n == net:
                    rows[j].append(i)
            runs = []
            for j, line in sorted(rows.items()):
                line.sort()
                a = line[0]
                for p, q in zip(line, line[1:] + [None]):  # noqa: B905
                    if q != p + 1:
                        runs.append([a, j, p])
                        a = q
            planes.append([net, k, runs])
    for n, way in path.items():
        for u, v in zip(way, way[1:]):  # noqa: B905
            if u[2] != v[2]:
                changes.append([want[n][0], u[0] * G, u[1] * G, want[n][3]])
    ways = [[want[n][0], want[n][3], [[i * G, j * G, k] for i, j, k in way]] for n, way in path.items()]
    (HERE / "planes.json").write_text(json.dumps({"grid": G, "planes": planes, "changes": changes, "ways": ways}, separators=(",", ":")))
    print("%d areas, %d changes of layer" % (len(planes), len(changes)))
    for net, _, _ in sorted({(w[0], 0, 0) for w in want}):
        print("  %-10s" % net, [("%.0f A" % w[1], "%.0f mm" % (len(w[2]) * G), "L%s" % "".join(sorted({str(3 + c[2]) for c in w[2]}))) for w in ways if w[0] == net and w[1] != 1.5])


if __name__ == "__main__":
    main(*(json.loads(pathlib.Path(a).read_text()) for a in sys.argv[1:3]))
