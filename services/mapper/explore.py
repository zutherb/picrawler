"""Where to go next on the mapper's grid: frontier exploration and routes.

plan(): a frontier is free floor next to unknown floor. From the crawler's
cell a shortest-path search (Dijkstra) runs over free cells that keep robot_cm away
from anything occupied; the nearest reachable frontier cluster (at least
min_cells) is the goal. No reachable frontier left inside bound_cm around
where exploring started: the room is done.

route(): the same search toward a point (a named room): the goal is the
reachable cell nearest to it; within arrive_cm the crawler has arrived.
Only known free floor is walked, so a room is reached the way it was mapped.

Both send the crawler to a waypoint on the path: the farthest path cell it
can walk to in a straight line, at most waypoint_cm away, as bearing (left
positive, relative to its heading) and distance.

segment(): the known free floor split into rooms at narrow passages. Each
free cell's clearance (distance to the nearest cell that is not free) is
computed; cells with more clearance than half a door are room cores, their
connected parts are the rooms, and the remaining free cells (doorways, edges)
go to the nearest core. A door 80 cm wide has 40 cm clearance in its middle,
a room more: two rooms joined by a door come out as two.

Pure Python; a 8 x 8 m area at 5 cm cells is 25,600 cells, searched once a
second while exploring.
"""
import collections
import heapq
import math

SHOW = 0.6                    # logic.SHOW: |score| above this is free / occupied
NEIGHBOURS = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]


def _bearing(dx, dy, heading):
    target = math.degrees(math.atan2(-dx, dy))            # heading 0 = +y, left positive
    return (target - heading + 180.0) % 360.0 - 180.0


class _Search:
    """Walkable cells around the crawler and the shortest paths over them."""

    def __init__(self, cells, cell_cm, pose, robot_cm, inside=None):
        self.cell_cm = cell_cm
        self.pose = pose
        inside = inside or (lambda c: True)
        inflate = int(math.ceil(robot_cm / cell_cm))
        self.free = {c for c, v in cells.items() if v < -SHOW and inside(c)}
        blocked = set()
        for (i, j), v in cells.items():
            if v > SHOW:
                for di in range(-inflate, inflate + 1):
                    for dj in range(-inflate, inflate + 1):
                        blocked.add((i + di, j + dj))
        self.start = self.key(pose[0], pose[1])
        # the crawler stands on its own cells, drawn or not
        self.standing = {(self.start[0] + di, self.start[1] + dj) for di in range(-inflate, inflate + 1)
                         for dj in range(-inflate, inflate + 1)}
        self.walkable = (self.free - blocked) | self.standing
        self.dist, self.parent = {self.start: 0.0}, {self.start: None}
        heap = [(0.0, self.start)]
        while heap:
            d, c = heapq.heappop(heap)
            if d > self.dist[c]:
                continue                                   # a shorter way came first
            for a, b in NEIGHBOURS:
                n = (c[0] + a, c[1] + b)
                nd = d + (1.4142 if a and b else 1.0)
                if n in self.walkable and nd < self.dist.get(n, math.inf):
                    self.dist[n], self.parent[n] = nd, c
                    heapq.heappush(heap, (nd, n))

    def key(self, x, y):
        return int(math.floor(x / self.cell_cm)), int(math.floor(y / self.cell_cm))

    def free_m2(self):
        return round(len(self.free) * self.cell_cm * self.cell_cm / 10000.0, 2)

    def path_to(self, goal):
        path, c = [], goal
        while c is not None:
            path.append(c)
            c = self.parent[c]
        return path[::-1]                                  # start ... goal

    def straight(self, a, b):
        steps = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
        return all((round(a[0] + (b[0] - a[0]) * k / steps), round(a[1] + (b[1] - a[1]) * k / steps))
                   in self.walkable for k in range(1, steps + 1)) if steps else True

    def waypoint(self, goal, waypoint_cm):
        """{"bearing_deg", "distance_cm", "path_cm"} toward the farthest straight-line cell on the path."""
        path = self.path_to(goal)
        start = self.start
        waypoint = path[min(1, len(path) - 1)]
        for c in path[1:]:
            far = math.hypot(c[0] - start[0], c[1] - start[1]) * self.cell_cm > waypoint_cm
            if far or not self.straight(start, c):
                break
            waypoint = c
        wx, wy = (waypoint[0] + 0.5) * self.cell_cm, (waypoint[1] + 0.5) * self.cell_cm
        dx, dy = wx - self.pose[0], wy - self.pose[1]
        return {"bearing_deg": round(_bearing(dx, dy, self.pose[2]), 1), "distance_cm": round(math.hypot(dx, dy), 1),
                "path_cm": round(self.dist[goal] * self.cell_cm, 1)}


def plan(cells, cell_cm, pose, origin, bound_cm=400.0, robot_cm=15.0, min_cells=3, waypoint_cm=60.0):
    """{"status": "target", "bearing_deg", "distance_cm", "path_cm", "frontiers", "free_m2"}
    or {"status": "done", "frontiers": 0, "free_m2"}. pose (x, y, heading), origin (x, y), cm."""
    ox, oy = int(math.floor(origin[0] / cell_cm)), int(math.floor(origin[1] / cell_cm))
    reach = int(math.ceil(bound_cm / cell_cm))

    def inside(c):
        return abs(c[0] - ox) <= reach and abs(c[1] - oy) <= reach

    s = _Search(cells, cell_cm, pose, robot_cm, inside)

    def unknown(c):
        v = cells.get(c)
        return (v is None or abs(v) <= SHOW) and inside(c) and c not in s.standing

    frontier = {c for c in s.dist if c in s.free
                and any(unknown((c[0] + a, c[1] + b)) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)))}
    clusters, seen = [], set()
    for c in frontier:
        if c in seen:
            continue
        group, todo = [], [c]
        seen.add(c)
        while todo:
            g = todo.pop()
            group.append(g)
            for a, b in NEIGHBOURS:
                n = (g[0] + a, g[1] + b)
                if n in frontier and n not in seen:
                    seen.add(n)
                    todo.append(n)
        if len(group) >= min_cells:
            clusters.append(group)
    if not clusters:
        return {"status": "done", "frontiers": 0, "free_m2": s.free_m2()}
    goal = min((min(group, key=lambda g: s.dist[g]) for group in clusters), key=lambda g: s.dist[g])
    return dict(s.waypoint(goal, waypoint_cm), status="target", frontiers=len(clusters), free_m2=s.free_m2())


def route(cells, cell_cm, pose, goal, robot_cm=15.0, waypoint_cm=60.0, arrive_cm=30.0, reach_cm=None):
    """Toward goal (x, y) over known free floor:
    {"status": "target", "bearing_deg", "distance_cm", "path_cm", "remaining_cm"},
    {"status": "arrived", "remaining_cm"} or {"status": "no_path", "remaining_cm"}.
    reach_cm (default 2 x arrive_cm): the walkable cell nearest the goal must be
    this close to it (inside the room), else there is no known way."""
    remaining = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
    if remaining <= arrive_cm:
        return {"status": "arrived", "remaining_cm": round(remaining, 1)}
    s = _Search(cells, cell_cm, pose, robot_cm)
    gx, gy = goal[0] / cell_cm - 0.5, goal[1] / cell_cm - 0.5
    best = min(s.dist, key=lambda c: (math.hypot(c[0] - gx, c[1] - gy), s.dist[c]))
    reach = 2 * arrive_cm if reach_cm is None else reach_cm
    if math.hypot(best[0] - gx, best[1] - gy) * cell_cm > reach:
        return {"status": "no_path", "remaining_cm": round(remaining, 1)}
    if best in s.standing:                                 # as close as the known floor allows
        return {"status": "arrived", "remaining_cm": round(remaining, 1)}
    return dict(s.waypoint(best, waypoint_cm), status="target", remaining_cm=round(remaining, 1))


def segment(cells, cell_cm, door_cm=90.0, min_m2=1.0, inside=None):
    """Rooms of the free floor: [{"x_cm", "y_cm", "m2", "cells"}], largest first.
    (x_cm, y_cm) is a free cell of the room near its middle. Parts smaller
    than min_m2 are dropped (nooks under furniture)."""
    inside = inside or (lambda c: True)
    free = {c for c, v in cells.items() if v < -SHOW and inside(c)}
    if not free:
        return []
    # clearance in cells: Dijkstra from every free cell that touches a non-free one
    clearance, heap = {}, []
    for c in free:
        if any((c[0] + a, c[1] + b) not in free for a, b in NEIGHBOURS):
            clearance[c] = 0.5
            heap.append((0.5, c))
    heapq.heapify(heap)
    while heap:
        d, c = heapq.heappop(heap)
        if d > clearance.get(c, math.inf):
            continue
        for a, b in NEIGHBOURS:
            n = (c[0] + a, c[1] + b)
            nd = d + (1.4142 if a and b else 1.0)
            if n in free and nd < clearance.get(n, math.inf):
                clearance[n] = nd
                heapq.heappush(heap, (nd, n))
    core = {c for c in free if clearance.get(c, 0.0) * cell_cm > door_cm / 2.0}
    label, sizes = {}, []
    for c in core:
        if c in label:
            continue
        k = len(sizes)
        label[c], queue, count = k, collections.deque([c]), 0
        while queue:
            x = queue.popleft()
            count += 1
            for a, b in NEIGHBOURS:
                n = (x[0] + a, x[1] + b)
                if n in core and n not in label:
                    label[n] = k
                    queue.append(n)
        sizes.append(count)
    # the rest of the free floor goes to the nearest core (breadth-first from all cores at once)
    queue = collections.deque(label)
    while queue:
        x = queue.popleft()
        for a, b in NEIGHBOURS:
            n = (x[0] + a, x[1] + b)
            if n in free and n not in label:
                label[n] = label[x]
                queue.append(n)
    parts = collections.defaultdict(list)
    for c, k in label.items():
        parts[k].append(c)
    rooms = []
    for k, members in parts.items():
        m2 = len(members) * cell_cm * cell_cm / 10000.0
        if m2 < min_m2:
            continue
        mx = sum(i for i, _ in members) / len(members)
        my = sum(j for _, j in members) / len(members)
        # the middle of an L-shaped room may be outside it: the roomiest cell near the middle
        best = max(members, key=lambda c: (min(clearance.get(c, 0.0), 6.0), -math.hypot(c[0] - mx, c[1] - my)))
        rooms.append({"x_cm": round((best[0] + 0.5) * cell_cm, 1), "y_cm": round((best[1] + 0.5) * cell_cm, 1),
                      "m2": round(m2, 2), "cells": set(members)})
    return sorted(rooms, key=lambda r: -r["m2"])
