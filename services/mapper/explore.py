"""Where to go next to map a room: frontier exploration on the mapper's grid.

A frontier is free floor next to unknown floor. From the crawler's cell a
breadth-first search runs over free cells that keep robot_cm away from
anything occupied; the nearest reachable frontier cluster (at least
min_cells) is the goal. The crawler is sent to a waypoint on that path: the
farthest path cell it can walk to in a straight line, at most waypoint_cm
away, as bearing (left positive, relative to its heading) and distance.
No reachable frontier left inside bound_cm around where exploring started:
the room is done.

Pure Python; a 8 x 8 m area at 5 cm cells is 25,600 cells, searched once a
second while exploring.
"""
import collections
import math

SHOW = 0.6                    # logic.SHOW: |score| above this is free / occupied


def _bearing(dx, dy, heading):
    target = math.degrees(math.atan2(-dx, dy))            # heading 0 = +y, left positive
    return (target - heading + 180.0) % 360.0 - 180.0


def plan(cells, cell_cm, pose, origin, bound_cm=400.0, robot_cm=15.0, min_cells=3, waypoint_cm=60.0):
    """{"status": "target", "bearing_deg", "distance_cm", "path_cm", "frontiers", "free_m2"}
    or {"status": "done", "frontiers": 0, "free_m2"}. pose (x, y, heading), origin (x, y), cm."""
    def key(x, y):
        return int(math.floor(x / cell_cm)), int(math.floor(y / cell_cm))

    ox, oy = key(*origin)
    reach = int(math.ceil(bound_cm / cell_cm))
    inflate = int(math.ceil(robot_cm / cell_cm))

    def inside(c):
        return abs(c[0] - ox) <= reach and abs(c[1] - oy) <= reach

    free = {c for c, v in cells.items() if v < -SHOW and inside(c)}
    blocked = set()
    for (i, j), v in cells.items():
        if v > SHOW:
            for di in range(-inflate, inflate + 1):
                for dj in range(-inflate, inflate + 1):
                    blocked.add((i + di, j + dj))
    start = key(pose[0], pose[1])
    # the crawler stands on its own cells, drawn or not
    standing = {(start[0] + di, start[1] + dj) for di in range(-inflate, inflate + 1)
                for dj in range(-inflate, inflate + 1)}
    walkable = (free - blocked) | standing
    free_m2 = round(len(free) * cell_cm * cell_cm / 10000.0, 2)

    def unknown(c):
        v = cells.get(c)
        return (v is None or abs(v) <= SHOW) and inside(c) and c not in standing

    dist, parent = {start: 0.0}, {start: None}
    queue = collections.deque([start])
    frontier = set()
    while queue:
        c = queue.popleft()
        if c in free and any(unknown((c[0] + a, c[1] + b)) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))):
            frontier.add(c)
        for a in (-1, 0, 1):
            for b in (-1, 0, 1):
                n = (c[0] + a, c[1] + b)
                if (a or b) and n in walkable and n not in dist:
                    dist[n] = dist[c] + (1.4142 if a and b else 1.0)
                    parent[n] = c
                    queue.append(n)

    clusters, seen = [], set()
    for c in frontier:
        if c in seen:
            continue
        group, todo = [], [c]
        seen.add(c)
        while todo:
            g = todo.pop()
            group.append(g)
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    n = (g[0] + a, g[1] + b)
                    if n in frontier and n not in seen:
                        seen.add(n)
                        todo.append(n)
        if len(group) >= min_cells:
            clusters.append(group)
    if not clusters:
        return {"status": "done", "frontiers": 0, "free_m2": free_m2}

    goal = min((min(group, key=lambda g: dist[g]) for group in clusters), key=lambda g: dist[g])
    path = []
    c = goal
    while c is not None:
        path.append(c)
        c = parent[c]
    path.reverse()                                        # start ... goal

    def straight(a, b):
        steps = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
        return all((round(a[0] + (b[0] - a[0]) * k / steps), round(a[1] + (b[1] - a[1]) * k / steps)) in walkable
                   for k in range(1, steps + 1)) if steps else True

    waypoint = path[min(1, len(path) - 1)]
    for c in path[1:]:
        if math.hypot(c[0] - start[0], c[1] - start[1]) * cell_cm > waypoint_cm or not straight(start, c):
            break
        waypoint = c
    wx, wy = (waypoint[0] + 0.5) * cell_cm, (waypoint[1] + 0.5) * cell_cm
    dx, dy = wx - pose[0], wy - pose[1]
    return {"status": "target", "bearing_deg": round(_bearing(dx, dy, pose[2]), 1),
            "distance_cm": round(math.hypot(dx, dy), 1), "path_cm": round(dist[goal] * cell_cm, 1),
            "frontiers": len(clusters), "free_m2": free_m2}
