"""Room exploration: frontier planning (mapper), the mission (agent), objects in the map."""
import unittest

from services.agent.missions import ExploreHomeMission, ExploreRoomMission, GoToRoomMission, MissionStatus
from services.mapper.explore import plan, route, segment
from services.mapper.logic import WorldMapper
from tests.test_agent import Sim


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def room(width=20, depth=20, known_rows=None, wall_gap=None):
    """Cells of a walled box (5 cm cells): free inside up to known_rows, unknown beyond."""
    cells = {}
    known_rows = depth if known_rows is None else known_rows
    for i in range(-1, width + 1):
        for j in range(-1, depth + 1):
            wall = i in (-1, width) or j in (-1, depth)
            if wall and not (wall_gap and j == depth and i in wall_gap):
                if j < known_rows or j == -1 or known_rows >= depth:
                    cells[(i, j)] = 2.0
            elif not wall and j < known_rows:
                cells[(i, j)] = -2.0
    return cells


class PlanTest(unittest.TestCase):

    def test_points_at_the_unknown_part(self):
        cells = room(known_rows=8)                         # the far part of the room is unknown
        p = plan(cells, 5.0, (50.0, 10.0, 0.0), (50.0, 10.0), robot_cm=5.0)
        self.assertEqual(p["status"], "target")
        self.assertLess(abs(p["bearing_deg"]), 30)        # straight ahead (+y)
        self.assertGreater(p["distance_cm"], 10)

    def test_bearing_is_relative_to_the_heading(self):
        cells = room(known_rows=8)
        p = plan(cells, 5.0, (50.0, 10.0, 90.0), (50.0, 10.0), robot_cm=5.0)
        self.assertLess(p["bearing_deg"], -60)            # facing left: the goal is to the right

    def test_fully_known_room_is_done(self):
        p = plan(room(), 5.0, (50.0, 50.0, 0.0), (50.0, 50.0), robot_cm=5.0)
        self.assertEqual(p["status"], "done")
        self.assertAlmostEqual(p["free_m2"], 1.0)         # 20 x 20 cells of 5 cm

    def test_unreachable_frontier_behind_a_wall_is_ignored(self):
        cells = room(known_rows=8)
        for i in range(0, 20):
            cells[(i, 4)] = 2.0                           # a wall across, the crawler below it
        p = plan(cells, 5.0, (50.0, 7.0, 0.0), (50.0, 7.0), robot_cm=0.0)
        self.assertEqual(p["status"], "done")


def two_rooms():
    """Two 1 m rooms side by side (x 0-100 and 110-210 cm), a door in the wall between (y 40-60)."""
    cells = {}
    for i in range(-1, 43):
        for j in range(-1, 21):
            wall = i in (-1, 42) or j in (-1, 20) or (i in (20, 21) and not 8 <= j < 12)
            cells[(i, j)] = 2.0 if wall else -2.0
    return cells


class RouteTest(unittest.TestCase):

    def test_goes_through_the_door(self):
        r = route(two_rooms(), 5.0, (80.0, 15.0, 0.0), (130.0, 15.0), robot_cm=5.0)
        self.assertEqual(r["status"], "target")
        self.assertGreater(r["path_cm"], 75)                 # around, not through the wall
        self.assertLess(r["path_cm"], 100)
        self.assertLess(-90, r["bearing_deg"])               # up to the door first, not at the wall (x+)
        self.assertLess(r["bearing_deg"], 0)
        self.assertAlmostEqual(r["remaining_cm"], 50.0, delta=1)

    def test_open_floor_is_crossed_straight(self):
        floor = {(i, j): -3.0 for i in range(-20, 20) for j in range(-5, 40)}
        r = route(floor, 5.0, (0.0, 0.0, 0.0), (0.0, 150.0))
        self.assertLess(abs(r["bearing_deg"]), 5.0)
        self.assertLessEqual(r["path_cm"], 155.0)               # not a detour over the diagonals

    def test_arrived_and_no_path(self):
        self.assertEqual(route(two_rooms(), 5.0, (150.0, 50.0, 0.0), (160.0, 50.0))["status"], "arrived")
        closed = two_rooms()
        for j in range(8, 12):
            closed[(20, j)] = closed[(21, j)] = 2.0
        self.assertEqual(route(closed, 5.0, (50.0, 50.0, 0.0), (160.0, 50.0), robot_cm=5.0)["status"], "no_path")


def flat(rooms, doors, size=(-1, 125, -1, 61)):
    """Free floor in rooms (i0, i1, j0, j1 cell boxes, inclusive), walls elsewhere; doors are free boxes too."""
    cells = {}
    for i in range(size[0], size[1]):
        for j in range(size[2], size[3]):
            free = any(a <= i <= b and c <= j <= d for a, b, c, d in rooms + doors)
            cells[(i, j)] = -2.0 if free else 2.0
    return cells


class SegmentTest(unittest.TestCase):

    def test_two_rooms_and_a_hall_joined_by_doors(self):
        # living room 3 x 3 m, hall 1.2 m wide, kitchen 2 x 2.5 m; doors 80 cm wide (5 cm cells)
        living, hall, kitchen = (0, 59, 0, 59), (62, 85, 0, 59), (88, 123, 0, 49)
        cells = flat([living, hall, kitchen], [(60, 61, 20, 35), (86, 87, 10, 25)])
        rooms = segment(cells, 5.0)
        self.assertEqual(len(rooms), 3)
        self.assertEqual([round(r["m2"]) for r in rooms], [9, 5, 4])           # living room, kitchen, hall
        x, y = rooms[0]["x_cm"], rooms[0]["y_cm"]
        self.assertTrue(0 <= x <= 300 and 0 <= y <= 300)              # the living room's point is in it
        self.assertEqual(sum(len(r["cells"]) for r in rooms), sum(1 for v in cells.values() if v < 0))

    def test_a_wide_opening_is_one_room(self):
        cells = flat([(0, 39, 0, 39), (42, 81, 0, 39)], [(40, 41, 0, 39)])
        self.assertEqual(len(segment(cells, 5.0)), 1)


class MapperExploreTest(unittest.TestCase):

    def setUp(self):
        self.sent = []
        self.mono = Clock(10.0)
        self.m = WorldMapper(lambda *a: self.sent.append(a), {"decay_per_s": 0.5}, mono=self.mono, wall=Clock(1.7e9))
        self.yaw()

    def yaw(self):
        self.m.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})

    def topic(self, name):
        return [a[1] for a in self.sent if a[0] == name]

    def test_explore_pauses_fading_plans_and_keeps_the_room(self):
        self.m.grid.cells[(0, 5)] = 2.0
        self.m.on_message("agent/mission", {"event": "started", "mission": "explore_room"})
        for _ in range(3):
            self.mono.t += 1.1
            self.yaw()
            self.m.tick()
        self.assertEqual(self.m.grid.cells[(0, 5)], 2.0)  # no fading while exploring
        self.assertEqual(len(self.topic("map/frontier")), 3)
        self.assertIn(self.topic("map/frontier")[0]["status"], ("target", "done"))
        self.m.on_message("agent/mission", {"event": "ended", "mission": "explore_room", "status": "done"})
        rooms = self.topic("map/room")
        self.assertEqual(len(rooms), 1)
        self.assertTrue(any("#" in row for row in rooms[0]["grid"]))
        self.assertEqual([a[3] for a in self.sent if a[0] == "map/room"], [True])   # retained
        self.mono.t += 3.0
        self.yaw()
        self.m.tick()
        self.assertLess(self.m.grid.cells.get((0, 5), 0.0), 2.0)   # fades again afterwards

    def test_objects_become_obstacles_and_landmarks_people_do_not(self):
        self.m.on_message("state/motion", {"status": "idle"})
        for _ in range(3):
            self.mono.t += 0.6
            self.yaw()
            self.m.on_message("sensor/vision/detections", {"objects": [
                {"label": "chair", "score": 0.8, "bearing_deg": 0.0, "floor_cm": 52.0},
                {"label": "person", "score": 0.9, "bearing_deg": 20.0, "floor_cm": 80.0}]})
        self.assertEqual([(o["label"], o["n"]) for o in self.m.objects], [("chair", 3)])
        self.assertGreater(self.m.grid.cells[(0, 10)], 0)          # 50-55 cm ahead
        objects = self.m.payload()["objects"]
        self.assertEqual(objects[0]["label"], "chair")
        self.assertAlmostEqual(objects[0]["cm"], 52.0, delta=0.5)

    def depth(self, cm, height, obstacle=True):
        """A 2x2 depth grid: top row the given cell straight ahead, bottom row floor."""
        self.m.on_message("sensor/vision/depth", {
            "status": "ok", "cm": [[cm, None], [20.0, 20.0]], "height_cm": [[height, None], [0.0, 0.0]],
            "obstacle": [[obstacle, False], [False, False]],
            "columns": [{"bearing_deg": 0.0, "cm": None}, {"bearing_deg": -10.0, "cm": None}]})

    def test_depth_points_become_the_rooms_voxels(self):
        self.m.depth_check.trusted = lambda now: True     # confirmed by the echo: tested on its own
        self.depth(60.0, 35.0)                      # not exploring: no voxels
        self.assertEqual(self.m.voxels, {})
        self.m.on_message("agent/mission", {"event": "started", "mission": "explore_room"})
        for k in range(3):
            self.mono.t += 0.6
            self.yaw()
            self.depth(60.0, 35.0)                  # a table edge 60 cm ahead, 35 cm high
            self.depth(40.0, 1.0)                   # floor-level: ignored
        self.mono.t += 0.6
        self.depth(90.0, 12.0)                      # seen once: below VOXEL_MIN_HITS
        self.assertEqual(self.m.voxels, {(0, 12, 7): 3, (0, 18, 2): 1})
        self.m.on_message("agent/mission", {"event": "ended", "mission": "explore_room", "status": "done"})
        room = self.topic("map/room")[0]
        n = len(room["grid"])
        self.assertEqual(room["voxel_cm"], 5.0)
        self.assertEqual(room["voxels"], [[n // 2, n // 2 - 13, 7, 3]])   # 60-65 cm ahead of the start
        self.assertEqual(self.m.voxels, {})

    def test_point_cloud_without_the_echo_is_not_drawn(self):
        self.m.on_message("agent/mission", {"event": "started", "mission": "explore_room"})
        self.yaw()
        self.m.on_message("sensor/vision/points", {"points": [[0.0, 60, 35]]})
        self.assertEqual(self.m.voxels, {})

    def test_point_cloud_replaces_the_grid_cells(self):
        self.m.depth_check.trusted = lambda now: True     # confirmed by the echo: tested on its own
        self.m.on_message("agent/mission", {"event": "started", "mission": "explore_room"})
        cloud = {"points": [[0.0, 60, 35], [0.0, 60, 36], [-30.0, 52, 8], [0.0, 40, 1], [90.0, 50, 20],
                            [0.0, 400, 20], "junk", [None, 50, 20]]}
        for k in range(3):
            self.mono.t += 0.6
            self.yaw()
            self.m.on_message("sensor/vision/points", cloud)
            self.depth(90.0, 12.0)                  # the grid is ignored while the cloud is fresh
        # 60 cm ahead, 35/36 cm high: one voxel; 30 deg right at 52 cm forward = 60 cm away; floor,
        # sideways beyond 80 deg, too far, junk: left out
        self.assertEqual(self.m.voxels, {(0, 12, 7): 6, (6, 10, 1): 3})
        self.mono.t += 5.0                          # no cloud for a while: the grid stands in again
        self.yaw()
        self.depth(90.0, 12.0)
        self.assertEqual(self.m.voxels[(0, 18, 2)], 1)


class RoomsTest(unittest.TestCase):

    def setUp(self):
        self.sent = []
        self.mono = Clock(10.0)
        self.m = WorldMapper(lambda *a: self.sent.append(a), {}, mono=self.mono, wall=Clock(1.7e9))
        self.m.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})
        self.m.grid.cells = two_rooms()

    def at(self, x, y):
        self.m.pose.x, self.m.pose.y = x, y
        self.mono.t += 1.1
        self.m.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})
        self.m.pose.x, self.m.pose.y = x, y
        self.m.tick()

    def last(self, topic):
        return [a[1] for a in self.sent if a[0] == topic][-1]

    def test_explored_by_name_named_where_it_stands_then_walked_to(self):
        self.at(50.0, 50.0)
        self.m.on_message("agent/mission", {"event": "started", "mission": "explore_room", "label": "küche"})
        self.m.on_message("agent/mission", {"event": "ended", "mission": "explore_room", "status": "done"})
        self.assertEqual(self.last("map/room")["name"], "Küche")
        self.at(160.0, 50.0)
        self.m.on_message("agent/room", {"name": "flur"})
        rooms = self.last("map/rooms")
        self.assertEqual([r["name"] for r in rooms["rooms"]], ["Flur", "Küche"])
        self.assertEqual((rooms["named"], rooms["current"], rooms["usable"]), ("Flur", "Flur", True))
        self.m.on_message("agent/mission", {"event": "started", "mission": "go_to_room", "label": "Küche"})
        self.at(160.0, 50.0)
        r = self.last("map/route")
        self.assertEqual((r["status"], r["room"]), ("target", "Küche"))
        self.at(55.0, 45.0)
        self.assertEqual(self.last("map/route")["status"], "arrived")
        self.assertEqual(self.m.payload()["room"], "Küche")
        self.m.on_message("agent/mission", {"event": "ended", "mission": "go_to_room"})
        self.assertIsNone(self.m.going)

    def test_a_door_drawn_too_narrow_is_planned_tighter(self):
        """Only the way through a gap of 15 cm is left: no way at 15 cm distance, one at 5 cm."""
        self.m.grid.cells = {(i, j): -3.0 for i in range(40) for j in range(20)}
        self.m.grid.cells.update({(20, j): 3.0 for j in range(20) if j not in (9, 10, 11)})
        self.m._put_room("Küche", 160.0, 50.0, 50.0, 1.0)
        self.assertEqual(route(self.m.grid.cells, 5.0, (50.0, 50.0, 0.0), (160.0, 50.0))["status"], "no_path")
        self.m.on_message("agent/mission", {"event": "leg", "mission": "search_object", "room": "Küche"})
        self.at(50.0, 50.0)
        self.assertEqual(self.last("map/route")["status"], "target")
        self.m.on_message("agent/mission", {"event": "leg", "mission": "search_object", "room": None})
        self.assertIsNone(self.m.going)

    def test_unnamed_room_gets_a_number_and_naming_it_there_renames_it(self):
        self.at(50.0, 50.0)
        self.m.on_message("agent/mission", {"event": "started", "mission": "explore_room"})
        self.m.on_message("agent/mission", {"event": "ended", "mission": "explore_room", "status": "done"})
        self.assertEqual(list(self.m.rooms), ["Raum 1"])
        self.m.on_message("agent/room", {"name": "Bad"})
        self.assertEqual(list(self.m.rooms), ["Bad"])

    def test_unknown_room_and_not_localized(self):
        self.m.on_message("agent/mission", {"event": "started", "mission": "go_to_room", "label": "Keller"})
        self.at(50.0, 50.0)
        self.assertEqual(self.last("map/route")["status"], "unknown_room")
        self.m._saved = {"cells": {}, "places": None}       # a saved map, not recognized yet
        self.m.on_message("agent/room", {"name": "Bad"})
        self.assertIsNone(self.last("map/rooms")["named"])
        self.assertEqual(self.m.rooms, {})

    def test_explore_home_splits_the_floor_into_rooms(self):
        self.m.grid.cells = flat([(0, 59, 0, 59), (62, 85, 0, 59)], [(60, 61, 20, 35)])
        self.at(150.0, 150.0)
        self.m.on_message("agent/room", {"name": "Wohnzimmer"})     # one room already has a name
        self.m.on_message("agent/mission", {"event": "started", "mission": "explore_home"})
        self.m.on_message("agent/mission", {"event": "ended", "mission": "explore_home", "status": "done"})
        self.assertEqual(sorted(self.m.rooms), ["Raum 1", "Wohnzimmer"])
        hall = self.m.rooms["Raum 1"]
        self.assertTrue(310 <= hall["x_cm"] <= 430 and hall["auto"])
        self.at(hall["x_cm"], hall["y_cm"])
        self.m.on_message("agent/room", {"name": "Flur"})
        self.assertEqual(sorted(self.m.rooms), ["Flur", "Wohnzimmer"])

    def test_explore_home_has_the_larger_bound_and_is_kept_as_home(self):
        self.m.on_message("agent/mission", {"event": "started", "mission": "explore_home"})
        self.assertEqual(self.m.exploring["bound"], 1000.0)
        self.m.on_message("agent/mission", {"event": "ended", "mission": "explore_home", "status": "done"})
        self.assertNotIn("home", self.m.rooms)
        self.assertEqual(self.last("map/room")["name"], "home")


class ExploreMissionTest(unittest.TestCase):

    def frontier(self, sim, **f):
        sim.fields["frontier"] = dict({"status": "target", "free_m2": 1.0, "step_cm": 5.0}, **f)
        sim.fields["frontier_at"] = sim.t

    def test_looks_around_then_walks_to_the_frontier(self):
        sim = Sim(ExploreRoomMission("en", look_turns=2, settle_s=0.2))
        self.frontier(sim, bearing_deg=0.0, distance_cm=40.0)
        steps = 0
        while sim.runner.active and steps < 40:
            sim.t += sim.DT
            sim.fields["frontier_at"] = sim.t              # the mapper replans every second
            sim.runner.tick(sim.snapshot(), sim.t)
            steps += 1
            if ("forward", 4) in sim.sent:
                break
        self.assertEqual(sim.sent[:2], [("turn left", 3), ("turn left", 3)])
        self.assertIn(("forward", 4), sim.sent)            # 40 cm at 5 cm per step, at most 4

    def test_turns_toward_a_frontier_on_the_right(self):
        sim = Sim(ExploreRoomMission("en", look_turns=0, settle_s=0.2))
        self.frontier(sim, bearing_deg=-60.0, distance_cm=40.0)
        for _ in range(5):
            sim.t += sim.DT
            sim.fields["frontier_at"] = sim.t
            sim.runner.tick(sim.snapshot(), sim.t)
        self.assertEqual(sim.sent[0], ("turn right", 2))

    def test_done_when_the_mapper_finds_nothing_left(self):
        sim = Sim(ExploreRoomMission("de", look_turns=0, settle_s=0.2), language="de")
        sim.fields["frontier"] = {"status": "done", "free_m2": 12.4}
        sim.fields["frontier_at"] = 0.0

        def tick_fresh():
            sim.fields["frontier_at"] = sim.t + sim.DT
        result = None
        while sim.runner.active and sim.t < 10:
            tick_fresh()
            sim.t += sim.DT
            sim.runner.tick(sim.snapshot(), sim.t)
            result = sim.runner.last_result
        self.assertEqual(result[1:], (MissionStatus.DONE, "Der Raum ist erkundet, etwa 12,4 Quadratmeter."))

    def test_fails_without_a_map(self):
        sim = Sim(ExploreRoomMission("en", look_turns=0, settle_s=0.2))
        self.assertEqual(sim.run(max_s=20)[1:], (MissionStatus.FAILED,
                                                 "No map: exploring needs the IMU and the mapper."))


class SimulatedRoomTest(unittest.TestCase):
    """Mission, runner and mapper together in a simulated 3 x 2.5 m room with a box:
    perfect odometry, ultrasonic and camera floor bands by ray casting."""

    W, H = 300.0, 250.0
    BOX = (150, 120, 200, 170)

    def hit(self, x, y):
        x0, y0, x1, y1 = self.BOX
        return not (0 < x < self.W and 0 < y < self.H) or (x0 <= x <= x1 and y0 <= y <= y1)

    def ray(self, x, y, heading, max_cm):
        from services.mapper.logic import direction
        dx, dy = direction(heading)
        d = 0.0
        while d < max_cm:
            if self.hit(x + dx * d, y + dy * d):
                return d
            d += 1.0
        return None

    def test_explores_the_whole_room(self):
        from services.agent.missions import MissionRunner, WorldSnapshot
        from services.mapper.logic import direction
        clock = Clock(0.0)
        frontier = {}

        def publish(topic, payload, qos, retain):
            if topic == "map/frontier":
                frontier.update(payload=payload, at=clock.t)
        m = WorldMapper(publish, {}, mono=clock, wall=Clock(1.7e9))
        pose = [60.0, 40.0, 0.0]
        pending, actions = {}, []

        def send_goal(name, steps, speed):
            cmd_id = "c%d" % len(actions)
            actions.append((name, steps))
            outcome = ("done", None)
            if name.startswith("turn"):
                pose[2] = (pose[2] + (25 if name == "turn left" else -25) * steps) % 360
            else:
                dx, dy = direction(pose[2])
                for _ in range(steps):
                    nx, ny = pose[0] + dx * 4.5, pose[1] + dy * 4.5
                    if any(self.hit(nx + direction(a)[0] * 12, ny + direction(a)[1] * 12) for a in range(0, 360, 30)):
                        outcome = ("stopped", "obstacle")
                        break
                    pose[0], pose[1] = nx, ny
            pending[cmd_id] = outcome
            return cmd_id

        runner = MissionRunner(send_goal, lambda c: pending.pop(c, None), lambda reason: None,
                               max_duration_s=600, hard_max_steps=200)
        m.on_message("state/motion", {"status": "idle"})
        runner.start(ExploreRoomMission("en"), WorldSnapshot(now=0.0), 0.0)
        m.on_message("agent/mission", {"event": "started", "mission": "explore_room"})
        while runner.active and clock.t < 900:
            clock.t += 0.2
            m.on_message("sensor/imu/attitude", {"yaw": 0.0, "tilt": 0.0})
            m.pose.x, m.pose.y, m.pose.heading = pose
            ahead = self.ray(pose[0], pose[1], pose[2], 200)
            m._last_distance = m._last_floor = None
            m.on_message("sensor/ultrasonic/distance", {"cm": ahead or 0})
            bearings = [26.0 - k * 52.0 / 12 for k in range(13)]
            m.on_message("sensor/vision/floor", {"bands": [
                {"bearing_deg": b, "cm": self.ray(pose[0], pose[1], pose[2] + b, 150)} for b in bearings]})
            m.tick()
            runner.tick(WorldSnapshot(now=clock.t, distance_cm=ahead, battery_percent=90.0,
                                      frontier=frontier.get("payload"), frontier_at=frontier.get("at")), clock.t)
        name, status, reason = runner.last_result
        self.assertEqual(status, MissionStatus.DONE, reason)
        self.assertTrue(reason.startswith("Room explored"), reason)
        self.assertGreater(frontier["payload"]["free_m2"], 6.5)       # of 7.25 m2
        self.assertLess(len(actions), 120)


if __name__ == "__main__":
    unittest.main()


class GoToRoomMissionTest(unittest.TestCase):

    def run_with(self, routes, room="Küche", language="de", limit=60, **kw):
        """routes(sim) -> the map/route payload the mapper would send now."""
        sim = Sim(GoToRoomMission(room, language, settle_s=0.2, **kw), language=language)
        for _ in range(limit):
            if not sim.runner.active:
                break
            sim.fields["route"], sim.fields["route_at"] = routes(sim), sim.t + sim.DT
            sim.t += sim.DT
            sim.runner.tick(sim.snapshot(), sim.t)
        return sim

    def test_turns_walks_and_arrives(self):
        def routes(sim):
            walked = sum(n for a, n in sim.sent if a == "forward")
            if walked >= 8:
                return {"status": "arrived", "room": "Küche", "remaining_cm": 20.0}
            bearing = 0.0 if any(a == "turn left" for a, _ in sim.sent) else 50.0
            return {"status": "target", "room": "Küche", "bearing_deg": bearing, "distance_cm": 60.0,
                    "remaining_cm": 100.0 - 5.0 * walked, "step_cm": 5.0}
        sim = self.run_with(routes)
        self.assertEqual(sim.sent[0], ("turn left", 2))
        self.assertIn(("forward", 4), sim.sent)
        self.assertEqual(sim.runner.last_result[1:], (MissionStatus.DONE, "Ich bin da: Küche."))

    def test_a_way_that_first_leads_away_from_the_room_is_no_reason_to_give_up(self):
        """Around the walls it gets shorter, the straight line longer."""
        def routes(sim):
            walked = 5.0 * sum(n for a, n in sim.sent if a == "forward")
            return {"status": "target", "room": "Küche", "bearing_deg": 0.0, "distance_cm": 60.0, "step_cm": 5.0,
                    "remaining_cm": 100.0 + walked, "path_cm": 2000.0 - walked}
        sim = self.run_with(routes, patience=3, limit=100)
        self.assertTrue(sim.runner.active)
        self.assertGreater(len(sim.sent), 6)

    def test_unknown_no_path_and_lost(self):
        sim = self.run_with(lambda sim: {"status": "unknown_room", "room": "Keller"}, room="Keller")
        self.assertEqual(sim.runner.last_result[1:], (MissionStatus.FAILED, "Einen Raum Keller kenne ich nicht."))
        sim = self.run_with(lambda sim: {"status": "no_path", "room": "Küche"})
        self.assertEqual(sim.runner.last_result[2], "Ich kenne keinen Weg dorthin: Küche.")
        sim = self.run_with(lambda sim: {"status": "lost", "room": "Küche"}, lost_turns=2)
        self.assertEqual(sim.sent, [("turn left", 3), ("turn left", 3)])    # looks around for a known place
        self.assertEqual(sim.runner.last_result[1], MissionStatus.FAILED)

    def test_gives_up_when_it_gets_no_closer(self):
        sim = self.run_with(lambda sim: {"status": "target", "room": "Küche", "bearing_deg": 0.0, "distance_cm": 30.0,
                                         "remaining_cm": 150.0, "step_cm": 5.0}, patience=3, limit=200)
        self.assertEqual(sim.runner.last_result[2], "Ich komme nicht weiter auf dem Weg: Küche.")


class ExploreHomeTest(unittest.TestCase):

    def test_own_limits_beyond_the_runners(self):
        sim = Sim(ExploreHomeMission("en", look_turns=0, settle_s=0.2), max_duration_s=60.0, max_steps=10)
        frontier = {"status": "target", "bearing_deg": 0.0, "distance_cm": 40.0, "step_cm": 5.0}
        while sim.runner.active and sim.t < 120:
            frontier["free_m2"] = 1.0 + sim.t                # it keeps finding more
            sim.fields["frontier"], sim.fields["frontier_at"] = frontier, sim.t + sim.DT
            sim.t += sim.DT
            sim.runner.tick(sim.snapshot(), sim.t)
        self.assertTrue(sim.runner.active)                   # past the runner's 60 s and 10 steps
        self.assertGreater(len(sim.sent), 10)
