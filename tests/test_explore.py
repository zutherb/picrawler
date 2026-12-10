"""Room exploration: frontier planning (mapper), the mission (agent), objects in the map."""
import unittest

from services.agent.missions import ExploreRoomMission, MissionStatus
from services.mapper.explore import plan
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
        self.assertEqual(self.m.voxels, {(0, 12, 3): 3, (0, 18, 1): 1})
        self.m.on_message("agent/mission", {"event": "ended", "mission": "explore_room", "status": "done"})
        room = self.topic("map/room")[0]
        n = len(room["grid"])
        self.assertEqual(room["voxel_cm"], 10.0)
        self.assertEqual(room["voxels"], [[n // 2, n // 2 - 13, 3, 3]])   # 60-65 cm ahead of the start
        self.assertEqual(self.m.voxels, {})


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
