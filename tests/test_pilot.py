"""Missions driven by the policies: World, MissionRunner and pilot.py against simulated rooms.

The rooms report through the same messages as the robot's services; the
body is reduced to "walks as commanded" (no PyBullet)."""
import dataclasses
import math
import unittest
from unittest import mock

try:
    import numpy as np
    from learned_locomotion import common
    from learned_locomotion.goto import contract as C
    from learned_locomotion.goto.world import Rooms
    from learned_locomotion.search.world import SearchRooms
    from services.agent import pilot as P
except ImportError:
    np = None
from services.agent.missions import FollowMission, MissionRunner, MissionStatus, PatrolMission, SearchObjectMission
from services.agent.functiongemma import confirmation
from services.agent.tools import build_tools
from services.agent.world import World
from services.mapper.logic import DRIVE_CM_S, DeadReckoning


class Robot:
    """The agent's World and MissionRunner in a simulated room."""

    def __init__(self, rooms, gait="policy", missing=()):
        self.rooms, self.missing = rooms, missing
        self.t, self.sent, self.cmd, self.id, self.refuse = 100.0, [], (0.0, 0.0), None, None
        self.world = World(self.publish, wall=lambda: self.t, mono=lambda: self.t)
        self.said = []
        self.runner = MissionRunner(self.world.send_goal, self.world.take_outcome, self.world.stop, self.said.append,
                                    self.world.forget, language="en", send_drive=self.world.send_drive,
                                    equip=P.Pilots(log=lambda text: None).equip)
        for topic, payload in (("status", {"status": "online"}), ("arbiter/status", {"status": "online"}),
                               ("state/gait", {"gait": gait})):
            self.world.on_message(topic, payload)

    def publish(self, suffix, payload, qos=0, retain=False):
        self.sent.append((suffix, payload))
        if suffix == "agent/drive":
            if self.refuse:
                self.world.on_message("event/rejected", {"id": payload["id"], "reason": self.refuse})
                return
            self.cmd, self.id = (payload["vx"], payload["wz"]), payload["id"]
            self.world.on_message("state/motion", {"status": "running", "name": "drive", "command_id": self.id})

    def start(self, mission):
        return self.runner.start(mission, self.world.snapshot(), self.t)

    def step(self, k, label):
        r, turned = self.rooms, 0.0
        if r is not None:
            ahead = float(r.sonar()[0])
            vx, wz = self.cmd
            vx, turned = common.effective_vx(vx, None if "sonar" in self.missing else min(1.0, ahead)), C.yaw_rate(wz)
            a = r.pose[0, 2] + turned * C.DT / 2
            r.pose[0] += (vx * C.VX_GAIN * C.DT * math.cos(a), vx * C.VX_GAIN * C.DT * math.sin(a), turned * C.DT)
            if "sonar" not in self.missing:
                self.world.on_message("sensor/ultrasonic/distance", {"cm": 100 * float(r.sonar()[0])})
            seen, b, d, ok, h = r.detect()
            self.world.on_message("sensor/vision/detections", {"objects": [] if not seen[0] else [
                {"label": label, "score": 0.8, "box": [0.4, 0.0, 0.6, float(h[0])], "bearing_deg": math.degrees(b[0]),
                 "floor_cm": 100 * float(d[0]) if ok[0] else None}]})
            if k % 2 == 0 and "floor" not in self.missing:
                bearings, dist = r.floor()
                self.world.on_message("sensor/vision/floor", {"bands": [
                    {"bearing_deg": math.degrees(x), "cm": None if math.isnan(y) else 100 * float(y)}
                    for x, y in zip(bearings[0][::-1], dist[0][::-1])]})
        if "imu" not in self.missing:
            self.world.on_message("sensor/imu/attitude", {"yaw": 0.0, "gyro": [0.0, 0.0, math.degrees(turned)]})
        self.t += C.DT
        self.runner.tick(self.world.snapshot(), self.t)

    def run(self, seconds, label="person"):
        for k in range(int(seconds / C.DT)):
            if not self.runner.active:
                break
            self.step(k, label)
        return self.runner.last_result


@unittest.skipIf(np is None, "numpy missing")
class DrivenMissionTest(unittest.TestCase):

    def rate(self, make, mission, label, seconds, n=6, **kw):
        good = 0
        for seed in range(n):
            robot = Robot(make(seed), **kw)
            robot.start(mission())
            result = robot.run(seconds, label)
            good += result is not None and result[1] is MissionStatus.DONE and bool(robot.rooms.there()[0])
            self.assertNotIn("agent/goal", [s for s, _ in robot.sent])       # it really drives
        return good

    def test_come_here_arrives_at_the_person_also_with_a_sensor_missing(self):
        for missing in ((), ("imu",), ("floor",)):
            good = self.rate(lambda s: Rooms(1, np.random.default_rng(s), hard="behind"),
                             lambda: FollowMission("person", "en", stay=False), "person", 110, missing=missing)
            self.assertGreaterEqual(good, 5, missing)

    def test_follow_goes_around_what_stands_between(self):
        for person_cm, echo, around in ((130.0, 43.0, True), (60.0, 43.0, False), (130.0, 110.0, False)):
            robot = Robot(None)
            robot.start(FollowMission("person", "en"))
            for k in range(int(4 / C.DT)):
                robot.world.on_message("sensor/ultrasonic/distance", {"cm": echo})
                robot.world.on_message("sensor/vision/detections", {"objects": [
                    {"label": "person", "score": 0.9, "box": [0.4, 0.0, 0.6, 0.9], "bearing_deg": -7.0, "floor_cm": person_cm}]})
                robot.step(k, "person")
            self.assertEqual(robot.runner.mission.around is not None, around, (person_cm, echo))

    def test_standing_up_is_not_being_stuck(self):
        for legs, stuck in ((None, True), (0.0, False)):
            robot = Robot(None)                     # it sits, a person in view ahead
            robot.start(FollowMission("person", "en", stay=False))
            for k in range(int(6 / C.DT)):
                robot.world.on_message("sensor/ultrasonic/distance", {"cm": 120.0})
                robot.world.on_message("sensor/vision/detections", {"objects": [
                    {"label": "person", "score": 0.9, "box": [0.4, 0.0, 0.6, 0.9], "bearing_deg": 15.0, "floor_cm": 136.0}]})
                if legs is not None and robot.id:
                    robot.world.on_message("state/drive", {"id": robot.id, "vx": legs, "wz": legs})
                robot.step(k, "person")
            self.assertEqual(robot.runner.mission.pilot.escape is not None, stuck)
        robot.world.on_message("state/drive", {"id": robot.id, "vx": 0.5, "wz": 0.0})
        self.assertTrue(robot.world.snapshot().walking)
        robot.world.on_message("state/drive", {"id": robot.id, "vx": 0.0, "wz": 0.0})      # slowed down before a wall
        self.assertTrue(robot.world.snapshot().walking)
        robot.world.on_message("state/drive", {"id": "next", "vx": 0.0, "wz": 0.0})
        self.assertIs(robot.world.snapshot().walking, False)

    def test_a_crooked_robot_says_so_and_ends_the_mission(self):
        from services.body.crooked import PREFIX
        from services.agent.missions import CROOKED
        self.assertEqual(PREFIX, CROOKED)
        for language, words in (("en", "rear right"), ("de", "hinten rechts")):
            robot = Robot(None)
            robot.runner.set_language(language)
            robot.refuse = "standing crooked (15 degrees), rear right is low"
            robot.start(PatrolMission(language))
            for k in range(20):
                robot.world.on_message("sensor/ultrasonic/distance", {"cm": 120.0})
                robot.step(k, "person")
            self.assertEqual(len([s for s in robot.sent if s[0] == "agent/drive"]), 1)
            self.assertIn(words, robot.said[-1])

    def test_patrol_leaves_the_circle_that_wrong_camera_columns_cause(self):
        from types import SimpleNamespace
        edges = [{"bearing_deg": b, "cm": cm} for b, cm in zip((47, 38, 25, 9, -9, -25, -38, -47), (13, 17, None, None, None, None, 31, 12))]
        for gyro_ok in (True, False):
            pilot = P.Pilots(log=lambda text: None).equip(PatrolMission("en")).pilot
            now, turned, ahead = 100.0, [], []
            for _ in range(int(60 / C.DT)):
                now += C.DT
                rate = float(np.ravel(C.yaw_rate(np.array([pilot.action[0][1]])))[0]) * 0.55      # the robot turns slower
                pilot.feed(SimpleNamespace(walking=True, gyro_z=rate if gyro_ok else None, distance_cm=130.0, floor=edges, floor_at=now), now)
                ahead.append(pilot.drive(now)[0])
                turned.append(rate * C.DT)
            first = next(i for i in range(len(turned)) if abs(sum(turned[:i])) > P.CIRCLE_RAD) if gyro_ok else 100
            self.assertLess(np.mean(ahead[:50]), 0.0)
            self.assertGreater(np.mean(ahead[first + 5:first + 5 + int(15 / C.DT)]), 0.5)

    def test_getting_free_turns_once_the_echo_is_free_instead_of_backing_on(self):
        from types import SimpleNamespace
        beside = [{"bearing_deg": b, "cm": 25.0 if b < 0 else None} for b in range(-45, 46, 10)]     # a box on the right
        pilot, now, drives = P.Pilot(lambda obs: np.array([[-0.5, 0.0]]), lambda obs: np.array([[-0.5, 0.0]])), 100.0, []
        for i in range(200):
            now += C.DT
            cm = 7.0 if i < 60 else 80.0
            pilot.feed(SimpleNamespace(walking=True, gyro_z=0.0, distance_cm=cm, floor=beside, floor_at=now), now)
            if i == 1:
                pilot.escape, pilot.escape_since = (C.Tracker(1, P.COLUMNS), now + P.UNSTICK_S), now
                pilot.escape[0].target[:] = (P.ROBOT_R, 0.0)
            drives.append(pilot.drive(now))
            if pilot.escape is None and i > 1:
                break
        self.assertEqual(drives[30], (-0.5, 0.0))           # still too close: back
        turned = [d for d in drives if d[0] == 0.0 and d[1] != 0.0]
        self.assertTrue(turned and all(d[1] > 0 for d in turned))         # toward the free left

    def test_come_here_does_not_back_away_from_furniture(self):
        from types import SimpleNamespace
        bands = [{"bearing_deg": b, "cm": 35.0} for b in range(-45, 46, 10)]
        mission = P.Pilots().equip(FollowMission("person", "en", stay=False))
        drives, now = [], 100.0
        for i in range(250):
            now += 0.2
            person = [{"label": "person", "score": 0.9, "bearing_deg": 20.0, "floor_cm": 150.0, "box": [0.2, 0.1, 0.5, 0.9]}]
            world = SimpleNamespace(gait="auto", walking=True, gyro_z=0.3, distance_cm=80.0, floor=bands, floor_at=now,
                                    detections=person if i > 50 else [], detections_at=now)
            drives.append(mission.tick(world, now).drive)
        self.assertTrue(all(vx == 0.0 and wz > 0.5 for vx, wz in drives[:50]))      # nobody yet: around on the spot
        self.assertGreater(np.mean([vx for vx, _ in drives[60:]]), 0.5)
        self.assertGreaterEqual(min(vx for vx, _ in drives), 0.0)

    def test_search_finds_things_in_the_other_room(self):
        good = self.rate(lambda s: SearchRooms(1, np.random.default_rng(s), hard="other"),
                         lambda: SearchObjectMission("cup", "en"), "cup", 230)
        self.assertGreaterEqual(good, 4)

    def test_classic_gait_walks_by_the_rules(self):
        robot = Robot(Rooms(1, np.random.default_rng(0), hard="open"), gait="classic")
        robot.start(PatrolMission("en"))
        robot.run(5)
        self.assertEqual({s for s, _ in robot.sent}, {"agent/goal"})

    def test_the_plain_search_command_walks_too_and_rooms_are_no_things(self):
        for gait, walks in (("policy", True), ("classic", False)):
            robot = Robot(Rooms(1, np.random.default_rng(0), hard="open"), gait=gait)
            robot.world.act = lambda *a: ("done", None)
            search = {f.__name__: f for f in build_tools(robot.world, runner=robot.runner)}["search"]
            said = search("cup")
            self.assertEqual(robot.runner.active, walks, gait)
            if walks:
                self.assertEqual(confirmation([("search", {"label": "cup"})], [said]), "Ich suche eine Tasse.")
                robot.runner.cancel()
            said = search("room")
            self.assertFalse(robot.runner.active)
            self.assertEqual(confirmation([("search", {"label": "room"})], [said]), "Ich kenne noch keine Räume.")

    def patrol(self):
        robot = Robot(Rooms(1, np.random.default_rng(0), hard="open"))
        robot.start(PatrolMission("en"))
        robot.run(3)
        self.assertTrue(robot.runner.active)
        return robot

    def test_one_id_per_drive_and_zero_speed_at_the_end(self):
        robot = self.patrol()
        self.assertEqual(len({p["id"] for _, p in robot.sent}), 1)
        robot.t += 200
        robot.run(1)
        self.assertEqual(robot.runner.last_result[1], MissionStatus.DONE)
        self.assertEqual(robot.cmd, (0.0, 0.0))

    def test_emergency_stop_ends_the_mission(self):
        robot = self.patrol()
        robot.world.on_message("event/stop", {"reason": "web"})
        before = len(robot.sent)
        robot.run(2)
        self.assertFalse(robot.runner.active)
        self.assertEqual(robot.said, ["Stopped."])
        self.assertTrue(all(p.get("vx") == 0.0 for _, p in robot.sent[before:]))

    def test_new_command_stops_the_drive(self):
        robot = self.patrol()
        robot.runner.cancel("new command")
        self.assertEqual(robot.sent[-1][0], "cmd/stop")

    def test_a_drive_that_ran_out_goes_on_under_a_new_id(self):
        robot = self.patrol()
        old = robot.id
        robot.world.on_message("state/motion", {"status": "idle", "name": "drive", "command_id": old})
        robot.run(1)
        self.assertNotEqual(robot.id, old)

    def test_gives_up_when_every_drive_is_refused(self):
        robot = Robot(Rooms(1, np.random.default_rng(0), hard="open"))
        robot.refuse = "busy"
        robot.start(PatrolMission("en"))
        robot.run(20)
        self.assertEqual(robot.runner.last_result[1], MissionStatus.FAILED)


@unittest.skipIf(np is None, "numpy missing")
class PilotTest(unittest.TestCase):

    def test_unstick_takes_over_when_nothing_moves(self):
        used = []
        pilot = P.Pilot(lambda obs: used.append("main") or np.array([[0.8, 0.0]]),
                        lambda obs: used.append("unstick") or np.array([[-0.5, 0.0]]))
        robot = Robot(None)
        for k in range(200):
            robot.world.on_message("sensor/ultrasonic/distance", {"cm": 25.0})
            robot.t += C.DT
            pilot.feed(robot.world.snapshot(), robot.t)
            pilot.drive(robot.t)
        self.assertEqual(used[:20], ["main"] * 20)
        self.assertEqual(used[20], "unstick")

    def test_search_without_imu_first_looks_all_round(self):
        def drives(gyro):
            robot = Robot(None)
            mission = P.DrivenSearch(SearchObjectMission("cup", "en"), P.Pilot(lambda obs: np.array([[0.4, -0.5]])))
            for k in range(int(P.LOOK_ROUND_S / C.DT) + 5):
                robot.world.on_message("sensor/vision/detections", {"objects": []})
                robot.t += C.DT
                world = dataclasses.replace(robot.world.snapshot(), gyro_z=gyro, gait="policy")
                yield mission.tick(world, robot.t).drive
        without = list(drives(None))
        self.assertEqual(set(without[:95]), {P.LOOK_ROUND})
        self.assertEqual(without[-1], (0.4, -0.5))
        self.assertEqual(next(drives(0.0)), (0.4, -0.5))            # with the IMU the policy knows its turns

    def test_search_stands_still_for_the_second_look(self):
        def run(answer):
            eyes = mock.Mock()
            eyes.look_for.return_value = mock.Mock(done=True, answer=answer)
            robot = Robot(None)
            mission = P.DrivenSearch(SearchObjectMission("cup", "en", eyes=eyes), P.Pilot(lambda obs: np.array([[0.4, 0.0]])))
            results = []
            for k in range(28):
                robot.world.on_message("sensor/vision/detections", {"objects": [
                    {"label": "cup", "score": 0.6, "box": [0.4, 0.4, 0.6, 0.6], "bearing_deg": 0.0}]})
                robot.t += C.DT
                world = dataclasses.replace(robot.world.snapshot(), gyro_z=0.0, gait="policy")
                results.append(mission.tick(world, robot.t))
                if results[-1].status is not MissionStatus.RUNNING:
                    break
            return eyes, results
        eyes, results = run(True)
        self.assertEqual((results[-1].status, results[-1].reason), (MissionStatus.DONE, "Found a cup, ahead."))
        self.assertEqual(results[-2].drive, (0.0, 0.0))             # stood still while the model looked
        eyes, results = run(False)
        self.assertEqual(results[-1].status, MissionStatus.RUNNING)
        self.assertNotEqual(results[-1].drive, (0.0, 0.0))          # drives on
        self.assertEqual(eyes.look_for.call_count, 1)               # and does not ask about the same cup at once

    def test_follow_goes_after_somebody_who_went_around_the_corner(self):
        for side in (1.0, -1.0):
            robot = Robot(None, missing=("imu",))                   # a gyro that says 0 while it turns means: stuck
            robot.start(FollowMission("person", "en", stay=True))
            for k in range(20):                                     # walks off to the side, then the wall hides them
                robot.world.on_message("sensor/ultrasonic/distance", {"cm": 200.0 + k % 3})
                robot.world.on_message("sensor/vision/detections", {"objects": [
                    {"label": "person", "score": 0.8, "box": [0.4, 0.0, 0.6, 0.9], "bearing_deg": side * k, "floor_cm": 120.0}]})
                robot.step(k, "person")
            drives = []
            for k in range(int((P.CHASE_AFTER_S + P.CHASE_S + 5.0) / C.DT)):
                robot.world.on_message("sensor/ultrasonic/distance", {"cm": 200.0 + k % 3})
                robot.world.on_message("sensor/vision/detections", {"objects": []})
                robot.step(k, "person")
                drives.append(robot.cmd)
            chase = drives[int(3 / C.DT):int(10 / C.DT)]
            self.assertGreater(np.mean([vx for vx, _ in chase]), 0.3)               # to where they were
            turns = [wz for vx, wz in drives if vx == 0.0]                          # there: to the side they went to
            self.assertGreater(len(turns), 0.5 * P.CHASE_TURN_S / C.DT)
            self.assertTrue(all(side * wz > 0.3 for wz in turns))

    def test_walking_to_a_person_does_not_get_the_columns_patrol_does(self):
        bands = [{"bearing_deg": 45.0 - 13.0 * k, "cm": 40.0} for k in range(8)]
        for mission, seen in ((FollowMission("person", "en"), False), (FollowMission("person", "en", stay=False), False),
                              (PatrolMission("en"), True)):
            robot = Robot(None)
            robot.start(mission)
            robot.world.on_message("sensor/vision/floor", {"bands": bands})
            robot.step(0, "person")
            self.assertEqual(bool(robot.runner.mission.pilot.floor_ok[0]), seen)

    def test_follow_turns_softly_and_keeps_off_furniture(self):
        def drive(bearing, near_at=None, echo=200.0):
            robot = Robot(None)
            robot.start(FollowMission("person", "en", stay=True))
            for k in range(4):
                robot.world.on_message("sensor/ultrasonic/distance", {"cm": echo + k % 2})
                robot.world.on_message("sensor/vision/floor", {"bands": [
                    {"bearing_deg": 45.0 - 13.0 * i, "cm": 20.0 if i == near_at else None} for i in range(8)]})
                robot.world.on_message("sensor/vision/detections", {"objects": [
                    {"label": "person", "score": 0.8, "box": [0.4, 0.0, 0.6, 0.9], "bearing_deg": bearing, "floor_cm": 100.0}]})
                robot.step(k, "person")
            return robot.cmd
        self.assertAlmostEqual(drive(0.0)[1], 0.0, delta=0.05)              # in the middle: straight on
        self.assertTrue(0.1 < drive(5.0)[1] < 0.5)
        self.assertEqual(drive(-40.0)[1], -1.0)
        self.assertLess(drive(0.0, near_at=0)[1], -0.3)                     # something on the left: to the right
        self.assertGreater(drive(0.0, near_at=7)[1], 0.3)
        self.assertGreater(drive(0.0)[0], 0.3)
        self.assertLessEqual(drive(0.0, echo=40.0)[0], 0.0)                 # the person right in front: no step further

    def test_search_goes_through_the_rooms_of_the_map(self):
        robot = Robot(None)
        rooms = [{"name": n, "x_cm": x, "y_cm": 0.0, "radius_cm": 100.0} for n, x in (("a", 0.0), ("c", 500.0), ("b", 200.0))]
        robot.world.on_message("map/rooms", {"rooms": rooms, "current": "a", "usable": True})
        events = []
        robot.runner.on_event = events.append
        robot.start(SearchObjectMission("cup", "en"))
        for k in range(int(100 / C.DT)):
            legs = [e["room"] for e in events if e["event"] == "leg"]
            on_leg = bool(legs) and legs[-1] is not None
            robot.world.on_message("sensor/vision/detections", {"objects": []})
            robot.world.on_message("sensor/ultrasonic/distance", {"cm": 150.0 + k % 7})
            if k % 5 == 0 and on_leg:
                there = sum(1 for e in events if e["event"] == "leg") == 1 and k * C.DT > P.HERE_S + 10
                robot.world.on_message("map/route", {"room": legs[-1], "status": "arrived" if there else "target",
                                                     "bearing_deg": 10.0, "distance_cm": 60.0, "remaining_cm": 400.0 - k * 0.5})
            robot.step(k, "cup")
        legs = [e["room"] for e in events if e["event"] == "leg"]
        self.assertEqual(legs[:3], ["b", None, "c"])                # the nearest first, a look around, the next
        self.assertTrue(robot.runner.active)
        robot.world.on_message("sensor/vision/detections", {"objects": []})
        for k in range(30):                                          # it stands there on the way
            robot.world.on_message("sensor/vision/detections", {"objects": [{"label": "cup", "score": 0.8, "bearing_deg": 5.0}]})
            robot.step(k, "cup")
        self.assertIs(robot.runner.last_result[1], MissionStatus.DONE)

    def test_search_without_a_usable_map_stays_with_the_policy(self):
        robot = Robot(None)
        robot.world.on_message("map/rooms", {"rooms": [{"name": n, "x_cm": 0.0, "y_cm": 0.0} for n in "ab"], "usable": False})
        events = []
        robot.runner.on_event = events.append
        robot.start(SearchObjectMission("cup", "en"))
        for k in range(int(60 / C.DT)):
            robot.world.on_message("sensor/vision/detections", {"objects": []})
            robot.step(k, "cup")
        self.assertEqual([e["event"] for e in events], ["started"])

    def test_not_stuck_behind_a_person_walking_as_fast(self):
        pilot = P.Pilot(lambda obs: np.array([[0.8, 0.0]]), lambda obs: self.fail("unstick"))
        robot = Robot(None)
        for k in range(60):
            robot.world.on_message("sensor/ultrasonic/distance", {"cm": 35.0})
            robot.t += C.DT
            pilot.feed(robot.world.snapshot(), robot.t)
            pilot.saw(0.0, 0.35)
            pilot.drive(robot.t)

    def test_floor_bands_become_columns(self):
        bands = [{"bearing_deg": 50 - 4 * i, "cm": 40.0 if i == 0 else None} for i in range(24)]
        bearings, dist = P.floor_columns(bands)
        self.assertEqual(dist.shape, (1, 8))
        self.assertAlmostEqual(dist[0, -1], 0.4)                    # left is the last column, as in training
        self.assertTrue(np.isnan(dist[0, :-1]).all() and bearings[0, -1] > 0)
        self.assertIsNone(P.floor_columns(None))


class DriveInTheMapTest(unittest.TestCase):

    def test_drives_are_counted_and_end_without_updates(self):
        pose = DeadReckoning()
        pose.on_yaw(0.0)
        for k in range(11):
            pose.on_drive(1.0, k * 0.2)
        self.assertAlmostEqual(pose.y, 2 * DRIVE_CM_S, places=3)
        pose.advance(10.0)
        self.assertAlmostEqual(pose.y, 2.6 * DRIVE_CM_S, places=3)
        pose.on_drive(-0.5, 10.0)
        pose.on_motion({"status": "idle", "command_id": "d"}, 10.2)
        pose.advance(20.0)
        self.assertAlmostEqual(pose.y, 2.5 * DRIVE_CM_S, places=3)


if __name__ == "__main__":
    unittest.main()
