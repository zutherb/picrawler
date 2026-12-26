"""Missions driven by the learned policies (learned_locomotion/goto and its siblings).

A mission says what to do and when it is done; with a policy it no longer
sends one short walk or turn at a time but a speed and turn rate at every
tick (agent/drive). The rules in missions.py stay as they are and take over
whenever driving is not possible: the gait is "classic", numpy or the
policy file is missing.

    equip = Pilots().equip          # MissionRunner(equip=...)

Pilot turns the robot's messages into the observation the policies were
trained on. Every sensor may be missing. When the robot does not get
anywhere although it wants to, the unstick policy takes over until it is
free again.
"""
import collections
import math
import os

from learned_locomotion import common
from learned_locomotion.goto import contract as C
from learned_locomotion.goto.world import COLUMNS, ROBOT_R
from learned_locomotion.unstick.world import AHEAD_M, AWAY_M

import numpy as np

from .missions import (DRIVING_GAITS, SETTLE_S, FollowMission, GoToRoomMission, MissionResult, MissionStatus,
                       PatrolMission, SearchObjectMission, position, running, spoken_label)

POLICIES = os.path.join(os.path.dirname(os.path.abspath(common.__file__)), "policies")
FLOOR_FRESH_S = 1.5
NO_CAMERA_S = 5.0
LOST_S = 30.0               # target not seen for this long
STEADY = 3                  # search: seen in this many pictures running
# Search without IMU: first once around in one direction. The policy only guesses its turns then and
# swept to and fro on one spot of the real room (2026-12-25). In simulated rooms without IMU and floor
# columns, on soft servos (120 each): found 57 -> 66 %, falls 18 -> 10 %.
LOOK_ROUND_S = 20.0         # the robot turns about 12 deg/s, the camera sees 102 deg
LOOK_ROUND = (0.0, 0.95)
NO_GAIN_S = 40.0            # route: no closer to the room for this long
STUCK_S = 4.0               # wanting to move this long without anything changing
UNSTICK_S = 40.0
YES, NO, ZERO = np.ones(1, bool), np.zeros(1, bool), np.zeros(1)


class Pilot:
    """One policy at the wheel: feed() the world, saw() the target, then drive()."""

    def __init__(self, policy, unstick=None):
        self.policy, self.unstick = policy, unstick
        self.tracker = C.Tracker(1, COLUMNS)
        self.action = np.zeros((1, 2))
        self.sonar = collections.deque(maxlen=3)
        self.floor_at = None
        self.started = False
        self.recent = collections.deque(maxlen=int(STUCK_S / C.DT))     # (vx, wz, gyro or None, sonar or None)
        self.escape = None                                              # (tracker, until) while getting free

    def feed(self, world, now):
        """The sensors, once per tick and before saw()."""
        gyro, cm = world.gyro_z, world.distance_cm
        self.gyro, self.imu_ok = np.array([gyro or 0.0]), np.array([gyro is not None])
        if cm is None:
            self.sonar.clear()
        else:
            self.sonar.append(min(cm / 100.0, 3.0))
        self.sonar_ok = np.array([cm is not None])
        self.ahead = np.array([float(np.median(self.sonar)) if self.sonar else 0.0])
        fresh = world.floor_at is not None and now - world.floor_at <= FLOOR_FRESH_S
        columns = floor_columns(world.floor) if fresh and world.floor_at != self.floor_at else None
        self.floor_ok = np.array([fresh])
        for tracker in self._trackers():
            if self.started:
                tracker.moved(self.action, self.gyro, self.imu_ok)
            if columns is not None:
                tracker.saw_floor(*columns)
            tracker.heard(self.ahead, self.sonar_ok)
        if columns is not None:
            self.floor_at = world.floor_at
        self.started = True

    def _trackers(self):
        return [self.tracker] + ([self.escape[0]] if self.escape else [])

    def saw(self, bearing_deg, dist_m=None, height=0.0):
        self.tracker.saw(YES, np.radians([bearing_deg]), np.array([dist_m or 0.0]), YES if dist_m is not None else NO,
                         np.array([height]))

    def lost_for(self):
        return float(self.tracker.age[0])

    def bearing_deg(self):
        x, y = self.tracker.target[0]
        return math.degrees(math.atan2(y, x))

    def drive(self, now):
        """(vx, wz) until the next tick."""
        policy, tracker = self.policy, self.tracker
        if self.escape is None and self.unstick is not None and self.stuck():
            tracker = C.Tracker(1, COLUMNS)
            tracker.heard(self.ahead, self.sonar_ok)
            tracker.target[:] = (ROBOT_R, 0.0)              # the place to get away from
            self.escape = (tracker, now + UNSTICK_S)
        if self.escape is not None:
            tracker, until = self.escape
            away = float(np.hypot(*tracker.target[0]))
            free = tracker._corridor(ZERO)[0] * C.RANGE_M
            if (away > AWAY_M and free > AHEAD_M) or now > until:
                self.escape = None
                self.recent.clear()
                tracker = self.tracker
            else:
                policy = self.unstick
                x, y = tracker.target[0]
                tracker.saw(YES, np.arctan2([y], [x]), np.array([away]), YES, ZERO)
        cmd = policy(tracker.observe(self.ahead, self.sonar_ok, self.gyro, self.imu_ok, self.floor_ok))
        return self.go(float(cmd[0, 0]), float(cmd[0, 1]))

    def go(self, vx, wz):
        """(vx, wz), remembered as what is walked until the next tick."""
        # the body slows down before an obstacle; the memory must count what is really walked
        self.action = np.array([[common.effective_vx(vx, min(1.0, self.ahead[0]) if self.sonar_ok[0] else None), wz]])
        self.recent.append((vx, wz, float(self.gyro[0]) if self.imu_ok[0] else None,
                            float(self.ahead[0]) if self.sonar_ok[0] else None))
        return vx, wz

    def stuck(self):
        """It wants to move, and for STUCK_S neither the echo nor the IMU noticed anything."""
        if len(self.recent) < self.recent.maxlen:
            return False
        vx, wz, gyro, sonar = zip(*self.recent)
        if None not in gyro and min(abs(np.mean(wz)), np.min(np.abs(wz)) * 2) > 0.4:
            return bool(abs(np.mean(gyro)) < 0.2 * abs(C.yaw_rate(np.mean(wz))))
        if None in sonar or np.mean(vx) < 0.3 or np.max(np.abs(wz)) > 0.5:
            return False
        behind_target = self.lost_for() < 1.0 and abs(self.bearing_deg()) < 30      # walks as fast as they do
        return max(sonar) - min(sonar) < 0.03 and np.median(sonar) < (0.15 if behind_target else 0.4)


def floor_columns(bands):
    """sensor/vision/floor bands -> (bearings, distances) as in training: the nearest edge per column, nan = free."""
    bands = [b for b in bands or () if isinstance(b, dict) and _number(b.get("bearing_deg"))]
    if len(bands) < COLUMNS:
        return None
    bands.sort(key=lambda b: b["bearing_deg"])
    bearings, dist = [], []
    for group in np.array_split(np.arange(len(bands)), COLUMNS):
        cms = [bands[i]["cm"] / 100.0 for i in group if _number(bands[i].get("cm"))]
        bearings.append(math.radians(np.mean([bands[i]["bearing_deg"] for i in group])))
        dist.append(min(cms) if cms and min(cms) < C.RANGE_M else np.nan)
    return np.array([bearings]), np.array([dist])


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class Driven:
    """A mission of missions.py (`rules`) at the wheel of a policy.

    goal() reports the target to the pilot and returns a MissionResult when
    the mission is over."""

    def __init__(self, rules, pilot):
        self.rules, self.pilot = rules, pilot
        self.name, self.label, self.t = rules.name, getattr(rules, "label", None), rules.t
        self.max_duration_s = rules.max_duration_s
        if hasattr(rules, "max_steps"):
            self.max_steps = rules.max_steps
        self.started_at = None
        self.camera_at = None
        self.frame_at = None
        self.by_rules = False               # for good: no changing back in the middle

    def tick(self, world, now):
        if self.started_at is None:
            self.started_at = self.camera_at = now
        self.by_rules |= world.gait not in DRIVING_GAITS
        if self.by_rules:
            return self.rules.tick(world, now)
        self.pilot.feed(world, now)
        return self.goal(world, now) or running(drive=self.steer(now))

    def steer(self, now):
        return self.pilot.drive(now)

    def goal(self, world, now):
        raise NotImplementedError

    def end(self, status, key, **fmt):
        return MissionResult(status, reason=self.t[key] % fmt if fmt else self.t[key])

    def look(self, world, now):
        """The target's detection from a new picture; False: a new picture without it, None: no new one."""
        if world.detections is None or world.detections_at == self.frame_at:
            return None
        self.frame_at = self.camera_at = world.detections_at
        found = [o for o in world.detections if isinstance(o, dict) and o.get("label") == self.label
                 and _number(o.get("score")) and o["score"] >= self.rules.min_score and _number(o.get("bearing_deg"))]
        return self.pick(found) or False

    def pick(self, found):
        return max(found, key=lambda o: o["score"]) if found else None

    def report(self, seen):
        """Tell the pilot; returns the arguments C.arrived wants about the target."""
        box, cm = seen.get("box"), seen.get("floor_cm")
        height = float(box[3] - box[1]) if isinstance(box, (list, tuple)) and len(box) == 4 else 0.0
        self.pilot.saw(seen["bearing_deg"], cm / 100.0 if _number(cm) else None, height)
        return YES, np.radians([seen["bearing_deg"]]), np.array([cm / 100.0 if _number(cm) else 0.0]), np.array([_number(cm)])

    def no_camera(self, now):
        return now - self.camera_at > NO_CAMERA_S


class DrivenToTarget(Driven):
    """come_here and follow."""

    def __init__(self, rules, pilot):
        super().__init__(rules, pilot)
        if rules.last_bearing is not None:                  # who beckoned
            pilot.saw(rules.last_bearing)

    def pick(self, found):
        if found and self.pilot.lost_for() < C.FORGET_S:
            self.rules.last_bearing = self.pilot.bearing_deg()
        return self.rules.pick(found)

    def goal(self, world, now):
        if self.rules.stay and now - self.started_at >= self.rules.duration_s:
            return self.end(MissionStatus.DONE, "follow_done")
        seen = self.look(world, now)
        if seen:
            self.seen_at = now
            target = self.report(seen)
            if not self.rules.stay and C.arrived(*target, self.pilot.ahead, self.pilot.sonar_ok)[0]:
                return self.end(MissionStatus.DONE, "arrived")
        if self.no_camera(now):
            return self.end(MissionStatus.FAILED, "no_camera")
        if now - getattr(self, "seen_at", self.started_at) > LOST_S:
            return self.end(MissionStatus.FAILED, "lost_person" if self.label == "person" else "lost",
                            label=spoken_label(self.label, self.rules.language))
        return None


REJECTED_S = 5.0           # after a "no" of the second look: drive on without believing the detector


class DrivenSearch(Driven):

    streak = 0
    look_at = None                          # standing still for the second look until then
    reject_until = float("-inf")

    def steer(self, now):
        if now - self.started_at < LOOK_ROUND_S and not self.pilot.imu_ok[0] and self.pilot.lost_for() >= C.FORGET_S:
            return self.pilot.go(*LOOK_ROUND)
        return super().steer(now)

    def goal(self, world, now):
        label = spoken_label(self.label, self.rules.language)
        seen = self.look(world, now)
        if self.look_at is not None:
            return self.second_look(now)
        if now < self.reject_until:
            seen = seen and False           # None stays: no new picture
        if seen is not None:
            self.streak = self.streak + 1 if seen else 0
        if seen:
            self.report(seen)
            if self.streak >= STEADY:
                if self.rules.unsure(seen):
                    self.look_at, self.doubt = now + SETTLE_S, seen
                    return running(drive=(0.0, 0.0))
                box = seen.get("box")
                where = self.t["where"][position(box)[0]] if isinstance(box, (list, tuple)) and len(box) == 4 else ""
                return self.end(MissionStatus.DONE, "found", label=label, where=where)
        if self.no_camera(now):
            return self.end(MissionStatus.FAILED, "no_camera")
        if now - self.started_at > self.max_duration_s - 10.0:
            return self.end(MissionStatus.FAILED, "not_found", label=label)
        return None


    def second_look(self, now):
        """Stand, ask the vision language model, then end the mission or drive on."""
        if self.rules._asked is None:
            if now >= self.look_at:
                self.rules.ask(now, self.doubt)
            return running(drive=(0.0, 0.0))
        answer = self.rules.answer(now)
        if answer == "wait":
            return running(drive=(0.0, 0.0))
        self.look_at = None
        if answer is False:
            self.streak, self.reject_until = 0, now + REJECTED_S
            return None
        return self.rules.found(self.doubt)


class DrivenPatrol(Driven):

    def goal(self, world, now):
        if now - self.started_at >= self.rules.duration_s:
            return self.end(MissionStatus.DONE, "patrol_done")
        return None


class DrivenRoute(Driven):
    """go_to_room: drives while the mapper names a way point; looking around,
    arriving and giving up stay with the rules."""

    route_at = best = best_at = None

    def goal(self, world, now):
        r = world.route
        if r is None or r.get("status") != "target":
            result = self.rules.tick(world, now)
            return result if result.action or result.status is not MissionStatus.RUNNING else running(drive=(0.0, 0.0))
        remaining = r.get("remaining_cm")
        if _number(remaining) and (self.best is None or remaining < self.best - 5.0):
            self.best, self.best_at = remaining, now
        if self.best_at is not None and now - self.best_at > NO_GAIN_S:
            return self.end(MissionStatus.FAILED, "go_room_stuck", room=self.label)
        if world.route_at != self.route_at and _number(r.get("bearing_deg")) and _number(r.get("distance_cm")):
            self.route_at = world.route_at
            self.pilot.saw(r["bearing_deg"], r["distance_cm"] / 100.0)
        return None


class Pilots:
    """The policies by name, loaded once; equip() puts one at the wheel of a mission."""

    def __init__(self, folder=POLICIES, log=print):
        self.folder, self.log = folder, log
        self.loaded = {}

    def policy(self, name):
        if name not in self.loaded:
            try:
                self.loaded[name] = C.Policy(os.path.join(self.folder, name + ".npz"))
            except (OSError, ValueError, KeyError) as e:
                self.log("agent: no %s policy, the rules walk (%s)" % (name, e))
                self.loaded[name] = None
        return self.loaded[name]

    def equip(self, mission):
        if isinstance(mission, FollowMission):
            name, driven = "follow" if mission.stay else "goto", DrivenToTarget
        else:
            name, driven = {SearchObjectMission: ("search", DrivenSearch), PatrolMission: ("roam", DrivenPatrol),
                            GoToRoomMission: ("route", DrivenRoute)}.get(type(mission), (None, None))
        if getattr(mission, "by_eyes", False):
            name = None                     # it has to stand still for every look
        policy = self.policy(name) if name else None
        return driven(mission, Pilot(policy, self.policy("unstick"))) if policy else mission
