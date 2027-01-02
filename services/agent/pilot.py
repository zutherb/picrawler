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
import dataclasses
import math
import os

from learned_locomotion import common
from learned_locomotion.goto import contract as C
from learned_locomotion.goto.world import COLUMNS, ROBOT_R
from learned_locomotion.unstick.world import AHEAD_M, AWAY_M

import numpy as np

from .missions import (DRIVING_GAITS, SETTLE_S, FollowMission, GoToRoomMission, MissionResult, MissionStatus,
                       PatrolMission, SearchObjectMission, position, running, spoken_label, way_left)

POLICIES = os.path.join(os.path.dirname(os.path.abspath(common.__file__)), "policies")
FLOOR_FRESH_S = 1.5
NO_CAMERA_S = 5.0
LOST_S = 45.0               # target not seen for this long
# Somebody went around a corner: the route policy walks to where they were seen last, then the
# robot turns to the side they went to. The follow policy only turned on the spot.
CHASE_AFTER_S, CHASE_S = 1.5, 35.0
CHASE_NEAR_M = 0.25         # there
CHASE_TURN_S = 12.0
STEADY = 3                  # search: seen in this many pictures running
# Search without IMU: first once around in one direction. The policy only guesses its turns then and
# swept to and fro on one spot of the real room (2026-12-25). In simulated rooms without IMU and floor
# columns, on soft servos (120 each): found 57 -> 66 %, falls 18 -> 10 %.
LOOK_ROUND_S = 20.0         # the robot turns about 12 deg/s, the camera sees 102 deg
LOOK_ROUND = (0.0, 0.95)
# Search with a map: not found where it is, so through the other rooms, the nearest first
HERE_S = 25.0               # looking around in one room
NO_WAY_S = 8.0              # no way to a room for this long: the next one
SEARCH_HOME_S = 480.0       # the whole home instead of the rules' 240 s
NO_GAIN_S = 40.0            # route: no closer to the room for this long
STUCK_S = 4.0               # wanting to move this long without anything changing
UNSTICK_S = 40.0
# Turned this far within CIRCLE_S and hardly gone ahead: what the camera reports turns along with the robot, so it
# is no furniture (patrol, 2027-01-02: 56 s on the spot, the echo free up to 2 m). Two wrong columns at the picture's
# edge are enough for that. Then the echo drives alone for a while.
CIRCLE_RAD, CIRCLE_S, CIRCLE_AHEAD_M, ECHO_ONLY_S = math.radians(300.0), 30.0, 0.5, 20.0
TURN_FREE = 0.6             # turn rate on the spot once it is far enough away
# Standing up takes 5 s, without an echo or the IMU noticing anything: that looked stuck, and come_here began by
# backing away for 14 s (2027-01-02). Longer than this it is something else, a wall right ahead for instance.
STAND_UP_S = 12.0
# Follow keeps to the person better with the echo alone: 57 % of 120 walks through random flats instead of
# 35 % with depth columns, but touches things in 62 % instead of 39 %. The way around a corner has them.
# come_here too: with anything reported nearer than about 85 cm around it the goto policy walks backward in a circle,
# on the robot for 35 s (2027-01-02). Turning to find the person and steady() do not need it to look around.
WITHOUT_COLUMNS = ("follow", "goto")
TURN_ROUND_S = 30.0         # come_here with nobody in view: once around on the spot, toward the side they were seen last
REPORT_S = 5.0              # a line in the log about what the mission drives by
# The follow policy turned at full rate until the person was past the middle, on the robot (2027-01-02) as in MuJoCo:
# 24 changes of direction a minute. So while the person is in view the turn is the simplest thing that
# works, toward them and the softer the nearer to the middle, and the depth columns only push it off furniture.
# Numbers: learned_locomotion/follow/README.md.
STEADY_S = 1.5              # seen at most this long ago
STEADY_DEG = 20.0           # from here on the full turn rate
STEADY_LEAD_S = 0.3         # the body still turns this long
PUSH, PUSH_M, PUSH_DEG = 1.5, 0.45, 100.0
PERSON_DEG, PERSON_M = 15.0, 0.3        # what the columns see there is the person
KEEP_M = 0.45               # an echo this near from the person: no step further
# ... unless the camera sees the person clearly behind it: then it is furniture or a door frame. The robot stood before one
# for half a minute with the person in view (2027-01-02); after BLOCKED_S the route policy walks around it.
BEHIND_M, BLOCKED_S, AROUND_S = 0.35, 2.0, 12.0
YES, NO, ZERO = np.ones(1, bool), np.zeros(1, bool), np.zeros(1)


class Pilot:
    """One policy at the wheel: feed() the world, saw() the target, then drive()."""

    def __init__(self, policy, unstick=None, columns=True, steady=False):
        self.policy, self.unstick, self.columns = policy, unstick, columns
        self.around = C.Tracker(1, COLUMNS) if steady else None     # steady(): what the columns see, kept from the policy
        self.around_at = None
        self.tracker = C.Tracker(1, COLUMNS)
        self.action = np.zeros((1, 2))
        self.sonar = collections.deque(maxlen=3)
        self.floor_at = None
        self.started = False
        self.began = None
        self.recent = collections.deque(maxlen=int(STUCK_S / C.DT))     # (vx, wz, gyro or None, sonar or None)
        self.escape = None                                              # (tracker, until) while getting free
        self.escape_since = None
        self.circle = collections.deque(maxlen=int(CIRCLE_S / C.DT))    # (turned rad, ahead m) per tick
        self.echo_only_until = float("-inf")
        self.turn_free = None                                           # +1 left, -1 right: chosen once per escape

    def feed(self, world, now):
        """The sensors, once per tick and before saw()."""
        self.began = now if self.began is None else self.began
        if world.walking is False and now - self.began < STAND_UP_S:
            self.action = np.zeros((1, 2))
            self.recent.clear()
        gyro, cm = world.gyro_z, world.distance_cm
        self.gyro, self.imu_ok = np.array([gyro or 0.0]), np.array([gyro is not None])
        if cm is None:
            self.sonar.clear()
        else:
            self.sonar.append(min(cm / 100.0, 3.0))
        self.sonar_ok = np.array([cm is not None])
        self.ahead = np.array([float(np.median(self.sonar)) if self.sonar else 0.0])
        self._circling(now)
        fresh = self.columns and now >= self.echo_only_until and world.floor_at is not None and now - world.floor_at <= FLOOR_FRESH_S
        columns = floor_columns(world.floor) if fresh and world.floor_at != self.floor_at else None
        self.floor_ok = np.array([fresh])
        if self.around is not None:
            self._look_around(world, now)
        for tracker in self._trackers():
            if self.started:
                tracker.moved(self.action, self.gyro, self.imu_ok)
            if columns is not None:
                tracker.saw_floor(*columns)
            tracker.heard(self.ahead, self.sonar_ok)
        if columns is not None:
            self.floor_at = world.floor_at
        self.started = True

    def _circling(self, now):
        if not self.columns or not self.started:
            return
        vx, wz = self.action[0]
        turned = self.gyro[0] if self.imu_ok[0] else float(np.ravel(C.yaw_rate(np.array([wz])))[0])
        self.circle.append((turned * C.DT, vx * C.VX_GAIN * C.DT))
        turned, ahead = np.sum(self.circle, axis=0)
        if abs(turned) > CIRCLE_RAD and ahead < CIRCLE_AHEAD_M and now >= self.echo_only_until:
            print("agent: turning in circles, driving by the echo alone for %.0f s (%s)" % (ECHO_ONLY_S, self.sensors()), flush=True)
            self.echo_only_until = now + ECHO_ONLY_S
            self.circle.clear()
            for tracker in self._trackers():
                tracker.cloud[:] = np.nan

    def _look_around(self, world, now):
        if self.started:
            self.around.moved(self.action, self.gyro, self.imu_ok)
        if world.floor_at is not None and now - world.floor_at <= FLOOR_FRESH_S and world.floor_at != self.around_at:
            self.around_at, columns = world.floor_at, floor_columns(world.floor)
            if columns is not None:
                self.around.saw_floor(*columns)
        self.around.heard(self.ahead, self.sonar_ok)

    def steady(self, vx):
        """(vx, wz) toward the target in view instead of the policy's turn, see STEADY_S."""
        bearing, far = self.bearing_deg(), float(np.hypot(*self.tracker.target[0]))
        turning = float(self.gyro[0]) if self.imu_ok[0] else float(C.yaw_rate(self.action[0, 1]))
        wz = np.clip((bearing - math.degrees(turning) * STEADY_LEAD_S) / STEADY_DEG, -1.0, 1.0)
        x, y = self.around.cloud[0].reshape(-1, 2).T
        d, side = np.hypot(x, y), np.degrees(np.arctan2(y, x))              # nan: nothing seen, never near
        near = (d < PUSH_M) & (np.abs(side) < PUSH_DEG) & ~((np.abs(side - bearing) < PERSON_DEG) & (d > far - PERSON_M))
        left, right = (float((1.0 - d[near & s] / PUSH_M).max(initial=0.0)) for s in (side > 0, side <= 0))
        if self.sonar_ok[0] and self.ahead[0] < KEEP_M and abs(bearing) < PERSON_DEG:
            vx = min(vx, 0.0)
        return vx, float(np.clip(wz + PUSH * (right - left), -1.0, 1.0))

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
            self.escape, self.escape_since, self.turn_free = (tracker, now + UNSTICK_S), now, None
            print("agent: stuck (%s), getting free" % self.sensors(), flush=True)
        if self.escape is not None:
            tracker, until = self.escape
            away = float(np.hypot(*tracker.target[0]))
            free = tracker._corridor(ZERO)[0] * C.RANGE_M
            if (away > AWAY_M and free > AHEAD_M) or now > until:
                self.escape = None
                print("agent: %s after %.0f s (%s)" % ("still stuck" if now > until else "free", now - self.escape_since,
                                                       self.sensors()), flush=True)
                self.recent.clear()
                tracker = self.tracker
            else:
                policy = self.unstick
                x, y = tracker.target[0]
                tracker.saw(YES, np.arctan2([y], [x]), np.array([away]), YES, ZERO)
        cmd = policy(tracker.observe(self.ahead, self.sonar_ok, self.gyro, self.imu_ok, self.floor_ok))
        vx, wz = float(cmd[0, 0]), float(cmd[0, 1])
        if self.escape is not None and vx < 0 and away > AWAY_M and self.sonar_ok[0] and self.ahead[0] > AHEAD_M:
            # Far enough, and the echo is free: no more backing into what nobody sees. What is left beside
            # the way (2027-01-02: 15 s further back between two boxes) is a matter of turning.
            left, right = np.split(tracker.sectors()[0], 2)[::-1]
            self.turn_free = self.turn_free or (1.0 if left.mean() >= right.mean() else -1.0)
            vx, wz = 0.0, self.turn_free * TURN_FREE
        if self.around is not None and self.escape is None and self.lost_for() < STEADY_S:
            vx, wz = self.steady(vx)
        return self.go(vx, wz)

    def sensors(self):
        """What the last decision was made by, for the log."""
        vx, wz = self.action[0]
        seen = "target %+.0f deg %.1f m, seen %.1f s ago" % (self.bearing_deg(), np.hypot(*self.tracker.target[0]), self.lost_for()) \
            if self.lost_for() < C.FORGET_S else "no target"
        near = [float(np.min(t.sectors())) for t in (self.tracker, self.around) if t is not None]
        return "vx %.2f wz %.2f, %s, echo %s, nearest %.2f m, IMU %s" % (
            vx, wz, seen, "%.2f m" % self.ahead[0] if self.sonar_ok[0] else "none", min(near), "on" if self.imu_ok[0] else "off")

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
        self.reported_at = None

    def tick(self, world, now):
        if self.started_at is None:
            self.started_at = self.camera_at = now
        self.by_rules |= world.gait not in DRIVING_GAITS
        if self.by_rules:
            return self.rules.tick(world, now)
        self.pilot.feed(world, now)
        over = self.goal(world, now)
        if over:
            return over
        drive = self.steer(now)
        if self.reported_at is None or now - self.reported_at >= REPORT_S:
            self.reported_at = now
            print("agent: %s: %s" % (self.name, self.pilot.sensors()), flush=True)
        return running(drive=drive)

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

    blocked_at = around = None              # something between: since when; (the pilot around it, until)
    far = ()                                # the last distances to the person, they jump
    chase = None                            # (the pilot on the way to the last place, until)
    turn_until = None
    chased = False
    side = 1.0                              # they went to the left (1) or right (-1)

    def __init__(self, rules, pilot, route=None):
        super().__init__(rules, pilot)
        self.route = route                  # makes the pilot for the chase
        if rules.last_bearing is not None:                  # who beckoned
            pilot.saw(rules.last_bearing)

    def steer(self, now):
        vx, wz = self._steer(now)
        if not self.rules.stay and vx < 0 and self.pilot.escape is None and self.chase is None:
            return self.pilot.go(0.0, wz)           # come here: never away from them
        return vx, wz

    def _steer(self, now):
        lost, tracker = self.pilot.lost_for(), self.pilot.tracker
        if not self.rules.stay and lost >= CHASE_AFTER_S \
                and now - getattr(self, "seen_at", self.started_at) < TURN_ROUND_S:
            return self.pilot.go(0.0, LOOK_ROUND[1] * self.side)       # who calls stays where they are
        if lost < CHASE_AFTER_S or self.route is None:
            self.chase, self.turn_until, self.chased = None, None, False
            return self.go_around(now) or super().steer(now)
        self.blocked_at = self.around = None
        if self.chase is None and self.turn_until is None and not self.chased:
            self.chased = True
            if lost < C.FORGET_S and tracker.known[0]:
                pilot = self.route()
                pilot.feed(self.world, now)
                x, y = tracker.target[0]
                pilot.saw(math.degrees(math.atan2(y, x)), math.hypot(x, y))
                self.chase = (pilot, now + CHASE_S)
        if self.chase is not None:
            pilot, until = self.chase
            x, y = pilot.tracker.target[0]
            if math.hypot(x, y) > CHASE_NEAR_M and now < until:
                if pilot.lost_for() >= 1.0:                     # as often as the map would say it
                    pilot.saw(math.degrees(math.atan2(y, x)), math.hypot(x, y))
                drive = pilot.drive(now)
                self.pilot.action = pilot.action                # the memory of the other one goes along
                return drive
            self.chase, self.turn_until = None, now + CHASE_TURN_S
        if self.turn_until is not None:
            if now < self.turn_until:
                return self.pilot.go(0.0, 0.8 * self.side)
            self.turn_until = None
        return super().steer(now)

    def go_around(self, now):
        """The route policy's drive while something stands between the robot and the person in view, else None."""
        pilot = self.pilot
        x, y = pilot.tracker.target[0]
        far = float(np.median(self.far)) if len(self.far) >= 3 else 0.0
        between = self.rules.stay and self.route is not None and pilot.sonar_ok[0] and pilot.ahead[0] < KEEP_M \
            and far > pilot.ahead[0] + BEHIND_M and abs(pilot.bearing_deg()) < PERSON_DEG
        if self.around is None:
            self.blocked_at = (self.blocked_at or now) if between else None
            if not between or now - self.blocked_at < BLOCKED_S:
                return None
            print("agent: something stands between, walking around it (%s)" % pilot.sensors(), flush=True)
            self.around = (self.route(), now + AROUND_S)
            self.around[0].feed(self.world, now)
        way, until = self.around
        if now > until or far < KEEP_M + BEHIND_M:
            self.blocked_at = self.around = None
            return None
        bearing = math.atan2(y, x)
        way.saw(math.degrees(bearing), far)
        drive = way.drive(now)
        pilot.action = way.action
        return drive

    def pick(self, found):
        if found and self.pilot.lost_for() < C.FORGET_S:
            self.rules.last_bearing = self.pilot.bearing_deg()
        return self.rules.pick(found)

    def goal(self, world, now):
        self.world = world
        for other in (self.chase, self.around):
            if other is not None:
                other[0].feed(world, now)
        if self.rules.stay and now - self.started_at >= self.rules.duration_s:
            return self.end(MissionStatus.DONE, "follow_done")
        seen = self.look(world, now)
        if seen:
            self.seen_at = now
            before, bearing = self.pilot.bearing_deg() if self.pilot.lost_for() < 1.5 else None, seen["bearing_deg"]
            if before is not None and abs(bearing - before) > 3.0:
                self.side = 1.0 if bearing > before else -1.0
            elif abs(bearing) > 25.0:
                self.side = 1.0 if bearing > 0 else -1.0
            target = self.report(seen)
            if target[3][0]:
                self.far = (self.far + (float(target[2][0]),))[-7:]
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
    leg = leg_pilot = None                  # the room it walks to, and the route policy at the wheel until then
    been = ()                               # rooms done
    here_since = None
    look_at = None                          # standing still for the second look until then
    reject_until = float("-inf")

    def __init__(self, rules, pilot, route=None):
        super().__init__(rules, pilot)
        self.route = route                  # makes the pilot for a leg; None: stays without the map

    def tick(self, world, now):
        result = super().tick(world, now)
        if self.leg is None or result.status is not MissionStatus.RUNNING or self.by_rules:
            return result
        return dataclasses.replace(result, room=self.leg)

    def steer(self, now):
        if self.leg_pilot is not None:
            drive = self.leg_pilot.drive(now)
            self.pilot.action = self.leg_pilot.action           # its memory goes along
            return drive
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
        if self.look_at is None:
            self.through_the_home(world, now)
        if seen:
            self.report(seen)
            if self.leg_pilot is not None:                  # there it is: no need to go on to the room
                self.leg = self.leg_pilot = None
                self.here_since = now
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

    def through_the_home(self, world, now):
        """Looked around long enough here: on to the next room the map knows."""
        known = world.rooms or {}
        rooms = {r["name"]: r for r in known.get("rooms") or () if isinstance(r, dict) and _number(r.get("x_cm"))
                 and _number(r.get("y_cm")) and isinstance(r.get("name"), str)}
        if self.route is None or not known.get("usable") or len(rooms) < 2:
            self.leg = self.leg_pilot = None
            return
        self.extended, self.max_duration_s = True, SEARCH_HOME_S
        if self.leg_pilot is not None:
            self.leg_pilot.feed(world, now)
            r = world.route if world.route_at != self.route_at and (world.route or {}).get("room") == self.leg else None
            if r is not None:
                self.route_at = world.route_at
                if r.get("status") == "target" and _number(r.get("bearing_deg")) and _number(r.get("distance_cm")):
                    self.leg_pilot.saw(r["bearing_deg"], r["distance_cm"] / 100.0)
                    self.way_at = now
                    left = way_left(r)
                    if _number(left) and left < self.nearest - 5.0:
                        self.nearest, self.nearer_at = left, now
            if (r or {}).get("status") != "arrived" and now - self.way_at <= NO_WAY_S and now - self.nearer_at <= NO_GAIN_S:
                return
            self.leg = self.leg_pilot = None                # there, or no way to it
            self.here_since = now
            self.pilot.tracker.reset(YES)
            return
        if self.here_since is None:
            self.here_since = now
        if now - self.here_since < HERE_S or self.lost_sight_for() < 3.0:
            return
        at = rooms.get(known.get("current")) or rooms.get(self.been[-1] if self.been else None)
        if at is not None and at["name"] not in self.been:
            self.been += (at["name"],)
        left = [r for n, r in rooms.items() if n not in self.been]
        if not left:
            self.been, self.here_since = (), now            # once more, it may have been overlooked
            return
        x, y = (at["x_cm"], at["y_cm"]) if at else (left[0]["x_cm"], left[0]["y_cm"])
        room = min(left, key=lambda r: math.hypot(r["x_cm"] - x, r["y_cm"] - y))
        self.leg, self.leg_pilot = room["name"], self.route()
        self.leg_pilot.feed(world, now)
        self.been += (room["name"],)
        self.route_at, self.way_at, self.nearer_at, self.nearest = world.route_at, now, now, math.inf

    def lost_sight_for(self):
        return self.pilot.lost_for()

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
        remaining = way_left(r)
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
        if not policy:
            return mission
        pilot, route = Pilot(policy, self.policy("unstick"), name not in WITHOUT_COLUMNS, name in WITHOUT_COLUMNS), self.policy("route")
        if driven in (DrivenSearch, DrivenToTarget) and route:
            return driven(mission, pilot, lambda: Pilot(route, self.policy("unstick")))
        return driven(mission, pilot)
