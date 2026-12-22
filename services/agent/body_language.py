"""Body language from the vision service's keypoints (sensor/vision/pose). Pure logic.

The arbiter's gestures.py turns arm up and waving into actions right away;
what needs a mission or a spoken reply is found here, for the agent:

point     one straight arm held still below the head: where on the floor it
          points (robot frame), from where the person stands (vision adds
          it from the ankles) and how steeply the arm points down
beckon    a forearm folding in and out, hand below the shoulder ("komm her")
fall      the torso goes from upright to lying within FALL_WITHIN_S and stays
posture   standing / sitting / lying, reported when it changes and holds
facing    nose, both eyes and both shoulders seen: the person looks at the robot

Keypoints: 17 [x, y, score] in COCO order, x and y in 0..1 of the camera
frame (y down); `aspect` (width / height) turns them into true proportions.
Lengths are measured in shoulder widths, so the distance does not matter.
The person's left arm is on the camera's right.
"""
import collections
import math

POINT, BECKON, FALL, POSTURE = "point", "beckon", "fall", "posture"
STANDING, SITTING, LYING = "standing", "sitting", "lying"
NOSE, EYES = 0, (1, 2)
SHOULDERS, HIPS, KNEES = (5, 6), (11, 12), (13, 14)
ARMS = ((5, 7, 9), (6, 8, 10))     # shoulder, elbow, wrist: the person's left, right
MIN_SCORE = 0.3
MIN_SHOULDERS = 0.03               # in picture heights: too small or seen from the side
MIN_FRAMES = 3
GAP_S = 0.6                        # no usable frame for this long: start over

POINT_HOLD_S = 1.0                 # the arm held still this long
POINT_STRAIGHT_DEG = 150.0         # elbow angle at least this
POINT_REACH = 1.1                  # wrist at least this many shoulder widths from the shoulder
POINT_STILL = 0.35                 # the wrist moves less than this (shoulder widths)
POINT_UP_DEG = 25.0                # at most this far above level (higher: arm up, the arbiter's)
POINT_DOWN_DEG = 75.0              # at most this far down (lower: the arm hangs)
SHOULDER_HEIGHT_CM = 135.0         # an adult's shoulder above the floor
POINT_NEAR_CM, POINT_FAR_CM = 60.0, 300.0

BECKON_WINDOW_S = 2.0
BECKON_TURNS = 2                   # the elbow angle changes direction this often ...
BECKON_SWING_DEG = 35.0            # ... by at least this much

FALL_WITHIN_S = 2.0                # upright, then lying this soon after
FALL_HOLD_S = 1.5                  # and still lying this long
UPRIGHT_DEG, LYING_DEG = 30.0, 60.0    # torso from vertical
POSTURE_HOLD_S = 1.0
FACING_S = 2.0


def valid(keypoints):
    return (isinstance(keypoints, list) and len(keypoints) == 17
            and all(isinstance(p, list) and len(p) == 3
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in p) for p in keypoints))


def angle_deg(a, b, c):
    """Angle at b between b->a and b->c, in degrees."""
    v1, v2 = (a[0] - b[0], a[1] - b[1]), (c[0] - b[0], c[1] - b[1])
    n = math.hypot(*v1) * math.hypot(*v2)
    if n == 0:
        return 0.0
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / n))
    return math.degrees(math.acos(cos))


def turns(values, least):
    """How often a track changes direction, counting only swings of at least `least`."""
    count, direction, extreme = 0, 0, values[0]
    for value in values[1:]:
        if direction == 0:
            if abs(value - extreme) >= least:
                direction, extreme = (1 if value > extreme else -1), value
        elif (value - extreme) * direction >= 0:
            extreme = value
        elif abs(value - extreme) >= least:
            count, direction, extreme = count + 1, -direction, value
    return count


def point_target(person, side, down_deg):
    """Floor point (bearing_deg, distance_cm) in the robot's frame that an arm
    pointing sideways (camera's "left"/"right") and down_deg below level
    shows, for a person standing at person = {bearing_deg, floor_cm}; None
    when it is not known where the person stands.

    The arm is taken to point across the picture: how far towards or away
    from the camera it points cannot be told from one picture, and an arm
    that points mostly at or away from the camera is no pointing gesture
    (too short in the picture)."""
    if not isinstance(person, dict):
        return None
    bearing, floor = person.get("bearing_deg"), person.get("floor_cm")
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (bearing, floor)):
        return None
    reach = POINT_FAR_CM if down_deg < 8.0 else SHOULDER_HEIGHT_CM / math.tan(math.radians(down_deg))
    reach = max(POINT_NEAR_CM, min(POINT_FAR_CM, reach))
    ahead = floor * math.cos(math.radians(bearing))
    left = floor * math.sin(math.radians(bearing)) + (reach if side == "left" else -reach)
    return round(math.degrees(math.atan2(left, ahead)), 1), round(math.hypot(ahead, left), 1)


class BodyLanguage:

    def __init__(self):
        self.reset()

    def reset(self):
        self.seen_at = None
        self.arms = [collections.deque(), collections.deque()]      # (time, wrist x, wrist y, elbow angle)
        self.pointed = False                 # reported; the arm has to come down first
        self.beckoned = False
        self.torso = collections.deque()     # (time, degrees from vertical)
        self.fallen = False
        self.posture = None                  # reported posture
        self.candidate = None                # (posture, since)
        self.facing_at = None

    def facing(self, now):
        return self.facing_at is not None and now - self.facing_at <= FACING_S

    def feed(self, keypoints, now, aspect=16 / 9, person=None):
        """One frame -> list of events: {"event": point|beckon|fall|posture, ...}."""
        if self.seen_at is not None and now - self.seen_at > GAP_S:
            self.reset()
        if not valid(keypoints):
            return []
        pts = [(x * aspect, y, s) for x, y, s in keypoints]          # true proportions, in picture heights
        left, right = (pts[i] for i in SHOULDERS)
        width = math.hypot(left[0] - right[0], left[1] - right[1])
        if min(left[2], right[2]) < MIN_SCORE or width < MIN_SHOULDERS:
            return []
        self.seen_at = now
        events = []
        if all(pts[i][2] >= 0.5 for i in (NOSE,) + EYES) and min(left[0], right[0]) < pts[NOSE][0] < max(
                left[0], right[0]):
            self.facing_at = now
        events += self._arms(pts, width, now, person)
        events += self._body(pts, now)
        return events

    # --- arms ---

    def _arms(self, pts, width, now, person):
        head = min((pts[i][1] for i in (NOSE,) + EYES if pts[i][2] >= MIN_SCORE), default=None)
        candidates, events, any_up = [], [], False
        for side, track, (s, e, w) in zip(("left", "right"), self.arms, ARMS):
            shoulder, elbow, wrist = pts[s], pts[e], pts[w]
            if min(shoulder[2], elbow[2], wrist[2]) < MIN_SCORE:
                continue
            bend = angle_deg(shoulder, elbow, wrist)
            track.append((now, wrist[0], wrist[1], bend))
            while now - track[0][0] > max(BECKON_WINDOW_S, POINT_HOLD_S):
                track.popleft()
            dx, dy = wrist[0] - shoulder[0], wrist[1] - shoulder[1]
            reach = math.hypot(dx, dy) / width
            down = math.degrees(math.atan2(dy, abs(dx)))
            above_head = head is not None and wrist[1] < head
            pointing = (bend >= POINT_STRAIGHT_DEG and reach >= POINT_REACH and not above_head
                        and -POINT_UP_DEG <= down <= POINT_DOWN_DEG)
            any_up = any_up or pointing or wrist[1] < shoulder[1]
            if pointing and self._still(track, width, now):
                # the person's left arm is on the camera's right
                candidates.append(("right" if dx > 0 else "left", down))
            hip = pts[HIPS[0] if side == "left" else HIPS[1]]
            below_hip = hip[2] >= MIN_SCORE and wrist[1] > hip[1]
            if (not self.beckoned and wrist[1] >= shoulder[1] - 0.3 * width and not below_hip
                    and self._beckons(track, now)):
                self.beckoned = True
                events.append({"event": BECKON, "arm": side})
        if not any_up:
            self.pointed = False
        if self.beckoned and not any(self._swinging(t, now) for t in self.arms):
            self.beckoned = False                 # the hand rests: the next beckon counts again
        if len(candidates) == 1 and not self.pointed:
            self.pointed = True
            side, down = candidates[0]
            event = {"event": POINT, "side": side, "down_deg": round(down, 1)}
            target = point_target(person, side, down)
            if target:
                event["bearing_deg"], event["distance_cm"] = target
            events.append(event)
        return events

    @staticmethod
    def _still(track, width, now):
        recent = [(x, y) for at, x, y, _ in track if now - at <= POINT_HOLD_S]
        if len(recent) < MIN_FRAMES or now - track[0][0] < POINT_HOLD_S * 0.9:
            return False
        xs, ys = [p[0] for p in recent], [p[1] for p in recent]
        return max(max(xs) - min(xs), max(ys) - min(ys)) < POINT_STILL * width

    @staticmethod
    def _beckons(track, now):
        bends = [b for at, _, _, b in track if now - at <= BECKON_WINDOW_S]
        return len(bends) >= MIN_FRAMES * 2 and turns(bends, BECKON_SWING_DEG) >= BECKON_TURNS

    @staticmethod
    def _swinging(track, now):
        bends = [b for at, _, _, b in track if now - at <= BECKON_WINDOW_S]
        return len(bends) >= 2 and max(bends) - min(bends) >= BECKON_SWING_DEG

    # --- whole body ---

    def _body(self, pts, now):
        shoulders = [pts[i] for i in SHOULDERS]
        hips = [pts[i] for i in HIPS]
        if min(p[2] for p in shoulders + hips) < MIN_SCORE:
            return []
        sx, sy = sum(p[0] for p in shoulders) / 2, sum(p[1] for p in shoulders) / 2
        hx, hy = sum(p[0] for p in hips) / 2, sum(p[1] for p in hips) / 2
        tilt = math.degrees(math.atan2(abs(hx - sx), hy - sy)) if (hx, hy) != (sx, sy) else 0.0
        if hy < sy:
            tilt = 180.0 - tilt                                          # upside down counts as lying
        self.torso.append((now, tilt))
        while now - self.torso[0][0] > FALL_WITHIN_S + FALL_HOLD_S + 1.0:
            self.torso.popleft()
        events = []
        posture = self._posture(pts, tilt)
        if posture is not None:
            if self.candidate is None or self.candidate[0] != posture:
                self.candidate = (posture, now)
            elif now - self.candidate[1] >= POSTURE_HOLD_S and posture != self.posture:
                events.append({"event": POSTURE, "posture": posture, "was": self.posture})
                self.posture = posture
        if tilt < UPRIGHT_DEG:
            self.fallen = False
        elif not self.fallen and tilt >= LYING_DEG:
            lying_since = None
            for at, t in reversed(self.torso):
                if t < LYING_DEG:
                    break
                lying_since = at
            upright_before = [at for at, t in self.torso if t < UPRIGHT_DEG and lying_since is not None
                              and at < lying_since]
            if (lying_since is not None and now - lying_since >= FALL_HOLD_S and upright_before
                    and lying_since - upright_before[-1] <= FALL_WITHIN_S):
                self.fallen = True
                events.append({"event": FALL})
        return events

    @staticmethod
    def _posture(pts, tilt):
        if tilt >= LYING_DEG:
            return LYING
        if tilt > UPRIGHT_DEG:
            return None
        thighs = [(pts[h], pts[k]) for h, k in zip(HIPS, KNEES) if min(pts[h][2], pts[k][2]) >= MIN_SCORE]
        if not thighs:
            return None
        # thigh from level: about 90 standing, about 0 sitting (seen from the front it looks short instead)
        hip_y = sum(h[1] for h, _ in thighs) / len(thighs)
        knee_y = sum(k[1] for _, k in thighs) / len(thighs)
        shoulder_y = sum(pts[i][1] for i in SHOULDERS) / 2
        torso = hip_y - shoulder_y
        if torso <= 0:
            return None
        thigh = (knee_y - hip_y) / torso            # thigh height against torso height
        if thigh >= 0.6:
            return STANDING
        if thigh <= 0.35:
            return SITTING
        return None
