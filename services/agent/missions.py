"""Missions: multi-step tasks as deterministic state machines.

A brain (FunctionGemma, a larger model or the keyword fast path) starts a
mission with one macro tool call; from then on no model runs. The agent's
tick loop (agent.py, 5 Hz) hands the MissionRunner a WorldSnapshot; the
runner applies the guardrails and asks the active mission for its next
action, which goes to the arbiter as agent/goal.

Everything here is pure: no I/O, no sleeping, no clock of its own. Time
comes in as `now` (the World's monotonic clock), side effects go out
through the runner's injected callbacks. That makes every path testable.

Guardrails (MissionRunner.tick, before a mission is asked):
  - gamepad in use: cancelled at once (manual control wins)
  - battery below min_battery_percent or "critical", or the learned
    walking runtime (state/battery minutes_left) below min_battery_minutes:
    stop and fail
  - mission older than its time limit: stop and fail
  - busy gate: nothing new while the last action is still running
  - more than max_retries refusals or obstacle stops in a row: fail
  - more than its step limit of actions (its own max_steps, else the
    runner's, never above hard_max_steps): fail. An `extended` mission
    (explore_home) has its own time and step limits instead of the runner's.
With the policy gait some missions drive instead of stepping (pilot.py): their
results carry a speed and turn rate, sent on as agent/drive at every tick.
Any new command (speech, web, a new mission, cancel_mission, "Stopp")
cancels the running mission through MissionRunner.cancel().

Spoken texts come from TEXTS by language; the English table doubles as
the tool results for the model.
"""
import dataclasses
import enum
import math
import threading
import typing

from .world import position


class MissionStatus(enum.Enum):
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclasses.dataclass(frozen=True)
class MissionResult:
    status: MissionStatus
    action: typing.Optional[dict] = None      # {"name": "turn left", "steps": 2}
    reason: str = ""                           # spoken when the mission ends
    drive: typing.Optional[tuple] = None       # (vx, wz) in -1..1 instead of an action, until the next tick
    room: typing.Optional[str] = None          # the room the mapper shall show the way to meanwhile (map/route)


def running(action=None, drive=None, room=None):
    return MissionResult(MissionStatus.RUNNING, action, drive=drive, room=room)


@dataclasses.dataclass(frozen=True)
class WorldSnapshot:
    """What a mission may know about the robot at one moment."""
    now: float = 0.0
    body_online: bool = True
    arbiter_online: bool = True
    body_busy: bool = False                    # the body is running some command
    halted_at: typing.Optional[float] = None    # last stop by a person or a safety rule
    detections: typing.Optional[tuple] = None  # fresh detections, None = camera silent
    detections_at: typing.Optional[float] = None
    distance_cm: typing.Optional[float] = None  # fresh ultrasonic reading
    battery_percent: typing.Optional[float] = None
    battery_level: typing.Optional[str] = None  # ok | low | critical
    battery_minutes: typing.Optional[float] = None  # learned minutes left walking (state/battery)
    manual_active: bool = False                 # gamepad in use
    last_outcome: typing.Optional[tuple] = None  # (outcome, detail) of the mission's previous action
    frontier: typing.Optional[dict] = None       # fresh map/frontier from the mapper (explore_room)
    frontier_at: typing.Optional[float] = None
    route: typing.Optional[dict] = None          # fresh map/route from the mapper (go_to_room)
    route_at: typing.Optional[float] = None
    rooms: typing.Optional[dict] = None          # map/rooms: the named rooms, the current one, usable or not
    gait: typing.Optional[str] = None            # classic | policy (state/gait)
    gyro_z: typing.Optional[float] = None        # fresh IMU turn rate, rad/s, left positive
    walking: typing.Optional[bool] = None        # False: the drive was accepted, the robot is still standing up
    floor: typing.Optional[list] = None          # bands of the last sensor/vision/floor
    floor_at: typing.Optional[float] = None


class Mission(typing.Protocol):
    name: str

    def tick(self, world: WorldSnapshot, now: float) -> MissionResult: ...


# --- texts --------------------------------------------------------------------

TEXTS = {
    "de": {
        "scan_surroundings_started": "Ich schaue mich um.",
        "search_object_started": "Ich suche %(label)s.",
        "patrol_started": "Ich drehe eine Runde.",
        "follow_started": "Ich behalte %(label)s im Blick und laufe hinterher.",
        "follow_started_person": "Ich folge dir.",
        "come_here_started": "Ich komme.",
        "calibrate_step_started": "Ich messe meine Schrittlänge. Bitte nicht stören.",
        "explore_room_started": "Ich erkunde den Raum.",
        "explore_no_map": "Ich habe keine Karte, dafür brauche ich den Lagesensor.",
        "explore_done": "Der Raum ist erkundet, etwa %(m2)s Quadratmeter.",
        "explore_stuck": "Ich komme nicht weiter. Erkundet sind etwa %(m2)s Quadratmeter.",
        "explore_named_started": "Ich erkunde den Raum %(label)s.",
        "explore_home_started": "Ich erkunde die Wohnung. Das dauert eine Weile.",
        "explore_home_done": "Die Wohnung ist erkundet, etwa %(m2)s Quadratmeter.",
        "go_to_room_started": "Ich mache mich auf den Weg: %(label)s.",
        "go_room_arrived": "Ich bin da: %(room)s.",
        "go_room_unknown": "Einen Raum %(room)s kenne ich nicht.",
        "go_room_lost": "Ich weiß gerade nicht, wo ich bin. Erkunde den Raum mit mir, dann finde ich mich wieder.",
        "go_room_no_path": "Ich kenne keinen Weg dorthin: %(room)s.",
        "go_room_stuck": "Ich komme nicht weiter auf dem Weg: %(room)s.",
        "room_named": "Gut, diesen Raum merke ich mir als %(room)s.",
        "room_not_named": "Ich weiß gerade nicht genau, wo ich bin, deshalb kann ich mir den Raum nicht merken.",
        "rooms_known": "Ich kenne %(rooms)s.",
        "rooms_known_here": "Ich kenne %(rooms)s. Gerade bin ich hier: %(room)s.",
        "rooms_none": "Ich kenne noch keine Räume.",
        "search_cannot": "Ich kann %(label)s nicht erkennen.",
        "calibrate_needs_wall": "Stell mich 50 bis 150 Zentimeter vor eine Wand, dann kann ich messen.",
        "calibrate_unsteady": "Die Messung war zu unruhig, ich habe nichts geändert.",
        "calibrate_done": "Ich mache etwa %(cm)s Zentimeter pro Schritt.",
        "cancelled": "Mission abgebrochen.",
        "no_mission": "Es läuft gerade keine Mission.",
        "refused_battery": "Mein Akku ist zu schwach dafür.",
        "refused_offline": "Ich kann mich gerade nicht bewegen.",
        "scan_seen": "Rundum gesehen: %(things)s.",
        "scan_nothing": "Ich habe rundum nichts erkannt.",
        "found": "Ich habe %(label)s gefunden, %(where)s.",
        "found_maybe": "Ich glaube, hier vor mir ist es: %(label)s.",
        "not_found": "Ich habe %(label)s nicht gefunden.",
        "patrol_done": "Meine Runde ist beendet.",
        "follow_done": "Ich höre jetzt auf zu folgen.",
        "arrived": "Da bin ich.",
        "go_to_point_started": "Ich gehe dorthin.",
        "point_arrived": "Hier?",
        "point_blocked": "Weiter komme ich nicht.",
        "point_unknown": "Ich sehe nicht, wohin du zeigst.",
        "lost": "Ich habe %(label)s aus den Augen verloren.",
        "lost_person": "Ich habe dich aus den Augen verloren.",
        "no_camera": "Meine Kamera liefert gerade nichts.",
        "no_eyes": "Mein Bildmodell antwortet gerade nicht, danach kann ich nicht suchen.",
        "no_distance": "Mein Abstandssensor liefert nichts, ich laufe nicht blind los.",
        "battery": "Mein Akku ist schwach, ich breche ab.",
        "timeout": "Das hat zu lange gedauert, ich breche ab.",
        "step_limit": "Zu viele Schritte, ich breche ab.",
        "blocked": "Ich komme nicht weiter, ich breche ab.",
        "crooked": "Ich stehe schief, %(corner)s hält ein Bein nicht. Ich laufe lieber nicht.",
        "corner_words": {"front": "vorne", "rear": "hinten", "right": "rechts", "left": "links"},
        "body_failed": "Mein Körper hat nicht reagiert, ich breche ab.",
        "offline": "Ich kann mich gerade nicht bewegen, ich breche ab.",
        "stopped": "Gestoppt.",
        "manual": "",
        "where": {"left": "links", "center": "vor mir", "right": "rechts"},
        "and": "und",
    },
    "en": {
        "scan_surroundings_started": "Started mission scan_surroundings: turning once around.",
        "search_object_started": "Started mission search_object for %(label)s.",
        "patrol_started": "Started mission patrol.",
        "follow_started": "Started mission follow for %(label)s.",
        "follow_started_person": "Started mission follow for person.",
        "come_here_started": "Started mission come_here.",
        "calibrate_step_started": "Started mission calibrate_step: walking to and from the wall ahead.",
        "explore_room_started": "Started mission explore_room: mapping the room.",
        "explore_no_map": "No map: exploring needs the IMU and the mapper.",
        "explore_done": "Room explored, about %(m2)s square metres.",
        "explore_stuck": "Could not get further. Explored about %(m2)s square metres.",
        "explore_named_started": "Started mission explore_room: mapping the room %(label)s.",
        "explore_home_started": "Started mission explore_home: mapping every reachable room.",
        "explore_home_done": "Home explored, about %(m2)s square metres.",
        "go_to_room_started": "Started mission go_to_room: on the way to %(label)s.",
        "go_room_arrived": "Arrived: %(room)s.",
        "go_room_unknown": "No room called %(room)s on the map.",
        "go_room_lost": "Not localized on the saved map yet: explore the room first.",
        "go_room_no_path": "No known way to %(room)s.",
        "go_room_stuck": "Could not get further on the way to %(room)s.",
        "room_named": "Named the room here %(room)s.",
        "room_not_named": "Not localized on the saved map, the room was not named.",
        "rooms_known": "Known rooms: %(rooms)s.",
        "rooms_known_here": "Known rooms: %(rooms)s. Now in: %(room)s.",
        "rooms_none": "No rooms on the map yet.",
        "search_cannot": "My camera cannot recognize %(label)s.",
        "calibrate_needs_wall": "Needs a wall 50 to 150 cm ahead to measure.",
        "calibrate_unsteady": "The measurement was too unsteady, nothing changed.",
        "calibrate_done": "About %(cm)s cm per step.",
        "cancelled": "Mission cancelled.",
        "no_mission": "No mission is running.",
        "refused_battery": "Not started: battery too low.",
        "refused_offline": "Not started: body or arbiter offline.",
        "scan_seen": "Seen all around: %(things)s.",
        "scan_nothing": "Nothing recognized all around.",
        "found": "Found %(label)s, %(where)s.",
        "found_maybe": "I think it is here in front of me: %(label)s.",
        "not_found": "Did not find %(label)s.",
        "patrol_done": "Patrol finished.",
        "follow_done": "Stopped following.",
        "arrived": "Arrived.",
        "go_to_point_started": "Started mission go_to_point: walking where the person pointed.",
        "point_arrived": "Here?",
        "point_blocked": "I can't get any further.",
        "point_unknown": "I can't tell where you are pointing.",
        "lost": "Lost sight of %(label)s.",
        "lost_person": "Lost sight of the person.",
        "no_camera": "The camera reports nothing.",
        "no_eyes": "The picture model does not answer, cannot search for that.",
        "no_distance": "No distance reading, not walking blind.",
        "battery": "Battery low, mission aborted.",
        "timeout": "Mission took too long, aborted.",
        "step_limit": "Too many steps, mission aborted.",
        "blocked": "Blocked repeatedly, mission aborted.",
        "crooked": "I am standing crooked, a leg gives way at the %(corner)s. I had better not walk.",
        "corner_words": {},
        "body_failed": "The body did not respond, mission aborted.",
        "offline": "Body or arbiter offline, mission aborted.",
        "stopped": "Stopped.",
        "manual": "",
        "where": {"left": "on the left", "center": "ahead", "right": "on the right"},
        "and": "and",
    },
}
# COCO labels the speech may name in German (data); others are said as they are
LABELS_DE = {"person": "eine Person", "cat": "eine Katze", "dog": "einen Hund", "sports ball": "einen Ball",
             "chair": "einen Stuhl", "bottle": "eine Flasche", "cup": "eine Tasse", "couch": "ein Sofa",
             "tv": "einen Fernseher", "potted plant": "eine Pflanze", "bed": "ein Bett", "book": "ein Buch",
             "dining table": "einen Tisch", "laptop": "einen Laptop", "backpack": "einen Rucksack",
             "refrigerator": "einen Kühlschrank", "oven": "einen Backofen", "microwave": "eine Mikrowelle",
             "sink": "ein Spülbecken", "duck": "eine Ente"}

# what the detector knows (COCO); anything else is searched by the vision language model (see.py), if there is one
DETECTABLE = frozenset((
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"))


# English results that are tool output, not speech ("Started mission patrol."):
# what the robot says instead when it speaks English (FunctionGemma's fixed
# replies, the keyword brain). Keys as in TEXTS.
SPOKEN_EN = {
    "scan_surroundings_started": "I'm looking around.",
    "search_object_started": "I'm searching for %(label)s.",
    "patrol_started": "I'm doing a round.",
    "follow_started": "I'm keeping an eye on %(label)s and following it.",
    "follow_started_person": "I'm following you.",
    "come_here_started": "Coming.",
    "go_to_point_started": "I'm going there.",
    "calibrate_step_started": "I'm measuring my step length. Please don't disturb me.",
    "explore_room_started": "I'm exploring the room.",
    "explore_named_started": "I'm exploring the %(label)s.",
    "explore_home_started": "I'm exploring the whole home.",
    "go_to_room_started": "On my way to the %(label)s.",
    "go_room_unknown": "I don't know a room called %(room)s yet.",
    "room_named": "Got it, this is the %(room)s.",
    "room_not_named": "I don't know where I am on the map yet, so I couldn't name the room.",
    "rooms_known": "I know these rooms: %(rooms)s.",
    "rooms_known_here": "I know these rooms: %(rooms)s. We're in the %(room)s.",
    "rooms_none": "I don't know any rooms yet.",
    "search_cannot": "I can't recognize %(label)s.",
    "refused_battery": "My battery is too low for that.",
    "refused_offline": "I can't do that right now, my body isn't responding.",
    "cancelled": "Okay, I've stopped.",
    "no_mission": "I'm not doing anything right now.",
}


def texts(language):
    return TEXTS.get(language, TEXTS["en"])


def spoken_texts(language):
    """TEXTS as spoken: English with SPOKEN_EN for the tool-output entries."""
    if language == "de":
        return TEXTS["de"]
    return {**TEXTS["en"], **SPOKEN_EN}


def spoken_label(label, language):
    if language == "de":
        return LABELS_DE.get(label, label)
    return "a " + label if label != "person" else "a person"


def join_words(words, language):
    if len(words) <= 1:
        return "".join(words)
    return "%s %s %s" % (", ".join(words[:-1]), texts(language)["and"], words[-1])


# --- missions -----------------------------------------------------------------

CROOKED = "standing crooked"        # how the body's refusal begins (services/body/crooked.py)
DRIVING_GAITS = ("auto", "policy", "trot")      # services/body/walker.py: these take cmd/drive
MINUTES_BELOW_PERCENT = 35.0       # from here on the learned minutes left may refuse or end a mission
DRIVE_GOOD_S = 5.0         # a drive that lasted this long was no failed attempt
DEG_PER_STEP = 25          # one turning step is roughly 20 to 30 degrees
SETTLE_S = 0.8             # stand still before believing the camera
VISION_WAIT_S = 3.0        # after settling, wait this long for a fresh frame
SURE_SCORE = 0.8           # the detector alone is believed from here on; below, `eyes` have a second look
LOOK_TIMEOUT_S = 15.0      # the vision language model answers within seconds or not at all


class LookingMission:
    """Shared mechanics: turn, wait for the body to settle, then take one
    fresh camera frame taken after settling. Re-issues a refused turn (the
    runner counts and limits those)."""

    name = "looking"
    turn_steps = 2                             # 2 x ~25 degrees per look, the camera sees ~53

    def __init__(self, language="de", min_score=0.5, settle_s=SETTLE_S, vision_wait_s=VISION_WAIT_S):
        self.language = language
        self.t = texts(language)
        self.min_score = min_score
        self.settle_s = settle_s
        self.vision_wait_s = vision_wait_s
        self.looks = 0
        self._settle_until = None
        self._last_action = None

    def looks_per_round(self):
        return math.ceil(360 / (self.turn_steps * DEG_PER_STEP))

    def act(self, name, steps):
        self._last_action = {"name": name, "steps": steps}
        self._settle_until = None
        return running(self._last_action)

    def refused(self, world):
        """The previous action did not happen (the runner retries it at most a few times)."""
        return world.last_outcome is not None and world.last_outcome[0] != "done" and self._last_action

    def view(self, world, now):
        """(objects, status): objects seen after settling; status "wait", "ok" or "silent"."""
        if self._settle_until is None:
            self._settle_until = now + self.settle_s
        if now < self._settle_until:
            return None, "wait"
        if world.detections is not None and world.detections_at is not None \
                and world.detections_at >= self._settle_until:
            return [o for o in world.detections if isinstance(o, dict)
                    and isinstance(o.get("score"), (int, float)) and o["score"] >= self.min_score], "ok"
        if now - self._settle_until < self.vision_wait_s:
            return None, "wait"
        return None, "silent"


class ScanSurroundingsMission(LookingMission):
    """Turn once around in steps, collect what the camera recognizes, say it."""

    name = "scan_surroundings"
    max_duration_s = 120.0

    def __init__(self, language="de", **kwargs):
        super().__init__(language, **kwargs)
        self.seen = {}                         # label -> best score, in order of first sight

    def tick(self, world, now):
        if self.refused(world):
            return running(self._last_action)
        objects, status = self.view(world, now)
        if status == "wait":
            return running()
        if status == "silent":
            if self.looks == 0:
                return MissionResult(MissionStatus.FAILED, reason=self.t["no_camera"])
            objects = []                       # a hiccup after the first look: go on
        for o in objects:
            label = o.get("label")
            if isinstance(label, str):
                self.seen[label] = max(self.seen.get(label, 0.0), o["score"])
        self.looks += 1
        if self.looks >= self.looks_per_round():
            return MissionResult(MissionStatus.DONE, reason=self.summary())
        return self.act("turn left", self.turn_steps)

    def summary(self):
        if not self.seen:
            return self.t["scan_nothing"]
        words = [spoken_label(label, self.language) for label in list(self.seen)[:5]]
        return self.t["scan_seen"] % {"things": join_words(words, self.language)}


class SearchObjectMission(LookingMission):
    """SCAN the current view -> ROTATE until a full turn -> REPOSITION (walk on
    when the way is clear, else turn away), at most max_repositions times.
    Done as soon as a fresh, confident detection of the label is in view.

    eyes (see.Eyes: look_for(thing, language) -> object with done and answer)
    ask the vision language model about the standing robot's picture: whether
    an unsure detection is right (a "no" goes on searching, no answer
    believes the detector), and, with by_eyes, for a thing the detector does
    not know at all. thing: how to say it, article included."""

    name = "search_object"
    max_duration_s = 240.0
    SCAN, ROTATE, REPOSITION = "scan", "rotate", "reposition"

    def __init__(self, label, language="de", max_repositions=3, clear_cm=40.0, walk_steps=2, away_steps=4,
                 eyes=None, by_eyes=False, thing=None, **kwargs):
        super().__init__(language, **kwargs)
        self.label = label
        self.eyes = eyes
        self.by_eyes = by_eyes
        self.thing = thing or spoken_label(label, language)
        self._asked = None                     # (the look, since, the detection it is about or None)
        self._silent = 0                       # looks in a row the model did not answer
        self.max_repositions = max_repositions
        self.clear_cm = clear_cm
        self.walk_steps = walk_steps
        self.away_steps = away_steps
        self.state = self.SCAN
        self.repositions = 0

    def tick(self, world, now):
        if self.refused(world):
            if self._last_action["name"] == "forward":     # the way was blocked: turn away instead
                return self.act("turn left", self.away_steps)
            return running(self._last_action)
        if self._asked:
            (_, _, seen), answer = self._asked, self.answer(now)
            if answer == "wait":
                return running()
            self._silent = self._silent + 1 if answer is None else 0
            if self.by_eyes and self._silent >= 2:
                return MissionResult(MissionStatus.FAILED, reason=self.t["no_eyes"])
            if answer or (seen and answer is None):
                return self.found(seen)
        else:
            objects, status = self.view(world, now)
            if status == "wait":
                return running()
            if status == "silent":
                return MissionResult(MissionStatus.FAILED, reason=self.t["no_camera"])
            best = max((o for o in objects if o.get("label") == self.label), key=lambda o: o["score"], default=None)
            if best and not self.unsure(best):
                return self.found(best)
            if best or self.by_eyes:
                self.ask(now, best)
                return running()
        self.looks += 1
        if self.looks < self.looks_per_round():
            self.state = self.ROTATE
            return self.act("turn left", self.turn_steps)
        if self.repositions >= self.max_repositions:
            return MissionResult(MissionStatus.FAILED, reason=self.t["not_found"] % {"label": self.thing})
        self.state = self.REPOSITION
        self.repositions += 1
        self.looks = 0
        if world.distance_cm is not None and world.distance_cm > self.clear_cm:
            return self.act("forward", self.walk_steps)
        return self.act("turn left", self.away_steps)

    def found(self, seen):
        """seen: the detection, or None when only the eyes saw it: they say yes to about one
        thing in fifteen that is not there (spikes/vlm), so that is said as a guess."""
        if seen is None:
            return MissionResult(MissionStatus.DONE, reason=self.t["found_maybe"] % {"label": self.thing})
        box = seen.get("box")
        where = self.t["where"][position(box)[0]] if _is_box(box) else ""
        return MissionResult(MissionStatus.DONE, reason=self.t["found"] % {"label": self.thing, "where": where})

    # --- the second look, also used at the wheel of a policy (pilot.DrivenSearch) ---

    def unsure(self, seen):
        return self.eyes is not None and seen["score"] < SURE_SCORE

    def ask(self, now, seen=None):
        # nobody hears the question: the model misses fewer things when asked in English (94 against
        # 86 % of 288, docs/hailo-10h.md); names from people stay in their language
        thing, language = (spoken_label(self.label, "en"), "en") if seen and self.label in DETECTABLE \
            else (self.thing, self.language)
        self._asked = (self.eyes.look_for(thing, language), now, seen)

    def answer(self, now):
        """"wait", or the finished look's True, False or None."""
        look, since, _ = self._asked
        if not look.done and now - since < LOOK_TIMEOUT_S:
            return "wait"
        self._asked = None
        return look.answer if look.done else None


class PatrolMission:
    """Walk a time- and step-limited round; turn away from obstacles (close
    ultrasonic reading, or the body refusing / stopping a walk)."""

    name = "patrol"
    max_duration_s = 300.0

    def __init__(self, language="de", duration_s=120.0, max_legs=12, clear_cm=35.0, walk_steps=2,
                 avoid_steps=3, distance_wait_s=3.0):
        self.t = texts(language)
        self.duration_s = duration_s
        self.max_legs = max_legs
        self.clear_cm = clear_cm
        self.walk_steps = walk_steps
        self.avoid_steps = avoid_steps
        self.distance_wait_s = distance_wait_s
        self.legs = 0
        self.started_at = None
        self.no_distance_since = None
        self._turn_left = True

    def tick(self, world, now):
        if self.started_at is None:
            self.started_at = now
        if self.legs >= self.max_legs or now - self.started_at >= self.duration_s:
            return MissionResult(MissionStatus.DONE, reason=self.t["patrol_done"])
        blocked = world.last_outcome is not None and world.last_outcome[0] != "done"
        if blocked:
            return self._avoid()
        if world.distance_cm is None:
            if self.no_distance_since is None:
                self.no_distance_since = now
            if now - self.no_distance_since >= self.distance_wait_s:
                return MissionResult(MissionStatus.FAILED, reason=self.t["no_distance"])
            return running()
        self.no_distance_since = None
        if world.distance_cm < self.clear_cm:
            return self._avoid()
        self.legs += 1
        return running({"name": "forward", "steps": self.walk_steps})

    def _avoid(self):
        # alternate, so a corner does not trap the robot in one direction
        name = "turn left" if self._turn_left else "turn right"
        self._turn_left = not self._turn_left
        self.legs += 1
        return running({"name": name, "steps": self.avoid_steps})


class FollowMission(LookingMission):
    """Walk after an object the camera sees (7_bull_fight of the original
    examples, with detections instead of a colour): turn toward it while it
    is off-centre, else step forward, using the bearing and floor distance
    the vision service adds to each detection.

    Close enough (ultrasonic, floor distance or a box filling the image):
    with stay=True ("folge mir") wait there and go on when the target moves
    away, until duration_s; with stay=False ("komm her") done. A forward
    step the body refuses while the target is ahead also counts as arrived.
    Target out of view: look again lost_looks times, then turn toward the
    side it was last seen on, at most once around."""

    name = "follow"
    settle_s = 0.4
    max_steps = 150                           # many short steps; the runner caps it

    def __init__(self, label="person", language="de", stay=True, duration_s=120.0, stop_cm=45.0,
                 center_deg=10.0, far_cm=150.0, lost_looks=2, close_height=0.8, bearing_deg=None,
                 back_cm=None, **kwargs):
        kwargs.setdefault("settle_s", self.settle_s)
        super().__init__(language, **kwargs)
        self.label = label
        self.stay = stay
        self.duration_s = duration_s
        self.max_duration_s = duration_s + 30.0
        self.stop_cm = stop_cm
        self.center_deg = center_deg
        self.far_cm = far_cm
        self.lost_looks = lost_looks
        self.close_height = close_height
        self.name = "follow" if stay else "come_here"
        self.started_at = None
        # the person who beckoned or waved: of several, the one nearest this bearing
        self.last_bearing = bearing_deg
        # staying: step back when the person comes closer than this (keeps the distance)
        self.back_cm = stop_cm * 0.6 if back_cm is None else back_cm
        self.lost = 0
        self.search_turns = 0

    def tick(self, world, now):
        if self.started_at is None:
            self.started_at = now
        if self.stay and now - self.started_at >= self.duration_s:
            return MissionResult(MissionStatus.DONE, reason=self.t["follow_done"])
        if self.refused(world):
            if self._last_action["name"] == "forward" and self.last_bearing is not None \
                    and abs(self.last_bearing) <= self.center_deg:
                return self.arrived()             # the obstacle ahead is most likely the target
            return running(self._last_action)
        objects, status = self.view(world, now)
        if status == "wait":
            return running()
        if status == "silent":
            return MissionResult(MissionStatus.FAILED, reason=self.t["no_camera"])
        target = self.pick([o for o in objects if o.get("label") == self.label])
        if target is None:
            return self.searching()
        self.lost = self.search_turns = 0
        bearing = target.get("bearing_deg")
        if not isinstance(bearing, (int, float)):
            bearing = 0.0
        self.last_bearing = bearing
        if self.stay and self.too_close(target, world):
            return self.act("backward", 1)
        if self.is_close(target, world):
            return self.arrived()
        if abs(bearing) > self.center_deg:
            return self.act("turn left" if bearing > 0 else "turn right", 1 if abs(bearing) < 30 else 2)
        floor_cm = target.get("floor_cm")
        far = isinstance(floor_cm, (int, float)) and floor_cm > self.far_cm
        return self.act("forward", 2 if far else 1)

    def pick(self, matches):
        """The detection to follow: nearest to where the target was, else the surest."""
        if not matches:
            return None
        if self.last_bearing is not None:
            return min(matches, key=lambda o: abs(o.get("bearing_deg", 0.0) - self.last_bearing)
                       if isinstance(o.get("bearing_deg"), (int, float)) else 999.0)
        return max(matches, key=lambda o: o["score"])

    def is_close(self, target, world):
        floor_cm = target.get("floor_cm")
        if isinstance(floor_cm, (int, float)) and floor_cm <= self.stop_cm:
            return True
        box = target.get("box")
        if _is_box(box) and box[3] - box[1] >= self.close_height:
            return True
        centred = abs(target.get("bearing_deg", 0.0) or 0.0) <= self.center_deg
        return centred and world.distance_cm is not None and world.distance_cm <= self.stop_cm

    def too_close(self, target, world):
        if not self.back_cm or abs(target.get("bearing_deg", 0.0) or 0.0) > self.center_deg * 2:
            return False
        floor_cm = target.get("floor_cm")
        if isinstance(floor_cm, (int, float)) and floor_cm < self.back_cm:
            return True
        return world.distance_cm is not None and world.distance_cm < self.back_cm

    def arrived(self):
        if not self.stay:
            return MissionResult(MissionStatus.DONE, reason=self.t["arrived"])
        self._settle_until = None                 # wait here, look again
        self._last_action = None
        return running()

    def searching(self):
        self.lost += 1
        if self.lost <= self.lost_looks:
            self._settle_until = None             # a fresh look before turning
            return running()
        if self.search_turns >= self.looks_per_round():
            key = "lost_person" if self.label == "person" else "lost"
            return MissionResult(MissionStatus.FAILED, reason=self.t[key] % {
                "label": spoken_label(self.label, self.language)})
        self.search_turns += 1
        left = self.last_bearing is None or self.last_bearing >= 0
        return self.act("turn left" if left else "turn right", self.turn_steps)


class CalibrateStepMission:
    """Measure the step length at a wall: average the echo while standing, walk
    `steps` forward, average again, walk back, average again. The mapper learns
    step_cm from the same walks by itself (services/mapper, quiet calibration);
    this mission makes such walks on request and says the result.

    Each standing phase waits settle_s, then collects echoes for collect_s;
    they must agree within spread_cm. Forward and backward must agree within
    `agree` (relative), else the floor slipped or something moved."""

    name = "calibrate_step"
    max_duration_s = 90.0
    max_steps = 4

    def __init__(self, language="de", steps=6, settle_s=0.7, collect_s=1.5, spread_cm=2.0, min_cm=50.0,
                 max_cm=150.0, agree=0.3, step_range=(1.5, 8.0)):
        self.language = language
        self.t = texts(language)
        self.steps = steps
        self.settle_s, self.collect_s, self.spread_cm = settle_s, collect_s, spread_cm
        self.min_cm, self.max_cm = min_cm, max_cm
        self.agree = agree
        self.step_range = step_range
        self.standing = []                    # averaged echoes: before, after forward, after backward
        self._phase_at = None
        self._samples = []
        self._last_action = None
        self.result_cm = None

    def tick(self, world, now):
        if world.last_outcome is not None and world.last_outcome[0] != "done" and self._last_action:
            return running(self._last_action)              # refused: the runner limits retries
        if self._phase_at is None:
            self._phase_at, self._samples = now, []
        if now - self._phase_at < self.settle_s:
            return running()
        if world.distance_cm is not None:
            self._samples.append(world.distance_cm)
        if now - self._phase_at < self.settle_s + self.collect_s:
            return running()
        samples, self._samples, self._phase_at = self._samples, [], None
        if len(samples) < 3 or max(samples) - min(samples) > self.spread_cm:
            if not self.standing:
                return MissionResult(MissionStatus.FAILED, reason=self.t["calibrate_needs_wall"])
            return MissionResult(MissionStatus.FAILED, reason=self.t["calibrate_unsteady"])
        samples.sort()
        self.standing.append(samples[len(samples) // 2])
        if len(self.standing) == 1:
            if not self.min_cm <= self.standing[0] <= self.max_cm:
                return MissionResult(MissionStatus.FAILED, reason=self.t["calibrate_needs_wall"])
            return self._act("forward")
        if len(self.standing) == 2:
            return self._act("backward")
        before, near, back = self.standing
        forward, backward = (before - near) / self.steps, (back - near) / self.steps
        mean = (forward + backward) / 2.0
        lo, hi = self.step_range
        if not (lo <= forward <= hi and lo <= backward <= hi) or abs(forward - backward) > self.agree * mean:
            return MissionResult(MissionStatus.FAILED, reason=self.t["calibrate_unsteady"])
        self.result_cm = round(mean, 1)
        cm = ("%.1f" % mean).replace(".", ",") if self.language == "de" else "%.1f" % mean
        return MissionResult(MissionStatus.DONE, reason=self.t["calibrate_done"] % {"cm": cm})

    def _act(self, name):
        self._last_action = {"name": name, "steps": self.steps}
        return running(self._last_action)


class ExploreRoomMission:
    """Map a room by itself: look around, ask the mapper where the nearest
    edge between known free floor and unknown floor is (map/frontier,
    services/mapper/explore.py), turn toward it, walk there, look around
    again every few legs. Done when the mapper finds no reachable frontier;
    gives up when the free area stops growing.

    The mapper does the planning (it has the map); this only drives, with
    the ultrasonic reading as the last word on how far it may walk."""

    name = "explore_room"
    max_duration_s = 600.0                    # the runner's limit still applies
    max_steps = 150
    done_key = "explore_done"

    def __init__(self, language="de", label=None, look_turns=5, look_steps=3, look_every=3, max_walk_steps=4,
                 clear_cm=30.0,
                 center_deg=15.0, deg_per_step=DEG_PER_STEP, settle_s=SETTLE_S, plan_wait_s=5.0, patience=8):
        self.language = language
        self.label = label                        # the room's name, if given (the mapper keeps it)
        self.t = texts(language)
        self.look_turns, self.look_steps, self.look_every = look_turns, look_steps, look_every
        self.max_walk_steps = max_walk_steps
        self.clear_cm = clear_cm
        self.center_deg = center_deg
        self.deg_per_step = deg_per_step
        self.settle_s = settle_s
        self.plan_wait_s = plan_wait_s
        self.patience = patience
        self.looking = look_turns                 # turns left in the current look-around
        self.legs = 0
        self.best_m2 = 0.0
        self.no_gain = 0
        self.free_m2 = 0.0
        self._settled_at = None
        self._last_action = None

    def _act(self, name, steps):
        self._last_action = {"name": name, "steps": steps}
        self._settled_at = None
        return running(self._last_action)

    def _area(self):
        m2 = "%.1f" % self.free_m2
        return m2.replace(".", ",") if self.language == "de" else m2

    def tick(self, world, now):
        if world.last_outcome is not None and world.last_outcome[0] != "done" and self._last_action:
            if self._last_action["name"] == "forward":   # blocked: turn away, the map learns the obstacle
                return self._act("turn left", self.look_steps)
            return running(self._last_action)
        if self._settled_at is None:
            self._settled_at = now
        if now - self._settled_at < self.settle_s:
            return running()                          # let sonar and camera draw this view
        if self.looking > 0:
            self.looking -= 1
            return self._act("turn left", self.look_steps)
        f = world.frontier
        if f is None or world.frontier_at is None or world.frontier_at < self._settled_at + self.settle_s * 0.5:
            no_plan = f is None or f.get("status") == "no_map"
            if no_plan and now - self._settled_at > self.settle_s + self.plan_wait_s:
                return MissionResult(MissionStatus.FAILED, reason=self.t["explore_no_map"])
            return running()                          # wait for a plan made after this view
        if f.get("status") == "no_map":
            return MissionResult(MissionStatus.FAILED, reason=self.t["explore_no_map"])
        if isinstance(f.get("free_m2"), (int, float)):
            self.free_m2 = float(f["free_m2"])
        if f.get("status") == "done":
            return MissionResult(MissionStatus.DONE, reason=self.t[self.done_key] % {"m2": self._area()})
        if self.free_m2 > self.best_m2 + 0.05:
            self.best_m2, self.no_gain = self.free_m2, 0
        else:
            self.no_gain += 1
            if self.no_gain > self.patience:
                return MissionResult(MissionStatus.DONE, reason=self.t["explore_stuck"] % {"m2": self._area()})
        bearing, distance = f.get("bearing_deg"), f.get("distance_cm")
        if not isinstance(bearing, (int, float)) or not isinstance(distance, (int, float)):
            return running()
        if abs(bearing) > self.center_deg:
            steps = max(1, min(4, int(round(abs(bearing) / self.deg_per_step))))
            return self._act("turn left" if bearing > 0 else "turn right", steps)
        ahead = world.distance_cm
        room = distance if ahead is None else min(distance, ahead - self.clear_cm)
        if room < 5.0:
            self.looking = self.look_turns            # something close ahead: look around, replan
            return self._act("turn left", self.look_steps)
        step_cm = f.get("step_cm") if isinstance(f.get("step_cm"), (int, float)) and f["step_cm"] > 0 else 4.5
        self.legs += 1
        if self.legs % self.look_every == 0:
            self.looking = self.look_turns
        return self._act("forward", max(1, min(self.max_walk_steps, int(room // step_cm))))


class ExploreHomeMission(ExploreRoomMission):
    """explore_room over the whole home: the mapper plans within home_bound_cm.
    Extended: its own time and step limits apply, not the runner's (the
    battery guard still does)."""

    name = "explore_home"
    max_duration_s = 1800.0
    max_steps = 500
    extended = True
    done_key = "explore_home_done"

    def __init__(self, language="de", **kw):
        super().__init__(language, None, patience=12, **kw)


def way_left(route):
    """cm still to walk by map/route: around the walls (path_cm). The straight line gets longer
    where the way first leads away from the goal, and that is no reason to give up."""
    path = route.get("path_cm")
    return path if isinstance(path, (int, float)) and not isinstance(path, bool) else route.get("remaining_cm")


class GoToRoomMission:
    """Walk to a named room: the mapper plans the way over known free floor
    (map/route, explore.route); this turns toward each waypoint and walks,
    the ultrasonic reading having the last word. Not localized on the saved
    map yet: it looks around a few times (the camera may recognize a place)."""

    name = "go_to_room"
    max_duration_s = 600.0
    max_steps = 150

    def __init__(self, room, language="de", look_steps=3, max_walk_steps=4, clear_cm=30.0, center_deg=15.0,
                 deg_per_step=DEG_PER_STEP, settle_s=SETTLE_S, plan_wait_s=5.0, patience=8, lost_turns=8):
        self.label = room
        self.language = language
        self.t = texts(language)
        self.look_steps, self.max_walk_steps, self.clear_cm = look_steps, max_walk_steps, clear_cm
        self.center_deg, self.deg_per_step = center_deg, deg_per_step
        self.settle_s, self.plan_wait_s, self.patience, self.lost_turns = settle_s, plan_wait_s, patience, lost_turns
        self.best = None
        self.no_gain = 0
        self.looked = 0
        self._settled_at = None
        self._last_action = None

    def _act(self, name, steps):
        self._last_action = {"name": name, "steps": steps}
        self._settled_at = None
        return running(self._last_action)

    def _end(self, status, key):
        return MissionResult(status, reason=self.t[key] % {"room": self.label})

    def tick(self, world, now):
        if world.last_outcome is not None and world.last_outcome[0] != "done" and self._last_action:
            if self._last_action["name"] == "forward":   # blocked: turn away, the map learns the obstacle
                return self._act("turn left", self.look_steps)
            return running(self._last_action)
        if self._settled_at is None:
            self._settled_at = now
        if now - self._settled_at < self.settle_s:
            return running()
        r = world.route
        if r is None or world.route_at is None or world.route_at < self._settled_at + self.settle_s * 0.5:
            if now - self._settled_at > self.settle_s + self.plan_wait_s:
                return MissionResult(MissionStatus.FAILED, reason=self.t["explore_no_map"])
            return running()
        status = r.get("status")
        if status == "arrived":
            return self._end(MissionStatus.DONE, "go_room_arrived")
        if status == "unknown_room":
            return self._end(MissionStatus.FAILED, "go_room_unknown")
        if status == "no_path":
            return self._end(MissionStatus.FAILED, "go_room_no_path")
        if status == "no_map":
            return MissionResult(MissionStatus.FAILED, reason=self.t["explore_no_map"])
        if status == "lost":
            if self.looked >= self.lost_turns:
                return self._end(MissionStatus.FAILED, "go_room_lost")
            self.looked += 1
            return self._act("turn left", self.look_steps)
        remaining, bearing, distance = r.get("remaining_cm"), r.get("bearing_deg"), r.get("distance_cm")
        if not all(isinstance(v, (int, float)) for v in (remaining, bearing, distance)):
            return running()
        left = way_left(r)
        if self.best is None or left < self.best - 5.0:
            self.best, self.no_gain = left, 0
        else:
            self.no_gain += 1
            if self.no_gain > self.patience:
                return self._end(MissionStatus.FAILED, "go_room_stuck")
        if abs(bearing) > self.center_deg:
            steps = max(1, min(4, int(round(abs(bearing) / self.deg_per_step))))
            return self._act("turn left" if bearing > 0 else "turn right", steps)
        ahead = world.distance_cm
        room = distance if ahead is None else min(distance, ahead - self.clear_cm)
        if room < 5.0:
            return self._act("turn left", self.look_steps)
        step_cm = r.get("step_cm") if isinstance(r.get("step_cm"), (int, float)) and r["step_cm"] > 0 else 4.5
        return self._act("forward", max(1, min(self.max_walk_steps, int(room // step_cm))))


class GoToPointMission:
    """Walk to a floor point a person pointed at (body_language.point_target):
    turn toward it, then walk, the ultrasonic reading having the last word.
    Dead reckoning from one look: the point is a rough guess (the arm only
    shows a side and how steeply it points down), so this ends with a
    question ("Hier?") rather than a claim."""

    name = "go_to_point"
    max_duration_s = 120.0
    max_steps = 40

    def __init__(self, bearing_deg, distance_cm, language="de", step_cm=4.5, clear_cm=30.0, center_deg=15.0,
                 max_walk_steps=4, deg_per_step=DEG_PER_STEP, settle_s=SETTLE_S):
        self.label = None
        self.bearing, self.remaining = float(bearing_deg), float(distance_cm)
        self.language = language
        self.t = texts(language)
        self.step_cm, self.clear_cm, self.center_deg = step_cm, clear_cm, center_deg
        self.max_walk_steps, self.deg_per_step, self.settle_s = max_walk_steps, deg_per_step, settle_s
        self.turned = False
        self._settled_at = None
        self._last_action = None

    def _act(self, name, steps):
        self._last_action = {"name": name, "steps": steps}
        self._settled_at = None
        return running(self._last_action)

    def tick(self, world, now):
        if world.last_outcome is not None and world.last_outcome[0] != "done" and self._last_action:
            if self._last_action["name"] == "forward":
                return MissionResult(MissionStatus.DONE, reason=self.t["point_blocked"])
            return running(self._last_action)
        if self._settled_at is None:
            self._settled_at = now
        if now - self._settled_at < self.settle_s:
            return running()
        if not self.turned:
            self.turned = True
            if abs(self.bearing) > self.center_deg:
                steps = max(1, min(8, int(round(abs(self.bearing) / self.deg_per_step))))
                return self._act("turn left" if self.bearing > 0 else "turn right", steps)
        if self.remaining <= 0:
            return MissionResult(MissionStatus.DONE, reason="")          # only turned to look there
        ahead = world.distance_cm
        if ahead is None:
            return MissionResult(MissionStatus.FAILED, reason=self.t["no_distance"])
        room = min(self.remaining, ahead - self.clear_cm)
        if room < self.step_cm:
            done = self.remaining <= 2 * self.step_cm
            return MissionResult(MissionStatus.DONE, reason=self.t["point_arrived" if done else "point_blocked"])
        steps = max(1, min(self.max_walk_steps, int(room // self.step_cm)))
        self.remaining -= steps * self.step_cm
        return self._act("forward", steps)


def _is_box(box):
    return isinstance(box, (list, tuple)) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)


# --- runner -------------------------------------------------------------------

class MissionRunner:
    """Runs at most one mission and enforces the guardrails.

    Callbacks (all non-blocking):
      send_goal(name, steps, speed) -> command id, or None when offline
      send_drive(id or None, vx, wz) -> id: start a drive (None) or go on with it
      equip(mission) -> mission  puts a policy at the wheel of missions that have one
      take_outcome(command id) -> (outcome, detail) once finished, else None
      forget(command id)        drop a command we no longer wait for
      send_stop(reason)         cmd/stop to the body
      announce(text)            speak (agent/reply)
      on_change()               a mission started or ended (agent/status)
      on_event(dict)            the same as a record for the event log (agent/mission):
                                {"event": "started", "mission", "label"},
                                {"event": "leg", "mission", "room"}: on the way to this room, None: there, or
                                {"event": "ended", "mission", "status", "reason", "steps", "seconds"}
    """

    def __init__(self, send_goal, take_outcome, send_stop, announce=None, forget=None, on_change=None, on_event=None,
                 language="de", speed=60, min_battery_percent=20.0, min_battery_minutes=5.0, max_duration_s=300.0,
                 max_steps=40,
                 max_retries=3, retry_delay_s=1.0, command_timeout_s=30.0, hard_max_steps=200, send_drive=None,
                 equip=None):
        self.send_goal = send_goal
        self.send_drive = send_drive
        self.equip = equip or (lambda mission: mission)
        self.take_outcome = take_outcome
        self.send_stop = send_stop
        self.announce = announce or (lambda text: None)
        self.forget = forget or (lambda cmd_id: None)
        self.on_change = on_change or (lambda: None)
        self.on_event = on_event or (lambda event: None)
        self.language = language
        self.t = texts(language)
        self.speed = speed
        self.min_battery_percent = min_battery_percent
        self.min_battery_minutes = min_battery_minutes
        self.max_duration_s = max_duration_s
        self.max_steps = max_steps            # for missions without their own max_steps
        self.hard_max_steps = hard_max_steps  # no mission gets more
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s
        self.command_timeout_s = command_timeout_s
        self._lock = threading.RLock()
        self._now = 0.0                        # the latest time seen, for durations on cancel()
        self._reset()
        self.last_result = None                # (name, MissionStatus, reason) of the last finished mission

    def set_language(self, language):
        """Texts of the runner's own outcomes (battery, timeout, ...); a running
        mission keeps the language it was started in."""
        self.language = language
        self.t = texts(language)

    def _reset(self):
        self.mission = None
        self.started_at = None
        self.steps = 0
        self.retries = 0
        self.pending = None                    # (command id, sent at)
        self.driving = None                    # (drive id, since) while the mission drives
        self.last_outcome = None
        self.room = None                       # the room the mapper was asked the way to
        self.wait_until = 0.0

    @property
    def active(self):
        return self.mission is not None

    @property
    def name(self):
        mission = self.mission
        return mission.name if mission else None

    def battery_low(self, world):
        if world.battery_level == "critical":
            return True
        # the learned minutes may only speed up the warning, they are a guess: never refuse a pack that is not low
        if world.battery_minutes is not None and world.battery_minutes < self.min_battery_minutes \
                and (world.battery_percent is None or world.battery_percent < MINUTES_BELOW_PERCENT):
            return True
        return world.battery_percent is not None and world.battery_percent < self.min_battery_percent

    def start(self, mission, world, now):
        """Start a mission, replacing any running one. Returns None, or the
        TEXTS key of the reason it was refused."""
        with self._lock:
            self.cancel("replaced by %s" % mission.name)
            if self.battery_low(world):
                return "refused_battery"
            if not (world.body_online and world.arbiter_online):
                return "refused_offline"
            self.mission = self.equip(mission)
            self.started_at = self._now = now
        self.on_event({"event": "started", "mission": mission.name, "label": getattr(mission, "label", None)})
        self.on_change()
        return None

    def cancel(self, reason="cancelled"):
        """End the running mission at once (new command, stop, cancel_mission).
        Silent: whoever cancels answers the user. True if one was running."""
        with self._lock:
            if self.mission is None:
                return False
            if self.pending or self.driving:
                self._forget_command()
                self.send_stop("mission %s: %s" % (self.mission.name, reason))
            self.last_result = (self.mission.name, MissionStatus.CANCELLED, reason)
            event = self._ended_event(MissionStatus.CANCELLED, reason)
            self._reset()
        self.on_event(event)
        self.on_change()
        return True

    def tick(self, world, now):
        """One step of the running mission. Returns its MissionStatus, or None."""
        with self._lock:
            if self.mission is None:
                return None
            self._now = now
            return self._tick(world, now)

    def _tick(self, world, now):
        mission = self.mission
        if world.manual_active:
            return self._end(MissionStatus.CANCELLED, self.t["manual"], stop=False)
        if world.halted_at is not None and world.halted_at >= self.started_at:
            self._forget_command()             # already standing
            return self._end(MissionStatus.CANCELLED, self.t["stopped"], stop=False)
        if self.battery_low(world):
            return self._end(MissionStatus.FAILED, self.t["battery"], stop=True)
        limit = getattr(mission, "max_duration_s", self.max_duration_s) if getattr(mission, "extended", False) \
            else min(self.max_duration_s, getattr(mission, "max_duration_s", self.max_duration_s))
        if now - self.started_at > limit:
            return self._end(MissionStatus.FAILED, self.t["timeout"], stop=True)
        if self.pending:
            outcome = self.take_outcome(self.pending[0])
            if outcome is None:                # busy gate: the last action still runs
                if now - self.pending[1] > self.command_timeout_s:
                    return self._end(MissionStatus.FAILED, self.t["body_failed"], stop=True)
                return MissionStatus.RUNNING
            self.pending = None
            ended = self._judge(outcome, now)
            if ended:
                return ended
        if self.driving:
            outcome = self.take_outcome(self.driving[0])
            if outcome is not None:            # ran out of updates, was refused or stopped: a new drive needs a new id
                if now - self.driving[1] > DRIVE_GOOD_S:
                    self.retries = 0
                self.driving = None
                ended = outcome[0] != "done" and self._judge(outcome, now)
                if ended:
                    return ended
        if now < self.wait_until:
            return MissionStatus.RUNNING
        if not (world.body_online and world.arbiter_online):
            return self._end(MissionStatus.FAILED, self.t["offline"], stop=False)
        if world.body_busy and not self.driving:   # someone else's command still runs
            return MissionStatus.RUNNING
        result = mission.tick(dataclasses.replace(world, last_outcome=self.last_outcome), now)
        self.last_outcome = None
        if result.status is not MissionStatus.RUNNING:
            return self._end(result.status, result.reason, stop=False)
        if result.room != self.room:
            self.room = result.room
            self.on_event({"event": "leg", "mission": mission.name, "room": result.room})
        if result.drive is not None and self.send_drive is not None:
            drive_id = self.send_drive(self.driving and self.driving[0], *result.drive)
            if drive_id is None:
                return self._end(MissionStatus.FAILED, self.t["offline"], stop=False)
            self.driving = self.driving or (drive_id, now)
        if result.action:
            self._stand_still()
            step_limit = mission.max_steps if getattr(mission, "extended", False) \
                else min(self.hard_max_steps, getattr(mission, "max_steps", self.max_steps))
            if self.steps >= step_limit:
                return self._end(MissionStatus.FAILED, self.t["step_limit"], stop=False)
            cmd_id = self.send_goal(result.action["name"], result.action.get("steps", 1), self.speed)
            if cmd_id is None:
                return self._end(MissionStatus.FAILED, self.t["offline"], stop=False)
            self.steps += 1
            self.pending = (cmd_id, now)
        return MissionStatus.RUNNING

    def _judge(self, outcome, now):
        """Count refusals and obstacle stops; end the mission when it must."""
        self.last_outcome = outcome
        kind, detail = outcome
        detail = str(detail or "")
        if kind == "done":
            self.retries = 0
            return None
        if "manual" in detail:
            return self._end(MissionStatus.CANCELLED, self.t["manual"], stop=False)
        if kind == "stopped" and "obstacle" not in detail:
            # someone stopped the robot (web, power button, safety rule): not ours to retry
            return self._end(MissionStatus.CANCELLED, self.t["stopped"], stop=False)
        if kind == "rejected" and detail.startswith(CROOKED):
            corner = detail.rpartition(", ")[2].replace(" is low", "")
            return self._end(MissionStatus.FAILED, self.t["crooked"] % {
                "corner": " ".join(self.t["corner_words"].get(w, w) for w in corner.split())}, stop=False)
        if kind in ("rejected", "stopped"):
            self.retries += 1
            if self.retries > self.max_retries:
                return self._end(MissionStatus.FAILED, self.t["blocked"], stop=False)
            self.wait_until = now + self.retry_delay_s
            return None
        return self._end(MissionStatus.FAILED, self.t["body_failed"], stop=True)

    def _stand_still(self):
        """Let a drive end; the body stops by itself without updates."""
        if self.driving:
            self.send_drive(self.driving[0], 0.0, 0.0)
            self.forget(self.driving[0])
            self.driving = None

    def _forget_command(self):
        for command in (self.pending, self.driving):
            if command:
                self.forget(command[0])
        self.pending = self.driving = None

    def _end(self, status, reason, stop):
        name = self.mission.name
        self._stand_still()
        if stop:
            self._forget_command()
            self.send_stop("mission %s: %s" % (name, status.value))
        self.last_result = (name, status, reason)
        event = self._ended_event(status, reason)
        self._reset()
        if reason:
            self.announce(reason)
        self.on_event(event)
        self.on_change()
        return status

    def _ended_event(self, status, reason):
        return {"event": "ended", "mission": self.mission.name, "status": status.value, "reason": reason,
                "steps": self.steps, "seconds": round(max(0.0, self._now - self.started_at), 1)}
