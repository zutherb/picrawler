"""Robot tools for the language model.

LiteRT-LM builds the tool schema from each function's docstring and type
hints, so they are plain functions with Google-style docstrings. The same
functions back the OpenAI-compatible backend via TOOL_SCHEMAS; a test keeps
the descriptions there equal to the docstrings. Loops such
as "turn until you see X" live here, not in the model: the small model only
decides what to do, the code does the repetitive part.

With a MissionRunner, four macro tools start or cancel missions
(missions.py) and return at once; the agent's tick loop runs them.
"""
import urllib.error
import urllib.request

from . import info

from .missions import (DRIVING_GAITS, CalibrateStepMission, ExploreHomeMission, ExploreRoomMission, FollowMission,
                       GoToRoomMission, PatrolMission, ScanSurroundingsMission, SearchObjectMission, join_words, texts)

MAX_STEPS = 5
ACTIONS = ("stand", "sit", "wave", "push up", "dance", "look left", "look right", "look up", "look down",
           "nod", "shake head", "excited")
SEARCH_TURNS = 8
SNAPSHOT_TIMEOUT_S = 3.0


class ImageResult(str):
    """A tool's result that is an image, for an MCP client that renders
    image content blocks (see protocol.py's _tool_result). Subclasses str
    so that a brain with no image support (OpenAiBrain, FunctionGemma, the
    keyword parser) still gets a sensible text fallback instead of a
    useless repr when it just does str(result)."""

    def __new__(cls, data, mime, text):
        self = super().__new__(cls, text)
        self.data = data          # raw bytes
        self.mime = mime
        return self


def default_fetch_snapshot(url, timeout=SNAPSHOT_TIMEOUT_S):
    """Latest JPEG from the vision service's local snapshot endpoint, or None."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.read()
    except (urllib.error.URLError, OSError):
        return None


def room_label(name):
    """'die küche' -> 'Küche' (as services/mapper/logic.room_name), '' for nothing."""
    words = [w for w in (name or "").strip().split() if w.lower() not in ARTICLES][:3]
    text = " ".join(words)[:32]
    return text[:1].upper() + text[1:]


ARTICLES = {"der", "die", "das", "den", "dem", "the", "ins", "in", "zum", "zur", "a"}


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
ROOM_WORDS = ("room", "kitchen", "bathroom", "bedroom", "living room", "hallway")


def label_of(label):
    """Detection class for a label the model or a person said."""
    label = (label or "").strip().lower()[:64]
    return "sports ball" if label in ("ball", "football") else label


def build_tools(world, speed=60, log=None, runner=None, language="de", snapshot_url="http://127.0.0.1:8081/snapshot.jpg",
                fetch_snapshot=None, weather=None, now=None, eyes=None):
    """Return the tool functions bound to a World (plus the mission tools
    when a MissionRunner is given). snapshot_url/fetch_snapshot back
    capture_frame; fetch_snapshot(url, timeout) -> jpeg bytes or None,
    defaulting to a plain urllib GET of the vision service's own local
    endpoint (services/vision/stream.py). weather: an info.Weather for the
    configured place (None: weather says no place is set); now: a clock
    returning a datetime (tests); eyes: see.Eyes, the search missions' second
    look and their only one for things the detector does not know."""

    weather_source = weather          # the inner tool function below takes the name
    # language: "de"/"en" or a callable returning the current one (switched at run time)
    lang = language if callable(language) else (lambda: language)

    def note(text):
        if log:
            log(text)
        return text

    def clamp(steps):
        try:
            return max(1, min(MAX_STEPS, int(steps)))
        except (TypeError, ValueError):
            return 1

    def result(outcome, detail, done_text):
        if outcome == "done":
            return note(done_text)
        if outcome == "stopped":
            return note("Stopped (%s)." % (detail or "stop"))
        if outcome == "rejected":
            return note("The body refused: %s." % (detail or "unknown reason"))
        return note("Failed: %s." % (detail or outcome))

    def walk(direction: str, steps: int) -> str:
        """Walk forward or backward.

        Args:
            direction: "forward" or "backward".
            steps: Number of steps, 1 to 5.
        """
        if direction not in ("forward", "backward"):
            return note("direction must be forward or backward")
        if direction == "forward":
            cm = world.fresh_distance()
            if cm is not None and cm < 20:
                return note("Not walking forward: obstacle %.0f cm ahead." % cm)
        n = clamp(steps)
        outcome, detail = world.act(direction, n, speed)
        return result(outcome, detail, "Walked %s %d step(s)." % (direction, n))

    def turn(direction: str, steps: int) -> str:
        """Turn on the spot. One step is roughly 20 to 30 degrees.

        Args:
            direction: "left" or "right".
            steps: Number of turning steps, 1 to 5.
        """
        if direction not in ("left", "right"):
            return note("direction must be left or right")
        n = clamp(steps)
        outcome, detail = world.act("turn " + direction, n, speed)
        return result(outcome, detail, "Turned %s %d step(s)." % (direction, n))

    def do_action(name: str) -> str:
        """Perform a body action.

        Args:
            name: One of stand, sit, wave, push up, dance, look left, look right, look up, look down,
                nod (yes), shake head (no), excited.
        """
        if name not in ACTIONS:
            return note("unknown action, use one of: " + ", ".join(ACTIONS))
        outcome, detail = world.act(name, 1, speed)
        return result(outcome, detail, "Did %s." % name)

    def stop() -> str:
        """Stop all motion immediately."""
        world.stop("agent")
        return note("Stopped.")

    def look() -> str:
        """Describe what the camera currently sees, with position and rough distance."""
        return note(world.describe())

    def distance() -> str:
        """Distance to the nearest obstacle straight ahead, from the ultrasonic sensor."""
        cm = world.fresh_distance()
        return note("No distance reading." if cm is None else "Obstacle %.0f cm ahead." % cm)

    def search(label: str) -> str:
        """Turn step by step until an object is in view, then stop.

        Args:
            label: Object class to look for, e.g. person, cat, dog, ball, chair, bottle, cup.
        """
        label = label_of(label)
        if runner is not None and label in ROOM_WORDS:      # "such die Küche": not a thing the camera knows
            return note(english["rooms_none"] if not room_names() else
                        english["rooms_known"] % {"rooms": ", ".join(room_names())})
        if runner is not None and getattr(world, "gait", None) in DRIVING_GAITS:
            # walks to other places too (pilot.py) instead of turning once around
            return start(search_mission(label), "search_object_started", label=label)
        for turn_no in range(SEARCH_TURNS + 1):
            found = world.find(label)
            if found is not None:
                return note("Found %s after %d turn(s). %s" % (label, turn_no, world.describe()))
            if turn_no == SEARCH_TURNS:
                break
            outcome, detail = world.act("turn left", 1, speed)
            if outcome != "done":
                return result(outcome, detail, "")
        return note("Did not find %s after a full turn." % label)

    tools = [walk, turn, do_action, stop, look, distance, search]

    def capture_frame() -> str:
        """Take one still JPEG image from the camera right now, as an image result
        (not a text description). Does not move or reconstruct anything."""
        fetch = fetch_snapshot or default_fetch_snapshot
        frame = fetch(snapshot_url)
        if frame is None:
            return note("Failed: no camera frame available.")
        return note(ImageResult(frame, "image/jpeg", "Captured one camera frame."))
    tools.append(capture_frame)

    def calculate(expression: str) -> str:
        """Work out plain arithmetic and give the result.

        Args:
            expression: The calculation with digits and + - * / ^ and parentheses, e.g. 17 * 3 or (2 + 3) / 4.
        """
        return note(info.calculate(expression))

    def current_time(what: str = "time") -> str:
        """The current local time, or today's date.

        Args:
            what: time or date.
        """
        return note(info.current_time(what, now() if now else None))

    def weather(day: str = "today") -> str:
        """The weather forecast for where the robot is, from the internet.

        Args:
            day: today or tomorrow.
        """
        return note((weather_source or info.Weather())(day))

    tools += [calculate, current_time, weather]
    if runner is None:
        return tools
    english = texts("en")

    def room_names():
        return world.room_names() if hasattr(world, "room_names") else []

    def rooms_payload():
        rooms = getattr(world, "rooms", None)
        return rooms if isinstance(rooms, dict) else {}

    def start(mission, key, **fmt):
        snapshot = world.snapshot()
        refused = runner.start(mission, snapshot, snapshot.now)
        return note(english[refused] if refused else english[key] % fmt)

    def search_mission(label):
        known = label in DETECTABLE or label in getattr(world, "learned", [])
        return SearchObjectMission(label, lang(), eyes=eyes, by_eyes=eyes is not None and not known)

    def scan_surroundings() -> str:
        """Turn once around and report everything the camera recognizes. Runs on its own; returns at once."""
        return start(ScanSurroundingsMission(lang()), "scan_surroundings_started")

    def search_object(label: str) -> str:
        """Search the room for an object: look around, move elsewhere and look again.
        Runs on its own; returns at once.

        Args:
            label: Object class to look for, e.g. person, cat, dog, ball, chair, bottle, cup.
        """
        label = label_of(label)
        if not label:
            return note("label must not be empty")
        return start(search_mission(label), "search_object_started", label=label)

    def patrol() -> str:
        """Walk a short round through the room, turning away from obstacles.
        Runs on its own; returns at once."""
        return start(PatrolMission(lang()), "patrol_started")

    def follow(label: str = "person") -> str:
        """Walk after a person or object the camera sees, keeping a little distance, until told to stop.
        Runs on its own; returns at once.

        Args:
            label: Object class to follow, usually person; or cat, dog, ball.
        """
        label = label_of(label) or "person"
        key = "follow_started_person" if label == "person" else "follow_started"
        return start(FollowMission(label, lang(), stay=True), key, label=label)

    def come_here() -> str:
        """Walk to the person in view and stop in front of them. Runs on its own; returns at once."""
        return start(FollowMission("person", lang(), stay=False), "come_here_started")

    def calibrate_step() -> str:
        """Measure the step length by walking to and from the wall ahead (needs a wall 50 to 150 cm ahead).
        Runs on its own; returns at once."""
        return start(CalibrateStepMission(lang()), "calibrate_step_started")

    def explore_room(name: str = "") -> str:
        """Map the room by walking to the edges of what is known yet, until nothing reachable is left.
        Runs on its own; returns at once.

        Args:
            name: What the room is called, e.g. Küche, Wohnzimmer; empty if not said.
        """
        name = room_label(name)
        if name:
            return start(ExploreRoomMission(lang(), label=name), "explore_named_started", label=name)
        return start(ExploreRoomMission(lang()), "explore_room_started")

    def explore_home() -> str:
        """Map the whole home: every room that can be reached from here. Runs on its own."""
        return start(ExploreHomeMission(lang()), "explore_home_started")

    def go_to_room(name: str) -> str:
        """Walk to a room the map knows by name. Runs on its own; returns at once.

        Args:
            name: The room, e.g. Küche, Wohnzimmer, Flur.
        """
        name = room_label(name)
        if not name:
            return note("name must not be empty")
        known = {n.lower(): n for n in room_names()}
        if name.lower() not in known:
            return note(english["go_room_unknown"] % {"room": name})
        name = known[name.lower()]
        return start(GoToRoomMission(name, lang()), "go_to_room_started", label=name)

    go_to_room.known_rooms = room_names              # for the keyword brain: "geh in die Werkstatt"

    def name_room(name: str) -> str:
        """Remember that the room the robot stands in is called this.

        Args:
            name: The room, e.g. Küche, Wohnzimmer, Flur.
        """
        name = room_label(name)
        if not name:
            return note("name must not be empty")
        rooms = rooms_payload()
        if rooms and rooms.get("usable") is False:
            return note(english["room_not_named"])
        world.name_room(name)
        return note(english["room_named"] % {"room": name})

    def list_rooms() -> str:
        """Which rooms the map knows, and where the robot is."""
        names = room_names()
        if not names:
            return note(english["rooms_none"])
        here = rooms_payload().get("current")
        if here:
            return note(english["rooms_known_here"] % {"rooms": join_words(names, "en"), "room": here})
        return note(english["rooms_known"] % {"rooms": join_words(names, "en")})

    def cancel_mission() -> str:
        """Cancel the running mission (scan, search, patrol, follow)."""
        return note(english["cancelled"] if runner.cancel("cancel_mission") else english["no_mission"])

    search_object.any_thing = eyes is not None
    search_object.learned = lambda: list(world.learned)      # for the keyword brain: "such meine Tasse"
    return tools + [scan_surroundings, search_object, patrol, follow, come_here, calibrate_step, explore_room,
                    explore_home, go_to_room, name_room, list_rooms, cancel_mission]


def _string(description, enum=None):
    schema = {"type": "string", "description": description}
    if enum:
        schema["enum"] = list(enum)
    return schema


def _steps():
    return {"type": "integer", "minimum": 1, "maximum": MAX_STEPS, "description": "Number of steps, 1 to 5."}


def _tool(name, description, properties=None, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []}}}


TOOL_SCHEMAS = [
    _tool("walk", "Walk forward or backward.",
          {"direction": _string("Direction.", ("forward", "backward")), "steps": _steps()}, ["direction", "steps"]),
    _tool("turn", "Turn on the spot. One step is roughly 20 to 30 degrees.",
          {"direction": _string("Direction.", ("left", "right")), "steps": _steps()}, ["direction", "steps"]),
    _tool("do_action", "Perform a body action.", {"name": _string("Action.", ACTIONS)}, ["name"]),
    _tool("stop", "Stop all motion immediately."),
    _tool("look", "Describe what the camera currently sees, with position and rough distance."),
    _tool("distance", "Distance to the nearest obstacle straight ahead, from the ultrasonic sensor."),
    _tool("search", "Turn step by step until an object is in view, then stop.",
          {"label": _string("Object class, e.g. person, cat, dog, ball, chair, bottle, cup.")}, ["label"]),
    _tool("calculate", "Work out plain arithmetic and give the result.",
          {"expression": _string("The calculation with digits and + - * / ^ and parentheses, e.g. 17 * 3.")},
          ["expression"]),
    _tool("current_time", "The current local time, or today's date.",
          {"what": _string("What to tell.", ("time", "date"))}),
    _tool("weather", "The weather forecast for where the robot is, from the internet.",
          {"day": _string("Which day.", ("today", "tomorrow"))}),
    _tool("capture_frame", "Take one still JPEG image from the camera right now, as an image result "
                           "(not a text description). Does not move or reconstruct anything."),
]
MISSION_SCHEMAS = [
    _tool("scan_surroundings", "Turn once around and report everything the camera recognizes. "
                               "Runs on its own; returns at once."),
    _tool("search_object", "Search the room for an object: look around, move elsewhere and look again. "
                           "Runs on its own; returns at once.",
          {"label": _string("Object class, e.g. person, cat, dog, ball, chair, bottle, cup.")}, ["label"]),
    _tool("patrol", "Walk a short round through the room, turning away from obstacles. "
                    "Runs on its own; returns at once."),
    _tool("follow", "Walk after a person or object the camera sees, keeping a little distance, until told to stop. "
                    "Runs on its own; returns at once.",
          {"label": _string("Object class to follow, usually person; or cat, dog, ball.")}),
    _tool("come_here", "Walk to the person in view and stop in front of them. Runs on its own; returns at once."),
    _tool("calibrate_step", "Measure the step length by walking to and from the wall ahead "
                            "(needs a wall 50 to 150 cm ahead). Runs on its own; returns at once."),
    _tool("explore_room", "Map the room by walking to the edges of what is known yet, until nothing reachable "
                          "is left. Runs on its own; returns at once.",
          {"name": _string("What the room is called, e.g. Küche, Wohnzimmer; empty if not said.")}),
    _tool("explore_home", "Map the whole home: every room that can be reached from here. Runs on its own."),
    _tool("go_to_room", "Walk to a room the map knows by name. Runs on its own; returns at once.",
          {"name": _string("The room, e.g. Küche, Wohnzimmer, Flur.")}, ["name"]),
    _tool("name_room", "Remember that the room the robot stands in is called this.",
          {"name": _string("The room, e.g. Küche, Wohnzimmer, Flur.")}, ["name"]),
    _tool("list_rooms", "Which rooms the map knows, and where the robot is."),
    _tool("cancel_mission", "Cancel the running mission (scan, search, patrol, follow)."),
]
ALL_SCHEMAS = TOOL_SCHEMAS + MISSION_SCHEMAS


def schemas_for(tools):
    """The schemas of the given tool functions."""
    names = {fn.__name__ for fn in tools}
    return [s for s in ALL_SCHEMAS if s["function"]["name"] in names]
