"""Robot tools for the language model.

LiteRT-LM builds the tool schema from each function's docstring and type
hints, so they are plain functions with Google-style docstrings. The same
functions back the OpenAI-compatible backend via TOOL_SCHEMAS. Loops such
as "turn until you see X" live here, not in the model: the small model only
decides what to do, the code does the repetitive part.

With a MissionRunner, four macro tools start or cancel missions
(missions.py) and return at once; the agent's tick loop runs them.
"""
from .missions import (CalibrateStepMission, ExploreRoomMission, FollowMission, PatrolMission,
                       ScanSurroundingsMission, SearchObjectMission, texts)

MAX_STEPS = 5
ACTIONS = ("stand", "sit", "wave", "push up", "dance", "look left", "look right", "look up", "look down",
           "nod", "shake head", "excited")
SEARCH_TURNS = 8


def label_of(label):
    """Detection class for a label the model or a person said."""
    label = (label or "").strip().lower()[:64]
    return "sports ball" if label in ("ball", "football") else label


def build_tools(world, speed=60, log=None, runner=None, language="de"):
    """Return the tool functions bound to a World (plus the mission tools
    when a MissionRunner is given)."""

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
        """Turn on the spot.

        Args:
            direction: "left" or "right".
            steps: Number of turning steps, 1 to 5. One step is roughly 20 to 30 degrees.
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
    if runner is None:
        return tools
    english = texts("en")

    def start(mission, key, **fmt):
        snapshot = world.snapshot()
        refused = runner.start(mission, snapshot, snapshot.now)
        return note(english[refused] if refused else english[key] % fmt)

    def scan_surroundings() -> str:
        """Turn once around and report everything the camera recognizes. Runs on its own; returns at once."""
        return start(ScanSurroundingsMission(language), "scan_surroundings_started")

    def search_object(label: str) -> str:
        """Search the room for an object: look around, move elsewhere and look again. Runs on its own.

        Args:
            label: Object class to look for, e.g. person, cat, dog, ball, chair, bottle, cup.
        """
        label = label_of(label)
        if not label:
            return note("label must not be empty")
        return start(SearchObjectMission(label, language), "search_object_started", label=label)

    def patrol() -> str:
        """Walk a short round through the room, turning away from obstacles. Runs on its own."""
        return start(PatrolMission(language), "patrol_started")

    def follow(label: str = "person") -> str:
        """Walk after a person or object the camera sees, keeping a little distance, until told to stop.

        Args:
            label: Object class to follow, usually person; or cat, dog, ball.
        """
        label = label_of(label) or "person"
        key = "follow_started_person" if label == "person" else "follow_started"
        return start(FollowMission(label, language, stay=True), key, label=label)

    def come_here() -> str:
        """Walk to the person in view and stop in front of them."""
        return start(FollowMission("person", language, stay=False), "come_here_started")

    def calibrate_step() -> str:
        """Measure the step length by walking to and from the wall ahead (needs a wall 50 to 150 cm ahead)."""
        return start(CalibrateStepMission(language), "calibrate_step_started")

    def explore_room() -> str:
        """Map the room by walking to the edges of what is known yet, until nothing reachable is left."""
        return start(ExploreRoomMission(language), "explore_room_started")

    def cancel_mission() -> str:
        """Cancel the running mission (scan, search, patrol, follow)."""
        return note(english["cancelled"] if runner.cancel("cancel_mission") else english["no_mission"])

    return tools + [scan_surroundings, search_object, patrol, follow, come_here, calibrate_step, explore_room,
                    cancel_mission]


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
                          "is left. Runs on its own; returns at once."),
    _tool("cancel_mission", "Cancel the running mission (scan, search, patrol, follow)."),
]
ALL_SCHEMAS = TOOL_SCHEMAS + MISSION_SCHEMAS


def schemas_for(tools):
    """The schemas of the given tool functions."""
    names = {fn.__name__ for fn in tools}
    return [s for s in ALL_SCHEMAS if s["function"]["name"] in names]
