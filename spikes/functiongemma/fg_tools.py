"""The robot's tools with short docstrings, for the fine-tuned FunctionGemma.

LiteRT-LM builds the function declarations in the prompt from each tool's
docstring. The long docstrings in services/agent/tools.py are written for
Gemma 4, which has to understand the tools from them; the fine-tuned 270M
model learns the meaning from the training data, so short declarations do
the job and halve the prompt (faster prefill on the Pi, faster training).

The wrappers keep name, signature and behaviour of the real tools.
"""
import functools

SHORT_DOCS = {
    "walk": '''Walk.

        Args:
            direction: forward or backward.
            steps: 1 to 5.
        ''',
    "turn": '''Turn on the spot.

        Args:
            direction: left or right.
            steps: 1 to 5.
        ''',
    "do_action": '''Body action.

        Args:
            name: stand, sit, wave, push up, dance, look left, look right, look up, look down.
        ''',
    "stop": "Stop all motion.",
    "look": "Describe what the camera sees.",
    "distance": "Distance to the obstacle ahead.",
    "search": '''Turn until an object is in view.

        Args:
            label: Object class, e.g. cat, person, ball.
        ''',
    # Mission macro tools (services/agent/missions.py), present when
    # build_tools() gets a MissionRunner. Trained from round 5 on.
    "scan_surroundings": "Look all around and say what is there.",
    "search_object": '''Search the whole room for an object.

        Args:
            label: Object class, e.g. cat, person, ball.
        ''',
    "patrol": "Walk a round through the room.",
    "follow": '''Walk after a person or object.

        Args:
            label: person, cat, dog, ball.
        ''',
    "come_here": "Walk to the person in view.",
    "calibrate_step": "Measure the step length.",
    "explore_room": '''Map this room.

        Args:
            name: Room name if said, e.g. Küche.
        ''',
    "explore_home": "Map every room of the home.",
    "go_to_room": '''Walk to a named room.

        Args:
            name: Room name, e.g. Küche.
        ''',
    "name_room": '''Name the room the robot is in.

        Args:
            name: Room name, e.g. Küche.
        ''',
    "list_rooms": "Which rooms are known.",
    "cancel_mission": "Cancel the running mission.",
    # Information tools (services/agent/info.py). Trained from de-round6 /
    # en-round2 on; last in the prompt, as functiongemma.INFO_DECLARATIONS.
    "calculate": '''Work out arithmetic.

        Args:
            expression: Digits and + - * / ^, e.g. 17 * 3.
        ''',
    "current_time": '''The time or the date.

        Args:
            what: time or date.
        ''',
    "weather": '''The weather forecast.

        Args:
            day: today or tomorrow.
        ''',
}
INFO = ("calculate", "current_time", "weather")


def short(tools, info=False):
    """The tools FunctionGemma knows, with their short docs. Tools only the
    larger brains get (capture_frame: an image result) are left out, as in
    services/agent/functiongemma.DECLARATIONS; the information tools only
    with info, and then last (the prompt's order)."""
    out = []
    tools = [fn for fn in tools if fn.__name__ not in INFO] + ([fn for fn in tools if fn.__name__ in INFO] if info else [])
    for fn in tools:
        if fn.__name__ not in SHORT_DOCS:
            continue
        @functools.wraps(fn)
        def wrapper(*args, _fn=fn, **kwargs):
            return _fn(*args, **kwargs)
        wrapper.__doc__ = SHORT_DOCS[fn.__name__]
        out.append(wrapper)
    return out
