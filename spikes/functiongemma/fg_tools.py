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
            name: stand, sit, wave, push up, dance, look left, look right, look up, look down,
                nod, shake head, excited.
        ''',
    "stop": "Stop all motion.",
    "look": "Describe what the camera sees.",
    "distance": "Distance to the obstacle ahead.",
    "search": '''Turn until an object is in view.

        Args:
            label: Object class, e.g. cat, person, ball.
        ''',
    # Mission macro tools (services/agent/missions.py), only present when
    # build_tools() gets a MissionRunner. Not trained yet: see README, "Round 5".
    "scan_surroundings": "Look all around and say what is there.",
    "search_object": '''Search the room for an object.

        Args:
            label: Object class, e.g. cat, person, ball.
        ''',
    "patrol": "Walk a round through the room.",
    "follow": '''Walk after a person or object.

        Args:
            label: person, cat, dog, ball.
        ''',
    "come_here": "Walk to the person in view.",
    "cancel_mission": "Cancel the running mission.",
}


def short(tools):
    out = []
    for fn in tools:
        @functools.wraps(fn)
        def wrapper(*args, _fn=fn, **kwargs):
            return _fn(*args, **kwargs)
        wrapper.__doc__ = SHORT_DOCS[fn.__name__]
        out.append(wrapper)
    return out
