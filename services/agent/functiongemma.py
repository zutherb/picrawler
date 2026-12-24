"""Fast command brain: FunctionGemma 270M fine-tuned on the robot's tools.

The model comes from spikes/functiongemma/ (synthetic commands, int8
.litertlm with prefill signatures 32 and 512). There is one model per
language (German rounds 1-5c, English en1); `language` picks the matching
developer prompt and fixed replies, it must match the model. On the Pi 5 it turns a
command into a tool call in 0.5-1 s; Gemma 4 E2B needs ~20 s.

Speed comes from three things:

- The fixed part of the prompt (instruction + tool declarations, ~390
  tokens) is prefilled once at start-up. Every request clones that session
  and prefills only its own turn (~15 tokens, the 32-token signature).
- The model only picks the tool. When every call succeeded with a plain
  movement, the spoken reply comes from a table, not from a second model
  pass. Only results that need words (look, distance, search, refusals,
  stops) go back to the model for one short sentence.
- The prompt is written here in FunctionGemma's own format with the short
  tool descriptions it was trained on, bypassing LiteRT-LM's chat template.

The small-vocabulary model (German round 9, about 6000 of 262144 tokens)
learned the tools without their declarations: tools_in_prompt = false leaves
them out. missions and info still say which tools it may call.

Each model knows one language and is weak at free conversation; with
chat = "next" in [functiongemma] a request without a tool call is handed to
the next brain (e.g. Gemma 4 or a server in the LAN).

It also learned a list of phrasings rather than their meaning: unseen
wordings sometimes map to a wrong movement ("Verabschiede dich" -> walk
backward). Before a movement runs, the model's own log-probability of its
call is measured (one scoring pass, ~1 s on the Pi); below min_score the
robot does not move and says so (unsure = "ask") or hands the request to
the next brain (unsure = "next"). On 94 test commands a threshold of -0.3
kept 7 of 13 wrong calls from running and held back 4 of 81 right ones.
"""
import re

from .brains import BrainUnavailable, say_result
from .info import spoken as info_spoken
from .numwords import math_digits

PROMPT = ("You control PiCrawler, a small four-legged robot. Commands come in German. "
          "Call the matching tool, then answer in one short German sentence.")
PROMPT_EN = ("You control PiCrawler, a small four-legged robot. Commands come in English. "
             "Call the matching tool, then answer in one short English sentence.")
PROMPTS = {"de": PROMPT, "en": PROMPT_EN}

# The short tool declarations the model was trained on (spikes/functiongemma/
# fg_tools.py): name, description, [(parameter, description, type[, optional])].
# The mission tools only go into the prompt with missions = true, for a model
# trained on them (round 5): an older model has not seen them, and changing
# the prefilled prompt costs accuracy on the trained ones. Fixed mission
# phrases are handled before any model either way (KeywordBrain.mission).
DECLARATIONS = [
    ("walk", "Walk.", [("direction", "forward or backward.", "STRING"), ("steps", "1 to 5.", "INTEGER")]),
    ("turn", "Turn on the spot.", [("direction", "left or right.", "STRING"), ("steps", "1 to 5.", "INTEGER")]),
    ("do_action", "Body action.",
     [("name", "stand, sit, wave, push up, dance, look left, look right, look up, look down.", "STRING")]),
    ("stop", "Stop all motion.", []),
    ("look", "Describe what the camera sees.", []),
    ("distance", "Distance to the obstacle ahead.", []),
    ("search", "Turn until an object is in view.", [("label", "Object class, e.g. cat, person, ball.", "STRING")]),
]

ROOM = ("name", "Room name, e.g. Küche.", "STRING")
MISSION_DECLARATIONS = [
    ("scan_surroundings", "Look all around and say what is there.", []),
    ("search_object", "Search the whole room for an object.",
     [("label", "Object class, e.g. cat, person, ball.", "STRING")]),
    ("patrol", "Walk a round through the room.", []),
    ("follow", "Walk after a person or object.", [("label", "person, cat, dog, ball.", "STRING", True)]),
    ("come_here", "Walk to the person in view.", []),
    ("calibrate_step", "Measure the step length.", []),
    ("explore_room", "Map this room.", [("name", "Room name if said, e.g. Küche.", "STRING", True)]),
    ("explore_home", "Map every room of the home.", []),
    ("go_to_room", "Walk to a named room.", [ROOM]),
    ("name_room", "Name the room the robot is in.", [ROOM]),
    ("list_rooms", "Which rooms are known.", []),
    ("cancel_mission", "Cancel the running mission.", []),
]
MISSION_TOOLS = {d[0] for d in MISSION_DECLARATIONS}
# Information tools (services/agent/info.py), trained from de-round6 /
# en-round2 on; like the missions only in the prompt with info = true.
INFO_DECLARATIONS = [
    ("calculate", "Work out arithmetic.", [("expression", "Digits and + - * / ^, e.g. 17 * 3.", "STRING")]),
    ("current_time", "The time or the date.", [("what", "time or date.", "STRING", True)]),
    ("weather", "The weather forecast.", [("day", "today or tomorrow.", "STRING", True)]),
]
INFO_TOOLS = {d[0] for d in INFO_DECLARATIONS}

# Allowed values of the enum-like parameters, as the declarations say them.
# A call outside these (an invented tool, "turn up") does not run: the model
# would otherwise explain the tool's error message in its own words.
CHOICES = {
    ("walk", "direction"): ("forward", "backward"),
    ("turn", "direction"): ("left", "right"),
    ("do_action", "name"): ("stand", "sit", "wave", "push up", "dance", "look left", "look right", "look up",
                            "look down"),
    ("current_time", "what"): ("time", "date"),
    ("weather", "day"): ("today", "tomorrow"),
}

CALL = re.compile(r"<start_function_call>call:(\w+)\{(.*?)\}<end_function_call>", re.S)
ARG = re.compile(r"(\w+):(?:<escape>(.*?)<escape>|([^,}]*))", re.S)

# Spoken confirmations for movements that went through (data, per language).
REPLIES = {
    "de": {
        "steps": {1: "einen Schritt", 2: "zwei Schritte", 3: "drei Schritte", 4: "vier Schritte", 5: "fünf Schritte"},
        "walk": {"forward": "Ich bin %s vorwärts gegangen.", "backward": "Ich bin %s zurückgegangen."},
        "turn": {"left": "Ich habe mich nach links gedreht.", "right": "Ich habe mich nach rechts gedreht."},
        "action": {"stand": "Ich stehe.", "sit": "Ich sitze.", "wave": "Hallo!", "push up": "Liegestütze erledigt.",
                   "dance": "Das war mein Tanz.", "look left": "Ich schaue nach links.",
                   "look right": "Ich schaue nach rechts.", "look up": "Ich schaue nach oben.",
                   "look down": "Ich schaue nach unten.", "nod": "Ja!", "shake head": "Nein.", "excited": "Juhu!"},
        "stop": "Ich stoppe.", "done": "Erledigt.",
        "not_sure": "Das habe ich nicht sicher verstanden. Sag es bitte noch einmal anders.",
    },
    "en": {
        "steps": {1: "one step", 2: "two steps", 3: "three steps", 4: "four steps", 5: "five steps"},
        "walk": {"forward": "I walked %s forward.", "backward": "I walked %s back."},
        "turn": {"left": "I turned left.", "right": "I turned right."},
        "action": {"stand": "I'm standing.", "sit": "I'm sitting.", "wave": "Hello!", "push up": "Push-ups done.",
                   "dance": "That was my dance.", "look left": "I'm looking left.",
                   "look right": "I'm looking right.", "look up": "I'm looking up.",
                   "look down": "I'm looking down.", "nod": "Yes!", "shake head": "No.", "excited": "Yay!"},
        "stop": "Stopping.", "done": "Done.",
        "not_sure": "I'm not sure I understood that. Please say it another way.",
    },
}
DONE_PREFIXES = ("Walked ", "Turned ", "Did ", "Stopped.")
MOVES = ("walk", "turn", "do_action")
NOT_SURE = REPLIES["de"]["not_sure"]


def _escape(text):
    return "<escape>%s<escape>" % text


def declaration(name, description, params):
    """One declaration as the chat template renders it (spikes/functiongemma/make_tools.py checks)."""
    if params:
        props = ",".join("%s:{description:%s,type:%s}" % (p[0], _escape(p[1]), _escape(p[2])) for p in params)
        required = ",".join(_escape(p[0]) for p in params if len(p) < 4 or not p[3])
        parameters = "{properties:{%s},%stype:%s}" % (props, "required:[%s]," % required if required else "",
                                                      _escape("OBJECT"))
    else:
        parameters = "{type:%s}" % _escape("OBJECT")
    return ("<start_function_declaration>declaration:%s{description:%s,parameters:%s}<end_function_declaration>"
            % (name, _escape(description), parameters))


def prefix(prompt=PROMPT, missions=False, info=False, tools_in_prompt=True):
    """System turn with the tool declarations, prefilled once. A model trained
    without them (tools_in_prompt = false) gets the instruction only."""
    if not tools_in_prompt:
        return "<start_of_turn>developer\n%s<end_of_turn>\n" % prompt
    declarations = DECLARATIONS + (MISSION_DECLARATIONS if missions else []) + (INFO_DECLARATIONS if info else [])
    return "<start_of_turn>developer\n%s%s<end_of_turn>\n" % (prompt, "".join(declaration(*d) for d in declarations))


def clean(text):
    """User text without characters that could form control tokens."""
    return re.sub(r"[<>]", " ", text).strip()


def user_turn(text):
    return "<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n" % clean(text)


def response_turn(results):
    """Tool results in the format the model saw in training."""
    return "".join("<start_function_response>response:%s{value:%s}<end_function_response>"
                   % (name, _escape(clean(str(value)))) for name, value in results)


def parse(output):
    """Model output -> ([(tool, {arg: value})], text outside the calls)."""
    calls = []
    for name, body in CALL.findall(output):
        args = {}
        for key, escaped, plain in ARG.findall(body):
            value = escaped if escaped or not plain else plain.strip()
            if not escaped and re.fullmatch(r"-?\d+", value or ""):
                value = int(value)
            args[key] = value
        calls.append((name, args))
    text = CALL.sub("", output)
    text = re.sub(r"<[a-z_]+>", "", text).strip()
    return calls, text


def declared(missions=False, info=False):
    """{tool: (required parameters, all parameters)} of the prompt's declarations."""
    declarations = DECLARATIONS + (MISSION_DECLARATIONS if missions else []) + (INFO_DECLARATIONS if info else [])
    return {name: ({p[0] for p in params if len(p) < 4 or not p[3]}, {p[0] for p in params})
            for name, _, params in declarations}


def invalid(calls, tools):
    """Why the calls must not run (unknown tool, missing/unknown parameter,
    value outside the declared choices), or None. tools: declared()."""
    for name, args in calls:
        if name not in tools:
            return "unknown tool %s" % name
        required, allowed = tools[name]
        if not required <= set(args) or not set(args) <= allowed:
            return "bad parameters for %s: %s" % (name, sorted(args))
        for key, value in args.items():
            choices = CHOICES.get((name, key))
            if choices and value not in choices:
                return "%s %s=%r not in %s" % (name, key, value, choices)
            if key == "steps" and not isinstance(value, int):
                return "%s steps=%r is not a number" % (name, value)
    return None


def confirmation(calls, results, language="de"):
    """Fixed reply if every call was a movement that went through or a
    mission tool whose result has a spoken text, else None."""
    if not calls:
        return None
    words = REPLIES.get(language, REPLIES["en"])
    if all(name in INFO_TOOLS for name, _ in calls):
        said = [info_spoken(r, language) for r in results]
        return " ".join(said) if all(said) else None
    if all(name in MISSION_TOOLS or name == "search" for name, _ in calls):
        spoken = [say_result(str(r), language) for r in results]      # search may start a mission, too
        if not all(spoken) and any(name == "search" for name, _ in calls):
            return None
        return " ".join(spoken) if all(spoken) else None
    if not all(str(r).startswith(DONE_PREFIXES) for r in results):
        return None
    parts = []
    for name, args in calls:
        if name == "walk":
            steps = args.get("steps")
            steps = max(1, min(5, steps)) if isinstance(steps, int) else 1
            direction = args.get("direction")
            parts.append(words["walk"][direction] % words["steps"][steps] if direction in words["walk"]
                         else words["done"])
        elif name == "turn":
            parts.append(words["turn"].get(args.get("direction"), words["done"]))
        elif name == "do_action":
            parts.append(words["action"].get(args.get("name"), words["done"]))
        elif name == "stop":
            parts.append(words["stop"])
        else:
            return None
    return " ".join(parts)


class FunctionGemmaBrain:
    """Commands -> tool calls with the fine-tuned FunctionGemma via LiteRT-LM."""

    name = "functiongemma"

    def __init__(self, model_path, tools, cache_dir=None, chat="self", max_calls=3, min_score=-0.3,
                 unsure="ask", engine=None, missions=False, language="de", info=False, hand_on=None,
                 tools_in_prompt=True):
        try:
            if engine is None:
                try:
                    import litert_lm
                except ImportError as e:
                    raise BrainUnavailable("litert-lm-api not installed: %s" % e)
                kwargs = {"backend": litert_lm.Backend.CPU()}
                if cache_dir:
                    kwargs["cache_dir"] = cache_dir
                engine = litert_lm.Engine(model_path, **kwargs)
            self._engine = engine
            self._base = self._engine.create_session(apply_prompt_template=False, max_output_tokens=96)
            self._base.run_prefill([prefix(PROMPTS.get(language, PROMPT_EN), missions=missions, info=info,
                                           tools_in_prompt=tools_in_prompt)])
        except BrainUnavailable:
            raise
        except Exception as e:
            raise BrainUnavailable("cannot load %s: %s" % (model_path, e))
        self._tools = {fn.__name__: fn for fn in tools}
        self.chat = self._chat = chat
        self.max_calls = max_calls
        self.min_score = min_score        # None: never check
        self.unsure = unsure
        self.hand_on = self._hand_on = hand_on    # fn(text) -> True: hand an unsure call on even if unsure = "ask"
        self.language = language
        self.info = info
        self._declared = declared(missions, info)
        self.last_score = None
        self.last_invalid = None

    def set_talk(self, talk=None):
        """Who answers what is no command: "self", "next" (the next brain) or None (as configured)."""
        self.chat = talk or self._chat
        self.hand_on = None if talk == "self" else self._hand_on      # "self": ask back when unsure

    def _generate(self, text):
        session = self._base.clone()
        try:
            session.run_prefill([text])
            return session.run_decode().texts[0]
        finally:
            session.close()

    def _score(self, turn, output):
        """Log-probability of the model's own output (0 = certain)."""
        session = self._base.clone()
        try:
            session.run_prefill([turn])
            return session.run_text_scoring([output]).scores[0]
        finally:
            session.close()

    def ask(self, text, context=""):
        # context (robot state) is ignored: the model was trained without it
        # and uses look/distance when it needs to know.
        if self.info:
            text = math_digits(text, self.language)     # the model copies digits, it misreads number words
        turn = user_turn(text)
        output = self._generate(turn)
        calls, reply = parse(output)
        if not calls:
            if self.chat == "next":
                raise BrainUnavailable("no tool call, handing the request to the next brain")
            return reply
        calls = calls[:self.max_calls]
        self.last_score = None
        self.last_invalid = invalid(calls, self._declared)
        if self.last_invalid:
            if self.unsure == "next" or (self.hand_on is not None and self.hand_on(text)):
                raise BrainUnavailable("invalid call %s: %s" % (calls, self.last_invalid))
            return REPLIES.get(self.language, REPLIES["en"])["not_sure"]
        if self.min_score is not None and any(name in MOVES or name in MISSION_TOOLS for name, _ in calls):
            self.last_score = self._score(turn, output)
            if self.last_score < self.min_score:
                if self.unsure == "next" or (self.hand_on is not None and self.hand_on(text)):
                    raise BrainUnavailable("unsure about %s (score %.2f)" % (calls, self.last_score))
                return REPLIES.get(self.language, REPLIES["en"])["not_sure"]
        results = [(name, self.run_tool(name, args)) for name, args in calls]
        fixed = confirmation(calls, [r for _, r in results], self.language)
        if fixed:
            return fixed
        _, reply = parse(self._generate(turn + output + response_turn(results)))
        return reply

    def run_tool(self, name, args):
        fn = self._tools.get(name)
        if fn is None:
            return "unknown tool %s" % name
        try:
            result = fn(**args)
            return result if isinstance(result, str) else str(result)    # keeps an InfoResult
        except TypeError as e:
            return "bad arguments: %s" % e

    def close(self):
        for obj in (getattr(self, "_base", None), getattr(self, "_engine", None)):
            close = getattr(obj, "close", None)
            if close:
                close()
