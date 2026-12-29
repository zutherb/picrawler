"""Language model backends. Each turns a request into a reply, calling tools.

- LiteRtBrain: Gemma 4 E2B (or any .litertlm model) on the Pi via LiteRT-LM.
  LiteRT-LM executes the Python tool functions itself.
- OpenAiBrain: any OpenAI-compatible chat server with tool calls, e.g.
  llama-server or Ollama on a Mac in the home network. No internet needed.
- ClaudeBrain: Claude via the Anthropic API (pip install anthropic). Needs
  internet and an API key; skipped for a while after a network failure.
- KeywordBrain: deterministic German/English command parser. Always
  available; the fallback when no model is loaded or reachable.
"""
import difflib
import json
import re
import time
import urllib.error
import urllib.request

from .info import spoken as info_spoken
from .missions import LABELS_DE, join_words, spoken_label, spoken_texts, texts
from .tools import ALL_SCHEMAS, label_of, schemas_for

SYSTEM_PROMPT = (
    "You are the brain of PiCrawler, a small four-legged robot. "
    "You get commands from people, usually in German. Act by calling tools; "
    "keep replies to one or two short sentences in the language of the request. "
    "Use look before saying what you see. Never invent tool results. "
    "Safety reflexes (obstacle stop) are handled elsewhere; if a tool reports "
    "a stop or refusal, say so instead of retrying more than once."
)
MAX_TOOL_ROUNDS = 6
RETRY_REMOTE_AFTER_S = 30.0


class BrainUnavailable(Exception):
    pass


class LiteRtBrain:
    """LiteRT-LM Python API (pip install litert-lm-api)."""

    name = "litert-lm"

    def __init__(self, model_path, tools, cache_dir=None, system_prompt=SYSTEM_PROMPT):
        try:
            import litert_lm
        except ImportError as e:
            raise BrainUnavailable("litert-lm-api not installed: %s" % e)
        self._litert_lm = litert_lm
        kwargs = {"backend": litert_lm.Backend.CPU()}
        if cache_dir:
            kwargs["cache_dir"] = cache_dir
        try:
            self._engine = litert_lm.Engine(model_path, **kwargs)
        except Exception as e:
            raise BrainUnavailable("cannot load %s: %s" % (model_path, e))
        self._tools = tools
        self._system_prompt = system_prompt

    def ask(self, text, context=""):
        lm = self._litert_lm
        messages = [lm.Message.system(self._system_prompt)]
        prompt = "%s\n\n%s" % (context, text) if context else text
        # A fresh conversation per request keeps the prompt short; prefill
        # time on the Pi grows with every token of history.
        with self._engine.create_conversation(messages=messages, tools=self._tools) as conversation:
            response = conversation.send_message(prompt)
        return "".join(part.get("text", "") for part in response.get("content", []) if isinstance(part, dict)).strip()

    def close(self):
        close = getattr(self._engine, "close", None)
        if close:
            close()


class OpenAiBrain:
    """OpenAI-compatible /v1/chat/completions with tool calls."""

    name = "openai-compatible"

    def __init__(self, url, model, tools, timeout=60.0, api_key=None, system_prompt=SYSTEM_PROMPT):
        self.url = url.rstrip("/") + "/v1/chat/completions" if not url.endswith("/completions") else url
        self.model = model
        self.timeout = timeout
        self.api_key = api_key
        self._tools = {fn.__name__: fn for fn in tools}
        self._schemas = schemas_for(tools)
        self._system_prompt = system_prompt
        self._down_until = 0.0

    def _post(self, body):
        # After a failure, skip this server for a while instead of waiting
        # for a timeout on every request while the Mac is asleep.
        if time.monotonic() < self._down_until:
            raise BrainUnavailable("%s skipped after a recent failure" % self.url)
        data = json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = urllib.request.Request(self.url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as e:
            self._down_until = time.monotonic() + RETRY_REMOTE_AFTER_S
            raise BrainUnavailable("%s: %s" % (self.url, e))

    def ask(self, text, context=""):
        messages = [{"role": "system", "content": self._system_prompt},
                    {"role": "user", "content": "%s\n\n%s" % (context, text) if context else text}]
        for _ in range(MAX_TOOL_ROUNDS):
            reply = self._post({"model": self.model, "messages": messages, "tools": self._schemas,
                                "temperature": 0.2})
            message = reply["choices"][0]["message"]
            calls = message.get("tool_calls") or []
            if not calls:
                return (message.get("content") or "").strip()
            messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": calls})
            for call in calls:
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""),
                                 "content": self.run_tool(call.get("function", {}))})
        return "I stopped after too many steps."

    def run_tool(self, function):
        fn = self._tools.get(function.get("name"))
        if fn is None:
            return "unknown tool %s" % function.get("name")
        try:
            args = json.loads(function.get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be an object")
            return str(fn(**args))
        except (ValueError, TypeError) as e:
            return "bad arguments: %s" % e


CLAUDE_MODEL = "claude-opus-5-5"
CLAUDE_FALLBACK_BETA = "server-side-fallback-2026-07-01"


def claude_tools(schemas=ALL_SCHEMAS):
    """Tool schemas (OpenAI format) as Anthropic tool definitions."""
    return [{"name": t["function"]["name"], "description": t["function"]["description"],
             "input_schema": t["function"]["parameters"]} for t in schemas]


class ClaudeBrain:
    """Claude with the robot's tools, via the Anthropic Messages API.

    A manual tool loop: the tools are this process's functions. Effort is
    low because a spoken reply must come quickly; server-side fallbacks
    re-run a refused request on another model inside the same call."""

    name = "claude"

    def __init__(self, tools, api_key=None, model=CLAUDE_MODEL, effort="low", timeout=20.0,
                 system_prompt=SYSTEM_PROMPT, client=None):
        try:
            import anthropic
        except ImportError as e:
            raise BrainUnavailable("anthropic not installed: %s" % e)
        self._anthropic = anthropic
        self._client = client or anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=1)
        self.model = model
        self.effort = effort
        self._tools = {fn.__name__: fn for fn in tools}
        self._schemas = [t for t in claude_tools() if t["name"] in self._tools]
        self._system_prompt = system_prompt
        self._down_until = 0.0

    def _create(self, messages):
        if time.monotonic() < self._down_until:
            raise BrainUnavailable("Claude skipped after a recent failure")
        anthropic = self._anthropic
        try:
            return self._client.beta.messages.create(
                model=self.model, max_tokens=4096, system=self._system_prompt, tools=self._schemas,
                messages=messages, output_config={"effort": self.effort},
                betas=[CLAUDE_FALLBACK_BETA], fallbacks="default")
        except anthropic.APIConnectionError as e:          # offline, hotspot mode, timeout
            self._down_until = time.monotonic() + RETRY_REMOTE_AFTER_S
            raise BrainUnavailable("no connection to Claude: %s" % e)
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            self._down_until = time.monotonic() + 10 * RETRY_REMOTE_AFTER_S
            raise BrainUnavailable("Claude rejected the API key: %s" % e)
        except anthropic.RateLimitError as e:
            self._down_until = time.monotonic() + RETRY_REMOTE_AFTER_S
            raise BrainUnavailable("Claude rate limit: %s" % e)
        except anthropic.APIStatusError as e:
            raise BrainUnavailable("Claude error %s: %s" % (e.status_code, e))

    def ask(self, text, context=""):
        messages = [{"role": "user", "content": "%s\n\n%s" % (context, text) if context else text}]
        for _ in range(MAX_TOOL_ROUNDS):
            response = self._create(messages)
            if response.stop_reason == "refusal":
                raise BrainUnavailable("Claude declined the request")
            # the whole content goes back unchanged, thinking blocks included
            messages.append({"role": "assistant", "content": response.content})
            if response.stop_reason == "pause_turn":
                continue
            calls = [b for b in response.content if b.type == "tool_use"]
            if not calls:
                return "".join(b.text for b in response.content if b.type == "text").strip()
            results = []
            for call in calls:
                output, error = self.run_tool(call.name, call.input)
                result = {"type": "tool_result", "tool_use_id": call.id, "content": output}
                if error:
                    result["is_error"] = True
                results.append(result)
            messages.append({"role": "user", "content": results})
        return "I stopped after too many steps."

    def run_tool(self, name, args):
        fn = self._tools.get(name)
        if fn is None:
            return "unknown tool %s" % name, True
        if not isinstance(args, dict):
            return "bad arguments: must be an object", True
        try:
            return str(fn(**args)), False
        except (ValueError, TypeError) as e:
            return "bad arguments: %s" % e, True


# --- keyword fallback -------------------------------------------------------
# German and English command words. They are data for recognizing speech,
# so they stay in both languages.

NUMBERS = {"ein": 1, "eins": 1, "einen": 1, "einmal": 1, "one": 1, "once": 1,
           "zwei": 2, "zweimal": 2, "two": 2, "twice": 2, "drei": 3, "dreimal": 3, "three": 3,
           "vier": 4, "viermal": 4, "four": 4, "fünf": 5, "fünfmal": 5, "five": 5}
DONE_PREFIXES = ("Walked ", "Turned ", "Did ", "Stopped.")
PATTERNS = [
    # (regex, tool name, fixed kwargs)
    (r"\b(stopp?|halt|anhalten|stehen ?bleiben)\b", "stop", {}),
    (r"\b(vorwärts|vor|geradeaus|forward|ahead)\b", "walk", {"direction": "forward"}),
    (r"\b(rückwärts|zurück|backward|back)\b", "walk", {"direction": "backward"}),
    (r"\b(links|left)\b", "turn", {"direction": "left"}),
    (r"\b(rechts|right)\b", "turn", {"direction": "right"}),
    (r"\b(setz|sitz|hinsetzen|sit)\w*", "do_action", {"name": "sit"}),
    (r"\b(steh auf|aufstehen|stand)\b", "do_action", {"name": "stand"}),
    (r"\b(wink|wave)\w*", "do_action", {"name": "wave"}),
    (r"\b(tanz|dance)\w*", "do_action", {"name": "dance"}),
    (r"\b(liegestütz|push ?up)\w*", "do_action", {"name": "push up"}),
    (r"\b(nick\w*|nod\w*)\b", "do_action", {"name": "nod"}),
    (r"\b(schüttel\w*|shake)\b", "do_action", {"name": "shake head"}),
    (r"\b(freu dich|aufgeregt|excited)\b", "do_action", {"name": "excited"}),
    (r"\b(was siehst du|siehst du|what do you see|look)\b", "look", {}),
    (r"\b(abstand|entfernung|distance)\b", "distance", {}),
]
# for objects shown to the robot (vision/imprint.py), whatever they are called
SEARCH_LEARNED = re.compile(r"\b(such\w*|find\w*|search\w*|look for|wo (ist|sind|liegt)|where (is|are|'s))\b", re.I)
SEARCH = re.compile(r"\b(?:such|find|search)\w*\s+(?:die|den|das|eine?n?|the|a)?\s*(\w+)", re.I)
# Only with the vision language model, which can look for anything. Not "finde": "ich finde die Musik toll"
SEARCH_ANYTHING = re.compile(r"\b(?:suche?|search for|look for|find)\s+(?:bitte\s+|mal\s+|nach\s+)*"
                             r"(?:den|die|das|dem|der|eine[nmr]?|ein|meine[nmr]?|mein|the|an?|my)\s+"
                             r"([\w-]+(?:\s+[\w-]+)?)\s*[.!?]*$", re.I)
# Questions the keyword brain answers itself: a Pi 4 runs no model, and the
# spoken reply comes from info.spoken()'s tables anyway (tool name, kwargs)
INFO_PATTERNS = [
    (re.compile(r"\b(wie spät|wie viel uhr|wieviel uhr|uhrzeit|what time)\b", re.I), "current_time", {"what": "time"}),
    (re.compile(r"\b(welcher tag|welches datum|datum|der wievielte|den wievielten|what day|the date)\b", re.I),
     "current_time", {"what": "date"}),
    (re.compile(r"\b(wetter|weather|regnet|regnen|rain)\b", re.I), "weather", {}),
]
TOMORROW = re.compile(r"\b(morgen|tomorrow)\b", re.I)
# Missions (with a MissionRunner): checked before any model runs, see Agent.think
MISSION_PATTERNS = [
    (re.compile(r"\b(schau dich um|sieh dich um|guck dich um|umschauen|umsehen|look around)\b", re.I),
     "scan_surroundings"),
    (re.compile(r"\b(patrouill\w*|dreh eine runde|mach eine runde|lauf eine runde|patrol)\b", re.I), "patrol"),
    (re.compile(r"\b(folge? mir|komm mit|lauf mir nach|geh mir nach|follow me)\b", re.I), "follow"),
    (re.compile(r"\b(komm (?:her|zu mir|mal her)|come here)\b", re.I), "come_here"),
    (re.compile(r"\b(kalibrier\w*|calibrat\w*)\b", re.I), "calibrate_step"),
    (re.compile(r"\b(?:erkunde?\w*|kartier\w*)\s+(?:die|unsere|meine|deine|ganze|die ganze)?\s*wohnung\b"
                r"|\b(?:erkunde?\w*|kartier\w*)\s+alle\s+(?:räume|zimmer)\b"
                r"|\b(?:explore|map)\s+the\s+(?:whole\s+)?(?:home|flat|apartment|house)\b", re.I), "explore_home"),
    (re.compile(r"\b(erkunde?\w*|kartier\w*|explore|map the room)\b", re.I), "explore_room"),
    (re.compile(r"\b(welche räume|welche zimmer|in welchem (?:raum|zimmer)|which rooms)\b", re.I), "list_rooms"),
]
# rooms: "erkunde die Küche", "geh in die Küche", "das ist die Küche" (names are data, kept as said)
EXPLORE_NAMED = re.compile(r"\b(?:erkunde?\w*|kartier\w*)\s+(?:die|das|den)\s+(\w+)", re.I)
UNNAMED = {"raum", "zimmer", "umgebung", "gegend", "wohnung", "room"}
GO_ROOM = re.compile(r"\b(?:geh|lauf|komm|krabbel|go|walk)\w*\s+(?:in die|in den|ins|zur|zum|nach|in|to the|into the)"
                     r"\s+(\w+)", re.I)
NAME_ROOM = re.compile(r"\b(?:(?:das hier|hier|das|dieser raum|this) (?:ist|is)\s+"
                       r"(?:die|das|der|unser|unsere|mein|meine|the|our|my)\s+(\w+)|(?:dieser raum|das zimmer|der raum) heißt\s+(\w+)"
                       r"|nenn\w* (?:den raum|das zimmer)\s+(\w+))", re.I)
ROOM_WORDS = {"küche", "bad", "badezimmer", "flur", "diele", "gang", "keller", "balkon", "terrasse", "garage",
              "büro", "werkstatt", "waschküche", "kitchen", "bathroom", "hall", "hallway", "bedroom", "office",
              "garden", "garten", "stube", "dachboden", "speicher", "abstellraum"}


def roomish(word):
    return word in ROOM_WORDS or word.endswith(("zimmer", "raum", "küche", "room"))


# results whose label is a detected object, not a room name
OBJECT_KEYS = {"search_object_started", "follow_started", "search_cannot"}


SEEN = re.compile(r"([a-z ]+) on the (left|center|right), ")
FOUND = re.compile(r"Found (.+?) after \d+ turn\(s\)\. (.*)", re.DOTALL)


def say_sensed(result, language):
    """What look, distance and search report, for a brain without a language model: their
    English results are written for one, with scores. None for any other result."""
    if language != "de":
        return None
    t = texts("de")
    if result == "No distance reading.":
        return "Mein Abstandssensor misst gerade nichts."
    m = re.fullmatch(r"Obstacle (\d+) cm ahead\.", result)
    if m:
        return "Vor mir ist in %s Zentimetern etwas." % m.group(1)
    m = re.fullmatch(r"Did not find (.+) after a full turn\.", result)
    if m:
        return t["not_found"] % {"label": spoken_label(m.group(1), "de")}
    m = FOUND.fullmatch(result)
    if m:
        where = next((side for label, side in SEEN.findall(m.group(2)) if label.strip() == m.group(1)), None)
        thing = spoken_label(m.group(1), "de")
        return t["found"] % {"label": thing, "where": t["where"][where]} if where else "Ich habe %s gefunden." % thing
    if result.startswith("I see: "):
        things = dict.fromkeys("%s %s" % (spoken_label(label.strip(), "de"), t["where"][side])
                               for label, side in SEEN.findall(result[len("I see: "):]))
        return "Ich sehe %s." % join_words(list(things), "de") if things else None
    if result == "Nothing recognized in view.":
        return "Ich erkenne gerade nichts."
    return t["no_camera"] if result.startswith("The camera reports nothing") else None


def say_result(result, language):
    """An English tool result (TEXTS["en"]) in `language`, or None if it has no entry."""
    english, spoken = texts("en"), spoken_texts(language)
    for key, value in english.items():
        if isinstance(value, str) and "%" not in value and result == value and key in spoken:
            return spoken[key]
    return translate(result, language)


def translate(result, language):
    """An English tool result as the spoken text of the same TEXTS entry, or None."""
    english, spoken = texts("en"), spoken_texts(language)
    templates = sorted(((k, v) for k, v in english.items() if isinstance(v, str)), key=lambda kv: -len(kv[1]))
    for key, template in templates:                    # the longest first: "rooms_known_here" before "rooms_known"
        if "%(" not in template or key not in spoken:
            continue
        pattern = re.escape(template)
        pattern = re.sub(r"%\\\((\w+)\\\)s", lambda m: "(?P<%s>.+?)" % m.group(1), pattern)
        m = re.fullmatch(pattern, result)
        if m:
            values = m.groupdict()
            if "rooms" in values:
                values["rooms"] = values["rooms"].replace(" and ", " %s " % spoken["and"])
            if "label" in values and (language == "de" or key in OBJECT_KEYS):
                values["label"] = spoken_label(values["label"], language)   # "cat" -> "eine Katze", "a cat"
            try:
                return spoken[key] % values
            except (KeyError, TypeError, ValueError):
                return None
    return None
COMPOUND = re.compile(r"\b(und|dann|danach|anschließend|and|then)\b")
# "folge dem Ball", "lauf der Katze nach": follow a known object
FOLLOW = re.compile(r"\b(?:(?:folge?|follow)\s+(?:dem|der|the)\s+(\w+)"
                    r"|(?:lauf|geh)\s+(?:dem|der)\s+(\w+)\s+(?:nach|hinterher))\b", re.I)
GERMAN_LABELS = {"katze": "cat", "hund": "dog", "person": "person", "mensch": "person", "ball": "sports ball",
                 "stuhl": "chair", "flasche": "bottle", "tasse": "cup", "becher": "cup", "ente": "duck"}
SEARCHABLE = set(GERMAN_LABELS.values()) | set(LABELS_DE)


class KeywordBrain:
    """Understands short commands without a model. Fast and predictable."""

    name = "keywords"

    def __init__(self, tools, language="de"):
        self._tools = {fn.__name__: fn for fn in tools}
        german = language == "de"
        self.language = language
        self.not_understood = "Das habe ich nicht verstanden." if german else "I did not understand that."
        self.confirm = "Okay."

    def mission(self, text):
        """Start or cancel a mission for a matching phrase, without a model.
        Returns the spoken reply, or None if the text is no mission request."""
        if "search_object" not in self._tools:
            return None
        lowered = text.lower()
        if COMPOUND.search(lowered):
            return None               # "dreh dich und dann komm her": the model handles sequences

        for pattern, tool in MISSION_PATTERNS:
            if pattern.search(lowered) and tool in self._tools:
                if tool == "explore_room":
                    m = EXPLORE_NAMED.search(lowered)
                    if m and m.group(1) not in UNNAMED:
                        return self._room_reply(self._tools["explore_room"](m.group(1)))
                return self._mission_reply(tool, self._tools[tool]())
        m = NAME_ROOM.search(lowered)
        if m and "name_room" in self._tools:
            word = m.group(1) or m.group(2) or m.group(3)
            if m.group(1) is None or roomish(word) or word in self._known_rooms():   # "das ist der Hammer" is not
                return self._room_reply(self._tools["name_room"](word))
        m = GO_ROOM.search(lowered)
        if m and "go_to_room" in self._tools and m.group(1) not in UNNAMED \
                and (roomish(m.group(1)) or m.group(1) in self._known_rooms()):
            return self._room_reply(self._tools["go_to_room"](m.group(1)))
        m = FOLLOW.search(lowered)
        if m:
            word = m.group(1) or m.group(2)
            label = label_of(GERMAN_LABELS.get(word, word))
            if label in SEARCHABLE:
                return self._mission_reply("follow", self._tools["follow"](label), label)
        if SEARCH_LEARNED.search(lowered):
            learned = getattr(self._tools["search_object"], "learned", list)()
            for name in sorted(learned, key=len, reverse=True):          # "rote tasse" before "tasse"
                if re.search(r"(?<!\w)%s(?!\w)" % re.escape(name), lowered):
                    return self._mission_reply("search_object", self._tools["search_object"](name), name)
        m = SEARCH.search(lowered)
        if m:
            # only known objects: "ich finde dich toll" must not send the robot searching for "dich"
            word = m.group(1)
            label = label_of(GERMAN_LABELS.get(word, word))
            if label in SEARCHABLE:
                return self._mission_reply("search_object", self._tools["search_object"](label), label)
        m = SEARCH_ANYTHING.search(lowered)
        if m and getattr(self._tools["search_object"], "any_thing", False) \
                and not roomish(m.group(1)) and m.group(1) not in UNNAMED | self._known_rooms():
            thing = m.group(1)
            close = difflib.get_close_matches(thing, GERMAN_LABELS, 1, 0.9)       # "flashe"
            label = GERMAN_LABELS[close[0]] if close else thing
            return self._mission_reply("search_object", self._tools["search_object"](label), label)
        return None

    def _known_rooms(self):
        known = getattr(self._tools.get("go_to_room"), "known_rooms", None)
        return {n.lower() for n in known()} if known else set()

    def _said(self, result):
        """A finished movement is "Okay.", but "Did not find duck ..." is none."""
        if result.startswith(DONE_PREFIXES) and not result.startswith("Did not "):
            return self.confirm
        return say_sensed(result, self.language) or translate(result, self.language) or result

    def _room_reply(self, result):
        return translate(result, self.language) or self._mission_reply(None, result)

    def _mission_reply(self, tool, result, label=None):
        # tool results are English (TEXTS["en"]); say the same in our language
        english, spoken = texts("en"), texts(self.language)
        for key, value in english.items():
            if isinstance(value, str) and "%" not in value and result == value:
                return spoken[key]
        if not result.startswith("Started"):
            filled = translate(result, self.language)     # e.g. "Known rooms: ..." -> "Ich kenne ..."
            if filled:
                return filled
        if result.startswith("Started"):
            return spoken[tool + "_started"] % {"label": spoken_label(label, self.language) if label else ""}
        return result

    def info(self, text):
        """Spoken answer to a time, date or weather question, else None."""
        for pattern, tool, kwargs in INFO_PATTERNS:
            if pattern.search(text) and tool in self._tools:
                if tool == "weather":
                    kwargs = {"day": "tomorrow" if TOMORROW.search(text) else "today"}
                result = self._tools[tool](**kwargs)
                return info_spoken(result, self.language) or str(result)
        return None

    def ask(self, text, context=""):
        lowered = text.lower()
        answer = self.info(lowered)
        if answer is not None:
            return answer
        m = SEARCH.search(lowered)
        if m:
            word = m.group(1)
            result = self._tools["search"](GERMAN_LABELS.get(word, word))
            return self._said(result)
        for pattern, tool, kwargs in PATTERNS:
            if re.search(pattern, lowered):
                if tool in ("walk", "turn"):
                    kwargs = dict(kwargs, steps=self._steps(lowered))
                result = self._tools[tool](**kwargs)
                # Tool texts are English for the model; a plain movement only
                # needs a short confirmation the voice can say.
                return self._said(result)
        return self.not_understood

    @staticmethod
    def _steps(text):
        m = re.search(r"\b(\d+)\b", text)
        if m:
            return int(m.group(1))
        for word, n in NUMBERS.items():
            if re.search(r"\b%s\b" % word, text):
                return n
        return 1
