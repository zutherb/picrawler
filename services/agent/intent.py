"""Intent classifier for commands without a language model (Pi 4).

A linear model over hashed character and word n-grams: the text is split
into words, every word contributes its character 2..5-grams (with word
boundaries, so ASR slips like "rotor"/"roboter" still share features)
plus word unigrams and bigrams. Each feature is hashed (crc32) into one
of 2**bits buckets; the class scores are the sums of the matching weight
rows plus a bias, softmax gives the confidence.

Training lives in spikes/intent/ (make_data.py, train.py with scikit-learn,
evaluate.py against the keyword rules); it imports hashed() from here, so
training and the robot split text identically. intent.npz next to this
file is the shipped model, trained only on generated text.
The model file is a .npz with weights (buckets x classes, float16),
bias, classes and bits. Inference needs numpy only.
"""
import os
import re
import zlib

DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "intent.npz")
WORD = re.compile(r"[a-zäöüß0-9]+")


def words(text):
    return WORD.findall(text.lower())


def features(text):
    """Feature strings of `text` (duplicates kept: counts matter)."""
    ws = words(text)
    out = ["w:" + w for w in ws]
    out += ["b:%s_%s" % pair for pair in zip(ws, ws[1:])]
    for w in ws:
        padded = "<%s>" % w
        for n in range(2, 6):
            out += ["c:" + padded[i:i + n] for i in range(len(padded) - n + 1)]
    return out


def bucket(feature, bits):
    return zlib.crc32(feature.encode("utf-8")) & ((1 << bits) - 1)


def hashed(text, bits):
    """{bucket: count} of the text's features."""
    counts = {}
    for f in features(text):
        b = bucket(f, bits)
        counts[b] = counts.get(b, 0) + 1
    return counts


class IntentModel:
    """Loaded classifier: predict(text) -> [(class, probability), ...] best first."""

    def __init__(self, path):
        import numpy as np
        self._np = np
        data = np.load(path, allow_pickle=False)
        self.weights = data["weights"].astype(np.float32)
        self.bias = data["bias"].astype(np.float32)
        self.classes = [str(c) for c in data["classes"]]
        self.bits = int(data["bits"])

    def scores(self, text):
        np = self._np
        counts = hashed(text, self.bits)
        if not counts:
            return self.bias.copy()
        # l2-normalized counts, as at training time
        idx = np.fromiter(counts.keys(), dtype=np.int64)
        val = np.fromiter(counts.values(), dtype=np.float32)
        val /= np.sqrt((val * val).sum())
        return val @ self.weights[idx] + self.bias

    def predict(self, text, top=3):
        np = self._np
        s = self.scores(text)
        p = np.exp(s - s.max())
        p /= p.sum()
        order = np.argsort(-p)[:top]
        return [(self.classes[i], float(p[i])) for i in order]


# --- brain -------------------------------------------------------------------

from .brains import (DONE_PREFIXES, GERMAN_LABELS, SEARCHABLE, TOMORROW, UNNAMED, KeywordBrain, say_sensed,  # noqa: E402
                     roomish)
from .info import spoken as info_spoken  # noqa: E402
from .numwords import to_digits  # noqa: E402
from .tools import label_of  # noqa: E402

# "geh vor und dann dreh dich": parts run one after the other
SEQUENCE = re.compile(r"\b(?:und dann|und danach|dann|danach|anschließend|and then|then|afterwards)\b", re.I)
AND = re.compile(r"\b(?:und|and)\b", re.I)     # "setz dich hin und wink": only if every part is a command
NEGATION = re.compile(r"\b(nicht|nie|kein|keine|keinen|don'?t|do not|not|never)\b", re.I)
STOP = re.compile(r"\b(stopp?|halt|anhalten|stehen ?bleiben)\b", re.I)
ARGLESS = {"stop", "look", "distance", "come_here", "scan_surroundings", "patrol", "explore_home", "list_rooms",
           "calibrate_step", "cancel_mission"}
MISSIONS = {"come_here", "scan_surroundings", "patrol", "explore_home", "list_rooms", "calibrate_step",
            "cancel_mission", "search_object", "follow", "explore_room", "go_to_room", "name_room"}
OPERATORS = [(r"\bgeteilt durch\b|\bdivided by\b|\bdurch\b|\bover\b", "/"), (r"\bplus\b|\badded to\b", "+"),
             (r"\bminus\b|\bweniger\b", "-"), (r"\bmal\b|\btimes\b|\bmultipliziert mit\b|\bmultiplied by\b", "*"),
             (r"\bhoch\b|\bto the power of\b", "^")]


def find_object(text):
    """Detection label of the first known object word ("Katze" -> "cat"), or None."""
    ws = words(text)
    for a, b in zip(ws, ws[1:]):          # "teddy bear", "cell phone"
        if label_of(a + " " + b) in SEARCHABLE:
            return label_of(a + " " + b)
    for w in ws:
        for form in (w, w[:-1], w[:-2]):   # "katzen", "hunde", "bälle" stays unknown
            label = label_of(GERMAN_LABELS.get(form, form))
            if form and label in SEARCHABLE:
                return label
    return None


def find_room(text, known=()):
    """Room name in `text`: a known one or a room word ("küche", "kinderzimmer",
    "living room"), not a generic "zimmer"/"raum"; None if there is none."""
    ws = words(text)
    for a, b in zip(ws, ws[1:]):
        if b == "room" and a not in ("the", "this", "a", "my", "our", "whole"):
            return a + " " + b
    return next((w for w in ws if w not in UNNAMED and (w in known or roomish(w))), None)


def expression(text, language):
    """Arithmetic in `text` as an expression calculate() takes, or None."""
    t = " " + to_digits(text.lower(), language) + " "
    half = re.search(r"\b(?:hälfte von|half of)\s+(\d+(?:[.,]\d+)?)", t)
    if half:
        return half.group(1) + "/2"
    double = re.search(r"\b(?:doppelte von|double)\s+(\d+(?:[.,]\d+)?)", t)
    if double:
        return double.group(1) + "*2"
    for pattern, op in OPERATORS:
        t = re.sub(pattern, " %s " % op, t)
    m = re.search(r"\d+(?:[.,]\d+)?(?:\s*[-+*/^]\s*\d+(?:[.,]\d+)?)+", t)
    return re.sub(r"\s+", "", m.group(0)) if m else None


class IntentBrain(KeywordBrain):
    """KeywordBrain with a learned intent classifier in front.

    The classifier picks the command (with its direction or action); rules
    take the free values (steps, object, room, arithmetic) from the text.
    Below `threshold`, or when a value is missing, the keyword rules decide
    as before. Stop always wins; a negated command ("nicht nach links") is
    not run."""

    name = "intent"

    def __init__(self, tools, model, language="de", threshold=0.6, fallback=False):
        super().__init__(tools, language)
        self.model = model if isinstance(model, IntentModel) else IntentModel(model)
        self.threshold = threshold
        self.fallback = fallback          # unsure classifier: let the keyword rules guess
        self.last = None                  # (class, probability) of the last request, for logs and tests

    def mission(self, text):
        """The agent's fast path before any brain: a mission the classifier is
        sure of runs here; a sure non-mission (a plain command, chatter) is left
        to ask(), so a keyword rule cannot turn "such die Katze" into a room
        search or "umsehen" in chatter into a scan. Unsure: the keyword rules."""
        lowered = text.lower()
        if "search_object" not in self._tools or STOP.search(lowered) or len(self._sequence(lowered)) > 1:
            return None
        plan = self._plan(lowered)
        if plan is not None:
            return self._run(*plan) if plan[0] in MISSIONS else None
        if self.last and self.last[1] >= self.threshold:
            return None
        return super().mission(text)

    def _sequence(self, text):
        """Parts of a sequence, each a confident command, or [text]."""
        for splitter in (SEQUENCE, AND):
            parts = [p for p in splitter.split(text) if p.strip()]
            if len(parts) > 1:
                plans = [self._plan(p) for p in parts]
                if all(plans):
                    return plans
        return [text]

    def ask(self, text, context=""):
        lowered = text.lower()
        if STOP.search(lowered):
            return super().ask(text, context)
        plans = self._sequence(lowered)
        if len(plans) > 1:
            replies = [self._run(*plan) for plan in plans]
            return next((r for r in reversed(replies) if r != self.confirm), self.confirm)
        plan = self._plan(lowered)
        if plan is None:
            if self.fallback and self.last and self.last[1] < self.threshold:
                return super().ask(text, context)
            return self.not_understood     # chatter, or a command without its object/room

        return self._run(*plan)

    def _plan(self, text):
        """(tool, kwargs, class) for a confident command, else None."""
        cls, p = self.model.predict(text, 1)[0]
        self.last = (cls, p)
        if p < self.threshold or cls == "none":
            return None
        if NEGATION.search(text):
            return None
        tool, kwargs = cls, {}
        if cls.startswith(("walk_", "turn_")):
            tool, direction = cls.split("_", 1)
            kwargs = {"direction": direction, "steps": self._steps(text)}
        elif cls.startswith("action:"):
            tool, kwargs = "do_action", {"name": cls[len("action:"):]}
        elif cls.startswith("time_"):
            tool, kwargs = "current_time", {"what": cls[len("time_"):]}
        elif cls == "weather":
            kwargs = {"day": "tomorrow" if TOMORROW.search(text) else "today"}
        elif cls in ("search", "search_object", "follow"):
            label = find_object(text)
            if label is None:
                return None
            kwargs = {"label": label}
        elif cls in ("go_to_room", "name_room", "explore_room"):
            room = find_room(text, self._known_rooms())
            if room is None and cls != "explore_room":
                return None
            kwargs = {"name": room} if room else {}
        elif cls == "calculate":
            expr = expression(text, self.language)
            if expr is None:
                return None
            kwargs = {"expression": expr}
        elif cls not in ARGLESS:
            return None
        if tool not in self._tools:
            return None
        return tool, kwargs, cls

    def _run(self, tool, kwargs, cls):
        result = self._tools[tool](**kwargs)
        if tool in ("current_time", "weather", "calculate"):
            return info_spoken(result, self.language) or str(result)
        if tool in MISSIONS:
            if tool in ("go_to_room", "name_room", "explore_room") and kwargs:
                return self._room_reply(result)
            return self._mission_reply(tool, result, kwargs.get("label"))
        return self.confirm if str(result).startswith(DONE_PREFIXES) else say_sensed(str(result), self.language) or result
