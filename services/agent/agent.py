"""Agent: requests in (speech or web), tool-using brain, replies out.

- Speech must start with a wake word ("Crawler, geh vorwärts"); typed
  requests from the web UI need none. The wake word alone opens a
  listening window: the next utterance within listen_s is the command
  ("Krabbler." ... "dreh dich nach links"). agent/status says "listening"
  meanwhile, so the display can show it.
- The speech sensor's own wake-word detector (sensor/speech/wake) opens
  that window at once, while the word is still being said; the utterance
  it was in arrives with "wake": true and counts as addressed to the
  robot even if the recognizer misspelt the wake word ("Rotor, komm her").
- "Stopp"/"halt" is handled at once, without the model, and also cancels
  queued requests.
- One request at a time on a worker thread. While busy, agent/status says
  so; the arbiter pauses wander meanwhile.
- Brains are tried in order (e.g. Mac server, then Gemma on the Pi), the
  keyword parser last, so the robot always understands simple commands.
- Missions (missions.py): any new request first cancels a running mission,
  without a model. Mission phrases ("schau dich um", "such die Katze") are
  started by the keyword fast path, also without a model; mission_loop()
  ticks the MissionRunner at 5 Hz, so no model runs while a mission does.
"""
import difflib
import queue
import re
import threading
import time
import traceback

from .brains import BrainUnavailable
from .world import World

# Stop is handled here, never by a model: a fine-tuned FunctionGemma turned
# "Warte!" into "sit". Stopping by mistake is harmless, moving is not.
STOP_WORDS = re.compile(
    r"\b(stopp?|halt|anhalten|halt an|stehen ?bleiben|bleib stehen|stop|warte|wart mal|hör auf|aufhören|"
    r"schluss|genug|nicht bewegen|beweg dich nicht|keine bewegung|nicht weiter|still ?halten|freeze)\b", re.I)
# Cancels a running mission without stopping the robot's reflexes (data)
CANCEL_MISSION = re.compile(r"\b(abbrechen|brich ab|mission (?:abbrechen|beenden|stoppen)|cancel(?: the)? mission)\b",
                            re.I)
MISSION_TICK_S = 0.2
QUEUE_MAX = 3
LISTEN_S = 6.0
# whisper writes "Krabbler" as "Krabble", "Krabler", "Rabler" or glues it to
# the next word ("Krabblewarte"); a wake word counts if it is this similar.
WAKE_SIMILARITY = 0.8
# Words that may come before the wake word ("Hey Krabbler, ..."). Anything
# else means the robot is talked about, not to: "Der Krabbler ist süß",
# "Mein Roboter kann tanzen" (room talk made these dance and turn).
LEAD_WORDS = {"hey", "hei", "he", "ey", "hallo", "hi", "ok", "okay", "also", "na", "ja", "so", "du"}
# Fixed replies the robot speaks, by [agent] language (data, not code).
MESSAGES = {
    "de": {"stopping": "Ich stoppe.", "busy": "Ich bin noch beschäftigt.", "done": "Erledigt.",
           "failed": "Ich konnte das gerade nicht ausführen.", "mission_cancelled": "Mission abgebrochen.",
           "no_mission": "Es läuft gerade keine Mission."},
    "en": {"stopping": "Stopping.", "busy": "I am still busy.", "done": "Done.",
           "failed": "I could not do that right now.", "mission_cancelled": "Mission cancelled.",
           "no_mission": "No mission is running."},
}


class Agent:

    def __init__(self, publish, brains, cfg=None, world=None, runner=None, fast_path=None, switch=None,
                 wall=time.time, mono=time.monotonic):
        cfg = cfg or {}
        self.publish = publish
        self.world = world or World(publish)
        self.brains = list(brains)
        self.runner = runner              # MissionRunner or None
        self.fast_path = fast_path        # fn(text) -> reply or None, e.g. KeywordBrain.mission
        if runner is not None:
            runner.announce = self.announce_mission
            runner.on_change = self.status
            runner.on_event = self.mission_event
        self.wake_words = [w.lower() for w in cfg.get("wake_words", ["crawler", "krabbler", "roboter"])]
        self.require_wake_word = cfg.get("require_wake_word", True)
        # language: the Ansible preset at start, switched at run time by the
        # retained config/language (web UI). switch(language) -> (brains, fast_path)
        self.language = self.preset = cfg.get("language", "de")
        self.languages = list(cfg.get("languages", [self.language]))
        self.switch = switch
        self._want_language = None
        self.messages = MESSAGES.get(self.language, MESSAGES["en"])
        self.listen_s = cfg.get("listen_s", LISTEN_S)
        self._wall = wall
        self._mono = mono
        self._listen_until = None         # mono time the listening window closes
        self._queue = queue.Queue(maxsize=QUEUE_MAX)
        self._stopping = threading.Event()
        self.busy = False
        self.last_brain = None

    # --- incoming (network thread) ---

    def on_message(self, suffix, payload, retain=False):
        if suffix == "config/language":            # retained too: the choice survives restarts
            language = payload.get("language") if isinstance(payload, dict) else None
            if language in self.languages:
                self._want_language = language
            return
        self.world.on_message(suffix, payload, retain)
        if retain or not isinstance(payload, dict):
            return
        if suffix == "sensor/speech/wake":
            if self.require_wake_word:
                self.open_listening("wake word detector, score %s" % payload.get("score"))
            return
        text = payload.get("text")
        if not isinstance(text, str) or not text.strip():
            return
        if suffix == "sensor/speech/text":
            self.handle(text, source="speech", wake=payload.get("wake") is True)
        elif suffix == "agent/ask":
            self.handle(text, source=payload.get("user") or "web")

    def open_listening(self, why):
        self._listen_until = self._mono() + self.listen_s
        self.status()
        print("agent: heard the wake word, listening: %s" % why, flush=True)

    def handle(self, text, source, wake=False):
        """wake: the speech sensor's detector heard the wake word in this utterance."""
        text = text.strip()[:500]
        if source == "speech":
            command = self.strip_wake_word(text)
            bare = self.require_wake_word and (self.is_bare_wake_word(text) or
                                               (wake and len(re.findall(r"[\wäöüß]+", text)) <= 1))
            if command is None and bare:
                # "Roboter." alone (or the one misspelt word the detector heard
                # as it): wait for the command, also when already listening
                self.open_listening(repr(text))
                return
            if command is None and (self.listening or wake):
                command = text            # the follow-up after a bare wake word, or a misspelt one
            if command is None:
                print("agent: ignored, no wake word: %r" % text, flush=True)
                return
            if self._listen_until is not None:
                self._listen_until = None
                self.status()
            text = command
        if STOP_WORDS.search(text):
            if self.runner:
                self.runner.cancel("stop")
            self.world.stop("voice" if source == "speech" else "agent")
            self._drain()
            self.reply(self.messages["stopping"], text, source, "fast path")
            return
        cancelled = self.runner.cancel("new request") if self.runner else False
        if self.runner and CANCEL_MISSION.search(text):
            self._drain()
            self.reply(self.messages["mission_cancelled" if cancelled else "no_mission"], text, source, "fast path")
            return
        try:
            self._queue.put_nowait((text, source))
        except queue.Full:
            self.reply(self.messages["busy"], text, source, "busy")

    def strip_wake_word(self, text):
        """Command without the wake word, or None if speech was not for us."""
        if not self.require_wake_word:
            return text
        for match in list(re.finditer(r"[\wäöüß]+", text))[:3]:
            word = match.group(0).lower()
            glued = self._glued(word)
            if glued is not None:
                rest = glued + text[match.end():]
            elif self._is_wake_word(word):
                rest = text[match.end():]
            elif word in LEAD_WORDS:
                continue
            else:
                return None
            return rest.lstrip(",.!? ") or None
        return None

    def is_bare_wake_word(self, text):
        """True if the utterance is nothing but a wake word ("Krabbler!")."""
        words = re.findall(r"[\wäöüß]+", text.lower())
        return len(words) == 1 and (self._is_wake_word(words[0]))

    @property
    def listening(self):
        return self._listen_until is not None and self._mono() < self._listen_until

    def tick(self):
        """Close an expired listening window (called by the worker loop)."""
        if self._listen_until is not None and not self.listening:
            self._listen_until = None
            self.status()

    def _is_wake_word(self, word):
        return any(word == w or (len(w) >= 5 and difflib.SequenceMatcher(None, word, w).ratio() >= WAKE_SIMILARITY)
                   for w in self.wake_words)

    def _glued(self, word):
        """Rest of a word that starts with a wake word ("krabblewarte" -> "warte"), else None."""
        for w in self.wake_words:
            for stem in (w, w[:-1]):
                if len(stem) >= 5 and word.startswith(stem) and len(word) - len(stem) >= 3:
                    return word[len(stem):]
        return None

    def _drain(self):
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    # --- worker ---

    def run(self):
        self.status()
        while not self._stopping.is_set():
            self.apply_language()
            try:
                text, source = self._queue.get(timeout=0.5)
            except queue.Empty:
                self.tick()
                continue
            self.busy = True
            self.status()
            started = time.monotonic()
            reply, used = self.think(text)
            self.busy = False
            self.reply(reply, text, source, used, time.monotonic() - started)
            self.status()

    def apply_language(self):
        """Switch to the language config/language asked for (worker thread,
        between requests: loading another model takes a few seconds)."""
        want, self._want_language = self._want_language, None
        if want is None or want == self.language:
            return False
        if self.switch is not None:
            try:
                self.brains, self.fast_path = self.switch(want)
            except Exception:
                traceback.print_exc()
                return False
        self.language = want
        self.messages = MESSAGES.get(want, MESSAGES["en"])
        if self.runner is not None:
            self.runner.set_language(want)
        print("agent: language %s, brains %s" % (want, ", ".join(b.name for b in self.brains)), flush=True)
        self.status()
        return True

    def think(self, text):
        if self.fast_path:
            reply = self.fast_path(text)
            if reply is not None:
                return reply, "missions"
        context = "Robot state: %s Obstacle ahead: %s." % (
            self.world.describe(),
            "%.0f cm" % self.world.fresh_distance() if self.world.fresh_distance() is not None else "unknown")
        for brain in self.brains:
            try:
                reply = brain.ask(text, context)
                self.last_brain = brain.name
                return reply or self.messages["done"], brain.name
            except BrainUnavailable as e:
                print("agent: %s unavailable: %s" % (brain.name, e))
            except Exception:
                traceback.print_exc()
        return self.messages["failed"], "none"

    def stop(self):
        self._stopping.set()

    # --- missions (own thread) ---

    def mission_loop(self, period_s=MISSION_TICK_S):
        """Tick the MissionRunner until stop(); never blocks on the body."""
        while not self._stopping.wait(period_s):
            self.tick_missions()

    def tick_missions(self):
        if self.runner is None:
            return None
        snapshot = self.world.snapshot()
        try:
            return self.runner.tick(snapshot, snapshot.now)
        except Exception:
            traceback.print_exc()
            self.runner.cancel("internal error")
            return None

    def mission_event(self, event):
        """Mission started or ended, for the event log (web)."""
        self.publish("agent/mission", dict(event, ts=self._wall()), 1, False)

    def announce_mission(self, text):
        name = self.runner.last_result[0] if self.runner and self.runner.last_result else "mission"
        self.reply(text, name, "mission", "mission")

    # --- outgoing ---

    def reply(self, text, request, source, brain, seconds=None):
        # the journal is where a missing reaction is looked for first
        print("agent: %s %r -> %s%s: %r" % (source, request, brain,
                                           "" if seconds is None else " in %.1f s" % seconds, text), flush=True)
        payload = {"text": text, "request": request, "source": source, "brain": brain, "ts": self._wall()}
        if seconds is not None:
            payload["seconds"] = round(seconds, 1)
        self.publish("agent/reply", payload, 1, False)

    def status(self):
        mission = self.runner.name if self.runner else None
        # busy while a mission runs too, so the arbiter pauses wander
        self.publish("agent/status", {"status": "online", "busy": self.busy or mission is not None,
                                      "listening": self.listening, "mission": mission,
                                      "brains": [b.name for b in self.brains], "last_brain": self.last_brain,
                                      "language": self.language, "languages": self.languages,
                                      "preset": self.preset, "ts": self._wall()}, 1, True)
