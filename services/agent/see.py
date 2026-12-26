"""Questions about the camera picture, answered by the vision language model.

The model (services/llm on the Hailo-10H, the same one that does the small
talk) looks at one still picture from the vision service. Two users:

- SeeBrain answers "was siehst du?" or "welche Farbe hat die Tasse?".
- Eyes.look_for() answers yes or no for the search missions: is that really
  a bottle, is there a key anywhere (missions.SearchObjectMission).

The object detector drops to about 2 frames/s while the model writes, so it
is only asked while the robot stands: a question ends the running mission
and waits for the legs, and the missions ask between two steps. Never for
obstacles, distances or gestures: too slow, and it invents things.

The picture comes from the local snapshot address with the faces already
blurred, and does not leave the robot.
"""
import re
import threading
import time

from .brains import BrainUnavailable
from .chat import ChatBrain, Stream, chat_body

STAND_WAIT_S = 4.0           # a gait's last steps
SYSTEM = {
    "de": ("Du bist PiCrawler, ein kleiner vierbeiniger Roboter, und du siehst das Bild deiner Kamera. "
           "Antworte auf Deutsch in höchstens zwei kurzen Sätzen, ohne Emojis. Nenne nur, was deutlich zu sehen "
           "ist, und erfinde nichts. Gesichter sind absichtlich verpixelt, sprich nicht darüber."),
    "en": ("You are PiCrawler, a small four-legged robot, and you see the picture of your camera. "
           "Answer in English in at most two short sentences, without emoji. Name only what is clearly visible "
           "and invent nothing. Faces are pixelated on purpose, do not mention it."),
}
YES_NO = {
    "de": "Ist auf dem Bild %s zu sehen? Antworte nur mit Ja oder Nein.",
    "en": "Can you see %s in the picture? Answer only yes or no.",
}
# Questions about the picture (data, German and English stay together)
ABOUT_PICTURE = re.compile(
    r"\b(was siehst du|siehst du|was kannst du (?:da |hier |alles )?sehen|kannst du .+ sehen|"
    r"beschreib\w* .*\b(?:siehst|bild|raum|zimmer|umgebung|vor dir)|was (?:ist|steht|liegt) (?:denn )?(?:da )?(?:auf dem bild|vor dir|da vorne)|"
    r"was ist (?:denn )?das(?= ?(?:da|hier|denn|dort|da vorne|da drüben)?\W*$)|welche farbe|"
    r"wie sieht (?!es |.*wetter).+ aus|"
    r"what do you see|what can you see|do you see|can you see|describe .*\b(?:see|picture|room|front)|"
    r"what(?: is|'s) (?:that(?= ?(?:there)?\W*$)|in front of you|in the picture)|what colou?r)\b", re.I)
# "geh vor und sag, was du siehst": a sequence is the command model's business
THEN = re.compile(r"\b(und dann|danach|and then|afterwards)\b", re.I)
YES = re.compile(r"^\W*(ja|yes)\b", re.I)
NO = re.compile(r"^\W*(nein|no)\b", re.I)


class Look(threading.Thread):
    """One yes/no question on its own thread, for the missions' tick loop. answer: True, False or None (no answer)."""

    def __init__(self, ask):
        super().__init__(daemon=True)
        self._ask = ask
        self.answer = None
        self.done = False

    def run(self):
        try:
            self.answer = self._ask()
        except BrainUnavailable as e:
            print("agent: no look at the picture: %s" % e, flush=True)
        finally:
            self.done = True


class Eyes:
    """The model with a fresh picture. url: Ollama-style server that takes images."""

    def __init__(self, url, model, snapshot, timeout=30.0):
        self._chat = ChatBrain(url, model, timeout=timeout)       # address, reading and timeout are the same
        self.model = model
        self.snapshot = snapshot                                  # fn() -> JPEG bytes or None

    def ask(self, question, language, on_sentence=None, max_tokens=None):
        picture = self.snapshot()
        if picture is None:
            raise BrainUnavailable("no camera picture")
        body = chat_body(self.model, SYSTEM.get(language, SYSTEM["en"]), question, picture,
                         temperature=0.0, max_tokens=max_tokens)
        stream = Stream(self._chat.host, self._chat.port, body, self._chat.timeout)
        stream.start()
        try:
            return self._chat.read(stream, on_sentence)
        finally:
            stream.abort()

    def is_there(self, thing, language):
        """thing with its article ("eine Flasche", "a key"). None: neither yes nor no."""
        said = self.ask(YES_NO.get(language, YES_NO["en"]) % thing, language, max_tokens=4)
        return True if YES.search(said) else False if NO.search(said) else None

    def look_for(self, thing, language):
        look = Look(lambda: self.is_there(thing, language))
        look.start()
        return look


class SeeBrain:
    """Answers questions about the picture; everything else is not for it (wants)."""

    name = "see"
    streams = True

    def __init__(self, eyes, language, moving=lambda: False, sleep=time.sleep):
        self.eyes = eyes
        self.language = language if callable(language) else (lambda: language)
        self._moving, self._sleep = moving, sleep

    @staticmethod
    def wants(text):
        return bool(ABOUT_PICTURE.search(text)) and not THEN.search(text)

    def ask(self, text, context="", on_sentence=None):
        waited = 0.0
        while self._moving():
            if waited >= STAND_WAIT_S:
                raise BrainUnavailable("the robot is moving")
            self._sleep(0.2)
            waited += 0.2
        return self.eyes.ask(text, self.language(), on_sentence)
