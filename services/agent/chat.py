"""Small talk with a local chat model on the Hailo-10H (services/llm, or hailo-ollama).

ChatBrain sits right after FunctionGemma: FunctionGemma alone decides what
moves the robot, and hands on what is no command. ChatBrain never gets
tools; it only talks, and refuses what the intent classifier takes for a
command, so an unsure "geh vorwärts" is never answered with an invented
"Okay, I am walking".

Measured on the robot (spikes/functiongemma/bench_pipeline.py, Qwen3-1.7B):
FunctionGemma hands small talk on after ~0.9 s; started then, the first
sentence is there after ~3.8 s, ~6.4 s for two. prefetch() starts the
model already while FunctionGemma decides, but only when the classifier
says "no command" (~0.2 ms): the first sentence then comes after ~3.5 s,
and the card is not taken from the vision models for every command (they
drop to ~2 fps while the model generates).

Sentences are handed to on_sentence as soon as they are complete, so the
voice speaks the first while the second is generated. The answer is cut
after max_sentences (the model rambles and repeats itself otherwise);
emoji and markdown are dropped, Piper would read them out.

hailo-ollama 5.3.0 quirks: an unescaped newline in a message is an HTTP
500 (sent as the two characters backslash, n), and Qwen3 fails above ~4800
characters of prompt (ours are short); closing the stream stops the
generation.
"""
import base64
import http.client
import json
import re
import threading
import time
import urllib.parse

from .brains import BrainUnavailable

SYSTEM = {
    "de": ("Du bist PiCrawler, ein kleiner vierbeiniger Roboter. Antworte freundlich auf Deutsch in höchstens "
           "zwei kurzen Sätzen, ohne Emojis. Erfinde nichts über deine Umgebung, du kannst hier nichts ausführen."),
    "en": ("You are PiCrawler, a small four-legged robot. Answer kindly in English in at most two short "
           "sentences, without emoji. Do not invent anything about your surroundings; you cannot act here."),
}
MAX_SENTENCES = 2
MAX_PIECES = 80
RETRY_AFTER_S = 30.0
THINK = re.compile(r"<think>.*?(</think>|$)", re.S)
SENTENCE = re.compile(r"(.+?[.!?…])(?=\s|$)", re.S)
# emoji, pictographs, dingbats, variation selectors and joiners; markdown emphasis and bullets
NOT_SPOKEN = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D\u20E3]|[*_#`]+")


def speakable(text):
    """Model text -> what the voice may say: no thinking, emoji or markdown, single spaces."""
    text = NOT_SPOKEN.sub("", THINK.sub("", text))
    return re.sub(r"\s+", " ", text).strip()


def sentences(text):
    """(complete sentences, rest) of speakable text."""
    done, end = [], 0
    for match in SENTENCE.finditer(text):
        done.append(match.group(1).strip())
        end = match.end()
    return done, text[end:].strip()


class Stream(threading.Thread):
    """One streamed answer from hailo-ollama's /api/chat; abort() closes it."""

    def __init__(self, host, port, body, timeout):
        super().__init__(daemon=True)
        self.host, self.port, self.body, self.timeout = host, port, body, timeout
        self.text, self.pieces, self.error, self.aborted = "", 0, None, False
        self.changed = threading.Condition()
        self.finished = False
        self._conn = None

    def run(self):
        try:
            self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            self._conn.request("POST", "/api/chat", self.body, {"Content-Type": "application/json"})
            response = self._conn.getresponse()
            if response.status != 200:
                raise OSError("HTTP %d" % response.status)
            for line in response:
                if self.aborted:
                    break
                line = line.strip()
                if not line:
                    continue
                part = json.loads(line)
                piece = part.get("message", {}).get("content", "")
                with self.changed:
                    self.text += piece
                    self.pieces += 1 if piece else 0
                    self.changed.notify_all()
                if part.get("done") or self.pieces >= MAX_PIECES:
                    break
        except Exception as e:  # noqa: BLE001 - reported by the reader
            if not self.aborted:
                self.error = e
        finally:
            if self._conn is not None:
                self._conn.close()
            with self.changed:
                self.finished = True
                self.changed.notify_all()

    def abort(self):
        """Stop reading and close the connection: hailo-ollama stops generating."""
        self.aborted = True
        conn = self._conn
        if conn is not None and conn.sock is not None:
            try:
                conn.sock.shutdown(2)
            except OSError:
                pass


def chat_body(model, system, text, image=None, temperature=0.3, max_tokens=None):
    """Request for Ollama's /api/chat, streamed; image: JPEG bytes (services/llm only)."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    for m in messages:
        m["content"] = m["content"].replace("\r", " ").replace("\n", "\\n")
    if image is not None:
        messages[1]["images"] = [base64.b64encode(image).decode()]
    options = {"temperature": temperature}
    if max_tokens:
        options["num_predict"] = max_tokens
    return json.dumps({"model": model, "stream": True, "messages": messages, "options": options})


class ChatBrain:
    """Talk only, through an Ollama-style /api/chat (hailo-ollama)."""

    name = "chat"
    streams = True

    def __init__(self, url, model, language="de", is_command=None, timeout=60.0,
                 max_sentences=MAX_SENTENCES, opener=None, mono=time.monotonic):
        parsed = urllib.parse.urlsplit(url if "//" in url else "http://" + url)
        self.host, self.port = parsed.hostname or "127.0.0.1", parsed.port or 80
        self.model = model
        self.language = language
        self.is_command = is_command          # fn(text) -> True/False/None (None: unknown)
        self.timeout = timeout
        self.max_sentences = max_sentences
        self.suffix = " /no_think" if model.startswith("qwen3:") else ""       # Qwen3-VL-Instruct does not think
        self._open = opener or self._start
        self._mono = mono
        self._down_until = 0.0
        self._pending = None                  # (text, Stream) started by prefetch()

    def _body(self, text):
        return chat_body(self.model, SYSTEM.get(self.language, SYSTEM["en"]), text + self.suffix)

    def _start(self, text):
        stream = Stream(self.host, self.port, self._body(text), self.timeout)
        stream.start()
        return stream

    def wants(self, text):
        """True if this is small talk worth starting the model for early."""
        return (self.is_command is not None and self.is_command(text) is False
                and self._mono() >= self._down_until)

    def prefetch(self, text):
        """Start generating while FunctionGemma still decides (speculative)."""
        self.cancel()
        if self.wants(text):
            self._pending = (text, self._open(text))

    def cancel(self):
        """Drop a prefetched answer (FunctionGemma called a tool after all)."""
        pending, self._pending = self._pending, None
        if pending is not None:
            pending[1].abort()

    def ask(self, text, context="", on_sentence=None):
        # context (robot state) is left out: the model would only talk about it
        if self.is_command is not None and self.is_command(text):
            self.cancel()
            raise BrainUnavailable("looks like a command, not small talk")
        pending, self._pending = self._pending, None
        if pending is not None and pending[0] == text:
            stream = pending[1]
        else:
            if pending is not None:
                pending[1].abort()
            if self._mono() < self._down_until:
                raise BrainUnavailable("chat model skipped after a recent failure")
            stream = self._open(text)
        try:
            return self.read(stream, on_sentence)
        except BrainUnavailable:
            if stream.error is not None:
                self._down_until = self._mono() + RETRY_AFTER_S
            raise

    def read(self, stream, on_sentence=None):
        """The answer as it comes in, sentence by sentence, cut after max_sentences."""
        said = []
        deadline = self._mono() + self.timeout
        with stream.changed:
            while True:
                done, rest = sentences(speakable(stream.text))
                for sentence in done[len(said):self.max_sentences]:
                    said.append(sentence)
                    if on_sentence is not None:
                        on_sentence(sentence)
                if len(said) >= self.max_sentences or stream.finished:
                    break
                if self._mono() > deadline:
                    stream.error = stream.error or TimeoutError("no answer in %.0f s" % self.timeout)
                    break
                stream.changed.wait(0.5)
        if len(said) >= self.max_sentences or not stream.finished:
            stream.abort()
        elif rest and len(said) < self.max_sentences:
            said.append(rest)                # the last words without a full stop
            if on_sentence is not None:
                on_sentence(rest)
        if not said:
            if stream.error is not None:
                raise BrainUnavailable("chat model: %s" % stream.error)
            raise BrainUnavailable("chat model gave no answer")
        return " ".join(said)

    def close(self):
        self.cancel()
