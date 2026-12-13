"""Speech to text backends.

WhisperServer talks to whisper.cpp's `whisper-server` on localhost
(POST /inference, multipart). Ansible builds and runs it as its own unit,
so the model stays loaded and this service needs no native libraries.

VoskAsr runs Vosk (Kaldi) in this process, optionally limited to a word
list. On the Pi it took 0.17 s per command instead of whisper base's
2.6 s and heard more command words right (spikes/functiongemma/README.md,
round 3).
"""
import io
import json
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave

# whisper.cpp returns nothing for input under 1 s ("input is too short");
# a short "Stopp!" is 0.9 s. Shorter clips get silence on both sides.
MIN_AUDIO_S = 1.2


class AsrError(Exception):
    pass


def multipart(fields, files):
    boundary = uuid.uuid4().hex
    parts = []
    for name, value in fields.items():
        parts.append(('--%s\r\nContent-Disposition: form-data; name="%s"\r\n\r\n%s\r\n'
                      % (boundary, name, value)).encode())
    for name, (filename, content, ctype) in files.items():
        parts.append(('--%s\r\nContent-Disposition: form-data; name="%s"; filename="%s"\r\n'
                      'Content-Type: %s\r\n\r\n' % (boundary, name, filename, ctype)).encode() + content + b"\r\n")
    parts.append(("--%s--\r\n" % boundary).encode())
    return b"".join(parts), "multipart/form-data; boundary=%s" % boundary


def pad_wav(wav, min_s=MIN_AUDIO_S):
    """WAV bytes, padded with silence to at least min_s seconds."""
    try:
        with wave.open(io.BytesIO(wav)) as w:
            params, frames = w.getparams(), w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        return wav
    missing = int(min_s * params.framerate) - params.nframes
    if missing <= 0:
        return wav
    frame_bytes = params.sampwidth * params.nchannels
    before = b"\0" * (missing // 2) * frame_bytes
    after = b"\0" * (missing - missing // 2) * frame_bytes
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams(params)
        w.writeframes(before + frames + after)
    return out.getvalue()


class WhisperServer:
    """prompt: text whisper treats as preceding speech. The robot's names
    there make "Krabbler" come out right instead of "Grapple" or "Rappler",
    so the wake word is found. Keep command words out of it: with whole
    commands in the prompt whisper turned "wink mal" into one of them."""

    name = "whisper.cpp"

    def __init__(self, url="http://127.0.0.1:8082/inference", language="de", timeout=30.0, prompt=""):
        self.url = url
        self.language = language
        self.timeout = timeout
        self.prompt = prompt

    def transcribe(self, wav):
        fields = {"response_format": "json", "language": self.language, "temperature": "0.0"}
        if self.prompt:
            fields["prompt"] = self.prompt
        body, ctype = multipart(fields, {"file": ("speech.wav", pad_wav(wav), "audio/wav")})
        request = urllib.request.Request(self.url, data=body, headers={"Content-Type": ctype}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise AsrError("%s: %s" % (self.url, e))
        return clean(data.get("text", ""))


def load_words(path):
    """Grammar for VoskAsr: a JSON array of lowercase words or sentences."""
    with open(path, encoding="utf-8") as fh:
        words = json.load(fh)
    if not isinstance(words, list) or not all(isinstance(w, str) for w in words):
        raise ValueError("%s: expected a JSON array of words" % path)
    return words


class VoskAsr:
    """words: the grammar, words or whole sentences (plus "[unk]" for
    anything else). Vosk builds a language model from the entries, so with
    sentences it prefers word orders that occur in them ("such die katze",
    not "sorge katze") but can still combine them. That keeps it from
    hearing "Preischritte"; words outside the entries, e.g. a new object
    name, come out as nothing. Vosk writes lowercase without punctuation,
    which the wake word check and the command model accept."""

    name = "vosk"

    def __init__(self, model_path, words=None):
        from vosk import Model, SetLogLevel
        SetLogLevel(-1)
        self._model = Model(model_path)
        self._grammar = json.dumps(list(words) + ["[unk]"], ensure_ascii=False) if words else None
        # one recognizer per sample rate, kept: building one compiles the
        # grammar (~0.06 s on the Mac for 28k entries, several times that on
        # the Pi); FinalResult() leaves it ready for the next utterance
        self._recognizers = {}
        self._lock = threading.Lock()

    def _recognizer(self, rate):
        from vosk import KaldiRecognizer
        rec = self._recognizers.get(rate)
        if rec is None:
            rec = KaldiRecognizer(self._model, rate, self._grammar) if self._grammar else KaldiRecognizer(self._model, rate)
            if hasattr(rec, "SetWords"):          # word confidences in the result
                rec.SetWords(True)
            self._recognizers[rate] = rec
        return rec

    def transcribe(self, wav):
        return self.transcribe_scored(wav)[0]

    def transcribe_scored(self, wav):
        """(text, mean word confidence 0..1 or None if nothing was heard)."""
        try:
            with wave.open(io.BytesIO(wav)) as w:
                rate, frames = w.getframerate(), w.readframes(w.getnframes())
        except (wave.Error, EOFError) as e:
            raise AsrError("bad WAV: %s" % e)
        with self._lock:
            rec = self._recognizer(rate)
            try:
                rec.AcceptWaveform(frames)
                result = json.loads(rec.FinalResult())
            except Exception:
                self._recognizers.pop(rate, None)      # never reuse one in an unknown state
                raise
        return " ".join(result.get("text", "").replace("[unk]", " ").split()), word_confidence(result)


def word_confidence(result):
    """Mean confidence of the recognized words in a Vosk result ([unk] counts
    as 0: an unknown word is no evidence for the sentence), None without words."""
    words = [w for w in result.get("result") or [] if isinstance(w, dict)]
    if not words:
        return None
    return round(sum(0.0 if w.get("word") == "[unk]" else float(w.get("conf", 0.0)) for w in words) / len(words), 3)


def transcribe_scored(asr, wav):
    """(text, confidence or None) from any recognizer."""
    scored = getattr(asr, "transcribe_scored", None)
    return scored(wav) if scored else (asr.transcribe(wav), None)


class LanguageAsr:
    """The recognizer of the current language, switched at run time.

    settings: [sensor] (the preset language's values); languages: {"en":
    {vosk_model, vosk_words, whisper_prompt}, ...} overriding them per
    language; factory(settings) builds a recognizer. request() may be called
    from the network thread, apply() runs in the audio loop between
    utterances (loading a Vosk model takes a moment)."""

    def __init__(self, settings, languages, factory):
        self.settings = dict(settings)
        self.languages = dict(languages or {})
        self.factory = factory
        self.language = self.settings.get("language", "de")
        self._wanted = None
        self.asr = factory(self.for_language(self.language))

    @property
    def name(self):
        return self.asr.name

    def available(self):
        return sorted(set(self.languages) | {self.settings.get("language", "de")})

    def for_language(self, language):
        return dict(self.settings, **self.languages.get(language, {}), language=language)

    def request(self, language):
        if language in self.available():
            self._wanted = language

    def apply(self):
        """Switch if a language was requested; True if it changed."""
        wanted, self._wanted = self._wanted, None
        if wanted is None or wanted == self.language:
            return False
        try:
            self.asr = self.factory(self.for_language(wanted))
        except Exception as e:  # a missing model must not stop the microphone
            print("sensor-speech: cannot switch to %s: %s" % (wanted, e), flush=True)
            return False
        self.language = wanted
        return True

    def transcribe(self, wav):
        return self.asr.transcribe(wav)

    def transcribe_scored(self, wav):
        return transcribe_scored(self.asr, wav)


def clean(text):
    """whisper adds markers like [Musik] or (Lachen) for non-speech."""
    out, depth = [], 0
    for ch in text:
        if ch in "[(":
            depth += 1
        elif ch in "])":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    return " ".join("".join(out).split())


class FakeAsr:
    name = "fake"
    PHRASES = ["Crawler, steh auf", "Crawler, was siehst du?", "Crawler, geh zwei Schritte vorwärts",
               "Hallo zusammen", "Crawler, wink mal", "Crawler, setz dich"]

    def __init__(self):
        self._i = 0

    def transcribe(self, wav):
        time.sleep(0.2)
        text = self.PHRASES[self._i % len(self.PHRASES)]
        self._i += 1
        return text
