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

    def transcribe(self, wav):
        from vosk import KaldiRecognizer
        try:
            with wave.open(io.BytesIO(wav)) as w:
                rate, frames = w.getframerate(), w.readframes(w.getnframes())
        except (wave.Error, EOFError) as e:
            raise AsrError("bad WAV: %s" % e)
        rec = KaldiRecognizer(self._model, rate, self._grammar) if self._grammar else KaldiRecognizer(self._model, rate)
        rec.AcceptWaveform(frames)
        text = json.loads(rec.FinalResult()).get("text", "")
        return " ".join(text.replace("[unk]", " ").split())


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
