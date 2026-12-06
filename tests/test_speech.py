import array
import email
import email.policy
import http.server
import io
import json
import math
import os
import sys
import tempfile
import threading
import types
import unittest
import wave
from unittest import mock

from services.sensor_speech.__main__ import make_asr
from services.sensor_speech.asr import AsrError, VoskAsr, WhisperServer, clean, load_words, pad_wav
from services.sensor_speech.audio import FRAME_SAMPLES, SAMPLE_RATE, UtteranceDetector, downsample, rms, to_wav


def frame(level):
    samples = array.array("h", (int(level * math.sin(2 * math.pi * 300 * i / SAMPLE_RATE)) for i in range(FRAME_SAMPLES)))
    return samples.tobytes()


SILENCE = frame(50)
VOICE = frame(5000)


class DetectorTest(unittest.TestCase):

    def run_frames(self, detector, frames):
        return [u for u in (detector.feed(f) for f in frames) if u is not None]

    def test_rms(self):
        self.assertEqual(rms(bytes(FRAME_SAMPLES * 2)), 0.0)
        self.assertAlmostEqual(rms(VOICE), 5000 / math.sqrt(2), delta=60)

    def test_utterance_with_pre_roll(self):
        d = UtteranceDetector()
        frames = [SILENCE] * 30 + [VOICE] * 40 + [SILENCE] * 30
        utterances = self.run_frames(d, frames)
        self.assertEqual(len(utterances), 1)
        seconds = len(utterances[0]) / 2 / SAMPLE_RATE
        self.assertGreater(seconds, 1.2)       # 40 voiced frames = 1.2 s, plus pre-roll/tail
        self.assertLess(seconds, 2.0)
        self.assertFalse(d.speaking)

    def test_short_blip_dropped_and_long_speech_cut(self):
        d = UtteranceDetector(max_ms=1500)
        self.assertEqual(self.run_frames(d, [SILENCE] * 30 + [VOICE] * 6 + [SILENCE] * 30), [])
        utterances = self.run_frames(d, [VOICE] * 120)
        self.assertGreaterEqual(len(utterances), 2)

    def test_noise_floor_adapts(self):
        d = UtteranceDetector()
        loud_room = frame(900)
        self.assertEqual(self.run_frames(d, [loud_room] * 100), [])
        self.assertGreater(d.threshold(), 1500)

    def test_wav(self):
        data = to_wav(VOICE * 3)
        with wave.open(io.BytesIO(data)) as w:
            self.assertEqual((w.getframerate(), w.getnchannels(), w.getnframes()), (16000, 1, FRAME_SAMPLES * 3))


class DownsampleTest(unittest.TestCase):
    def test_factor_one_is_unchanged(self):
        self.assertEqual(downsample(VOICE, 1), VOICE)

    def test_averages_groups(self):
        pcm = array.array("h", [3, 6, 9, -3, -6, -9, 30000, 30000, 30000]).tobytes()
        self.assertEqual(array.array("h", downsample(pcm, 3)).tolist(), [6, -6, 30000])

    def test_48k_frame_becomes_16k_frame(self):
        tone = array.array("h", (int(5000 * math.sin(2 * math.pi * 300 * i / 48000)) for i in range(FRAME_SAMPLES * 3)))
        out = downsample(tone.tobytes(), 3)
        self.assertEqual(len(out), FRAME_SAMPLES * 2)
        self.assertAlmostEqual(rms(out), rms(tone.tobytes()), delta=50)

    def test_ignores_incomplete_group(self):
        pcm = array.array("h", [1, 2, 3, 4]).tobytes()
        self.assertEqual(array.array("h", downsample(pcm, 3)).tolist(), [2])


class WhisperStub(http.server.BaseHTTPRequestHandler):
    received = {}

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        message = email.message_from_bytes(
            b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + body,
            policy=email.policy.HTTP)
        WhisperStub.received = {part.get_param("name", header="content-disposition"): part.get_payload(decode=True)
                                for part in message.iter_parts()}
        data = json.dumps({"text": " [Musik] Crawler, geh vorwärts. "}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class AsrTest(unittest.TestCase):

    def test_clean(self):
        self.assertEqual(clean(" [Musik] Hallo (lacht) Welt "), "Hallo Welt")

    def test_whisper_server_client(self):
        server = http.server.HTTPServer(("127.0.0.1", 0), WhisperStub)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            asr = WhisperServer("http://127.0.0.1:%d/inference" % server.server_address[1], "de")
            wav = to_wav(VOICE)
            self.assertEqual(asr.transcribe(wav), "Crawler, geh vorwärts.")
            self.assertEqual(WhisperStub.received["language"], b"de")
            self.assertEqual(WhisperStub.received["response_format"], b"json")
            self.assertEqual(WhisperStub.received["file"], pad_wav(wav))
            self.assertNotIn("prompt", WhisperStub.received)
            WhisperServer(asr.url, "de", prompt="Krabbler.").transcribe(wav)
            self.assertEqual(WhisperStub.received["prompt"], "Krabbler.".encode())
        finally:
            server.shutdown()
            server.server_close()

    def test_short_clips_are_padded(self):
        import io
        import wave
        short = to_wav(b"\x01\x00" * 8000)                   # 0.5 s at 16 kHz
        padded = pad_wav(short)
        with wave.open(io.BytesIO(padded)) as w:
            self.assertAlmostEqual(w.getnframes() / w.getframerate(), 1.2, places=2)
            self.assertEqual(w.getframerate(), 16000)
        long = to_wav(b"\x01\x00" * 32000)
        self.assertEqual(pad_wav(long), long)
        self.assertEqual(pad_wav(b"x"), b"x")

    def test_unreachable(self):
        with self.assertRaises(AsrError):
            WhisperServer("http://127.0.0.1:9/inference", timeout=1).transcribe(b"x")


def fake_vosk():
    """A stand-in for the vosk package that records what the recognizer got."""
    seen = {}

    class Model:
        def __init__(self, path):
            seen["model"] = path

    class KaldiRecognizer:
        def __init__(self, model, rate, grammar=None):
            seen["rate"], seen["grammar"] = rate, grammar

        def AcceptWaveform(self, data):
            seen["bytes"] = len(data)

        def FinalResult(self):
            return json.dumps({"text": "krabbler [unk] dreh dich nach links"})

    module = types.SimpleNamespace(Model=Model, KaldiRecognizer=KaldiRecognizer, SetLogLevel=lambda level: None)
    return module, seen


class VoskTest(unittest.TestCase):

    def test_word_list_as_grammar_and_unk_dropped(self):
        module, seen = fake_vosk()
        with mock.patch.dict(sys.modules, {"vosk": module}):
            asr = VoskAsr("/models/de", ["dreh", "links"])
            self.assertEqual(asr.transcribe(to_wav(VOICE)), "krabbler dreh dich nach links")
            self.assertEqual(json.loads(seen["grammar"]), ["dreh", "links", "[unk]"])
            self.assertEqual((seen["model"], seen["rate"], seen["bytes"]), ("/models/de", SAMPLE_RATE, len(VOICE)))
            VoskAsr("/models/de").transcribe(to_wav(VOICE))
            self.assertIsNone(seen["grammar"])                 # no list: free recognition
            with self.assertRaises(AsrError):
                asr.transcribe(b"not a wav")

    def test_make_asr_from_config(self):
        module, seen = fake_vosk()
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(["krabbler", "stopp"], fh)
        self.addCleanup(os.remove, fh.name)
        self.assertEqual(load_words(fh.name), ["krabbler", "stopp"])
        with mock.patch.dict(sys.modules, {"vosk": module}):
            asr = make_asr({"asr": "vosk", "vosk_model": "/m", "vosk_words": fh.name})
        self.assertEqual((asr.name, json.loads(asr._grammar)), ("vosk", ["krabbler", "stopp", "[unk]"]))
        self.assertEqual(make_asr({}).name, "whisper.cpp")

    def test_shipped_word_list(self):
        words = load_words(os.path.join(os.path.dirname(__file__), "..", "services", "sensor_speech",
                                        "vosk_words_de.json"))
        for word in ("krabbler", "stopp", "dreh", "links", "rechts", "schritte", "liegestütze"):
            self.assertIn(word, words)

    def test_shipped_sentence_grammar(self):
        entries = load_words(os.path.join(os.path.dirname(__file__), "..", "services", "sensor_speech",
                                          "vosk_grammar_de.json"))
        # wake word forms the small model knows, commands and chat questions
        for entry in ("krabble", "krabbel", "roboter", "schau nach unten", "such den hund", "halt",
                      "mach liegestütze", "wie geht es dir"):
            self.assertIn(entry, entries)
        self.assertEqual(len(entries), len(set(entries)))


if __name__ == "__main__":
    unittest.main()
