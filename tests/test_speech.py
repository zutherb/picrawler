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
from services.sensor_speech.audio import FRAME_SAMPLES, SAMPLE_RATE, HighPass, UtteranceDetector, downsample, rms, to_wav
from services.sensor_speech.monitor import LevelMeter, StallWatchdog, UtteranceArchive, dbfs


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
        self.assertGreater(d.threshold(), 1.9 * rms(loud_room))

    def test_soft_speech_does_not_lift_the_noise_floor(self):
        # a quiet microphone: speech only a little above the noise, partly
        # below the threshold; the floor must stay where the silence is
        d = UtteranceDetector()
        quiet, soft, word = frame(300), frame(450), frame(900)
        frames = [quiet] * 60
        for _ in range(8):
            frames += ([soft, word, word, soft, word, word, word, word, word, word, soft, word, word, word, word,
                        word] * 2) + [quiet] * 40
        self.assertEqual(len(self.run_frames(d, frames)), 8)
        self.assertLess(d.noise, rms(quiet) * 1.2)

    def test_wav(self):
        data = to_wav(VOICE * 3)
        with wave.open(io.BytesIO(data)) as w:
            self.assertEqual((w.getframerate(), w.getnchannels(), w.getnframes()), (16000, 1, FRAME_SAMPLES * 3))


class HighPassTest(unittest.TestCase):
    def tone(self, hz, n=20, level=8000):
        return [array.array("h", (int(level * math.sin(2 * math.pi * hz * (k * FRAME_SAMPLES + i) / SAMPLE_RATE))
                                  for i in range(FRAME_SAMPLES))).tobytes() for k in range(n)]

    def test_hum_is_cut_and_speech_band_passes(self):
        for hz, low, high in ((30, 0, 0.35), (1000, 0.95, 1.01)):
            f = HighPass(100)
            out = [f.filter(frame) for frame in self.tone(hz)]
            # the last frames, after the filter settled, frame by frame across calls
            ratio = rms(out[-1]) / rms(self.tone(hz)[-1])
            self.assertTrue(low <= ratio <= high, (hz, ratio))

    def test_dc_offset_is_removed(self):
        f = HighPass(100)
        frames = [f.filter(array.array("h", [3000] * FRAME_SAMPLES).tobytes()) for _ in range(10)]
        self.assertLess(rms(frames[-1]), 10)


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
            seen["built"] = seen.get("built", 0) + 1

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

    def test_recognizer_is_built_once_per_rate(self):
        """Building a recognizer compiles the grammar: kept between utterances."""
        module, seen = fake_vosk()
        with mock.patch.dict(sys.modules, {"vosk": module}):
            asr = VoskAsr("/models/de", ["dreh", "links"])
            for _ in range(3):
                self.assertEqual(asr.transcribe(to_wav(VOICE)), "krabbler dreh dich nach links")
            self.assertEqual(seen["built"], 1)
            asr.transcribe(to_wav(VOICE, rate=8000))
            self.assertEqual((seen["built"], seen["rate"]), (2, 8000))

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
        for word in ("krabble", "krabbel", "roboter"):
            self.assertIn(word, entries)
        for entry in ("schau nach unten", "such den hund", "halt", "wo steckt die katze", "saug den boden",
                      "mach liegestütze", "wie geht es dir", "steh auf", "erkunde die wohnung", "geh in die küche",
                      "das hier ist der flur", "welche räume kennst du", "folge mir", "brich ab"):
            self.assertIn(entry, entries)
            # and behind the wake word, so Vosk expects "roboter" at the start
            self.assertIn("roboter " + entry, entries)
        self.assertEqual(len(entries), len(set(entries)))


if __name__ == "__main__":
    unittest.main()


class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


class LevelMeterTest(unittest.TestCase):

    def test_dbfs(self):
        self.assertEqual(dbfs(32768), 0.0)
        self.assertEqual(dbfs(3276.8), -20.0)
        self.assertEqual(dbfs(0), -96.0)
        self.assertEqual(dbfs(0.001), -96.0)

    def test_one_summary_per_period(self):
        clock = Clock()
        meter = LevelMeter(1.0, clock)
        out = []
        for i, level in enumerate([327.68] * 30 + [3276.8]):
            clock.t = i / 30
            out.append(meter.feed(level, noise=100.0, threshold=300.0, speaking=True))
        out = [o for o in out if o]
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["peak_db"], -20.0)
        self.assertAlmostEqual(out[0]["rms_db"], -33.8, delta=0.1)    # energy mean of 30 x -40 and 1 x -20 dB
        self.assertEqual((out[0]["noise_db"], out[0]["threshold_db"], out[0]["speaking"], out[0]["frames"]),
                         (dbfs(100.0), dbfs(300.0), True, 31))
        self.assertIsNone(meter.feed(1.0))     # a new window started

    def test_detector_keeps_last_level(self):
        detector = UtteranceDetector()
        detector.feed(VOICE)
        self.assertAlmostEqual(detector.level, rms(VOICE))


class StallWatchdogTest(unittest.TestCase):

    def test_only_a_read_that_waits_too_long_fires_once(self):
        clock, fired = Clock(), []
        dog = StallWatchdog(5.0, fired.append, clock)
        clock.t = 100                 # long recognition between reads does not count
        self.assertFalse(dog.check())
        with dog.reading():
            clock.t += 4
            self.assertFalse(dog.check())
        clock.t += 10
        self.assertFalse(dog.check())
        with dog.reading():
            clock.t += 6
            self.assertTrue(dog.check())
            clock.t += 1
            self.assertFalse(dog.check())
        self.assertEqual(fired, [6])


class NormalizeTest(unittest.TestCase):

    def test_quiet_speech_is_raised_loud_is_kept(self):
        from services.sensor_speech.audio import normalize
        quiet = array.array("h", [1000, -500, 250, 0]).tobytes()
        out = array.array("h")
        out.frombytes(normalize(quiet, peak=0.5))
        self.assertEqual(list(out), [16383, -8191, 4095, 0])
        capped = array.array("h")
        capped.frombytes(normalize(quiet, peak=0.5, max_gain=10))
        self.assertEqual(list(capped), [10000, -5000, 2500, 0])
        loud = array.array("h", [30000, -20000]).tobytes()
        self.assertEqual(normalize(loud), loud)                   # never quieter
        self.assertEqual(normalize(b"\0\0" * 4), b"\0\0" * 4)    # silence stays silence
        self.assertEqual(len(normalize(b"\x01\x00\x02")), 2)       # odd byte dropped as in fade_edges


class FadeEdgesTest(unittest.TestCase):

    def test_ends_ramp_to_zero_middle_untouched(self):
        from services.sensor_speech.audio import fade_edges
        pcm = array.array("h", [3000] * 1600).tobytes()            # 100 ms at 16 kHz
        out = array.array("h")
        out.frombytes(fade_edges(pcm))
        self.assertEqual((out[0], out[-1]), (0, 0))
        self.assertTrue(all(a <= b for a, b in zip(out[:160], out[1:161])))   # rising over 10 ms
        self.assertEqual(set(out[160:-160]), {3000})
        self.assertEqual(len(fade_edges(b"\x01\x00")), 2)           # tiny input stays intact


class UtteranceArchiveTest(unittest.TestCase):

    def setUp(self):
        self.root = os.path.join(tempfile.mkdtemp(), "utterances")
        self.addCleanup(__import__("shutil").rmtree, os.path.dirname(self.root), True)
        self.wall = Clock(time_of(2026, 12, 8, 19, 30))

    def test_wav_and_json_side_by_side(self):
        archive = UtteranceArchive(self.root, wall=self.wall)
        wav = to_wav(VOICE * 20)
        path = archive.save(wav, {"text": "krabbler steh auf", "ts": self.wall.t + 0.25})
        self.assertTrue(path.endswith(os.path.join("2026-12-08", "193000-250.wav")))
        with open(path, "rb") as fh:
            self.assertEqual(fh.read(), wav)
        with open(path[:-4] + ".json", encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)["text"], "krabbler steh auf")
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o660)          # the web UI labels and deletes
        self.assertEqual(os.stat(os.path.dirname(path)).st_mode & 0o7777, 0o2770)
        self.assertEqual(os.stat(self.root).st_mode & 0o7777, 0o2770)
        self.assertEqual(sorted(os.listdir(os.path.dirname(path))), ["193000-250.json", "193000-250.wav"])  # no .part

    def test_prune_by_age_then_size(self):
        archive = UtteranceArchive(self.root, keep_days=2, max_mb=0.01, wall=self.wall)
        old = self.wall.t - 5 * 86400
        archive.save(b"x" * 100, {"ts": old})
        for i in range(4):
            archive.save(b"y" * 3000, {"ts": self.wall.t + i})
        archive.prune()
        self.assertEqual(os.listdir(self.root), ["2026-12-08"])
        left = sorted(os.listdir(os.path.join(self.root, "2026-12-08")))
        total = sum(os.path.getsize(os.path.join(self.root, "2026-12-08", f)) for f in left)
        self.assertLessEqual(total, 0.01 * 1024 * 1024)
        self.assertIn("193003-000.wav", left)    # newest kept, oldest dropped
        self.assertNotIn("193000-000.wav", left)

    def test_write_error_is_swallowed(self):
        blocker = os.path.join(os.path.dirname(self.root), "file")
        open(blocker, "w").close()
        archive = UtteranceArchive(os.path.join(blocker, "sub"), wall=self.wall)
        with mock.patch("builtins.print"):
            self.assertIsNone(archive.save(b"x", {"ts": self.wall.t}))


def time_of(*parts):
    import time
    return time.mktime(parts + (0, 0, 0, -1))


class LanguageAsrTest(unittest.TestCase):
    """config/language switches the recognizer between utterances."""

    def test_switch(self):
        from services.sensor_speech.asr import LanguageAsr
        built = []

        def factory(s):
            if s.get("vosk_model") == "broken":
                raise OSError("no model")
            built.append((s["language"], s.get("vosk_model"), s.get("whisper_prompt")))
            return types.SimpleNamespace(name="vosk", transcribe=lambda wav: s["language"])

        asr = LanguageAsr({"language": "de", "vosk_model": "de-model", "whisper_prompt": "Krabbler."},
                          {"en": {"vosk_model": "en-model", "whisper_prompt": "Crawler."},
                           "fr": {"vosk_model": "broken"}}, factory)
        self.assertEqual(asr.available(), ["de", "en", "fr"])
        asr.request("xx")
        self.assertFalse(asr.apply())
        asr.request("en")
        self.assertEqual(asr.transcribe(b""), "de")              # only apply() switches
        self.assertTrue(asr.apply())
        self.assertEqual((asr.language, asr.transcribe(b"")), ("en", "en"))
        asr.request("fr")
        self.assertFalse(asr.apply())                            # a missing model keeps the old one
        self.assertEqual(asr.language, "en")
        self.assertEqual(built, [("de", "de-model", "Krabbler."), ("en", "en-model", "Crawler.")])
