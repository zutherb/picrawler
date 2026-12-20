"""Voice playback device choice (services/voice/__main__.py)."""
import os
import queue
import shutil
import subprocess
import tempfile
import unittest
import wave
from array import array

from services.mcp.protocol import SAY_MAX_CHARS
from services.voice.__main__ import MAX_CHARS, Piper, Speeches, louder, playback_devices, to_stereo, voice_model


def write_wav(path, samples, rate=22050, channels=1):
    with wave.open(path, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(array("h", samples).tobytes())


def read_wav(path):
    with wave.open(path, "rb") as w:
        return w.getnchannels(), w.getframerate(), array("h", w.readframes(w.getnframes()))

MAC = "00:E0:4C:5B:0C:4F"


class FakeRun:
    """aplay fails on the devices in `down`."""

    def __init__(self, down=()):
        self.down = set(down)
        self.calls = []

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd)
        device = cmd[cmd.index("-D") + 1] if "-D" in cmd else None
        if cmd[0] == "aplay" and device in self.down:
            raise subprocess.CalledProcessError(1, cmd)


class SpeechesTest(unittest.TestCase):

    def drain(self, speeches):
        texts = []
        while True:
            try:
                texts.append(speeches.get(timeout=0.01))
            except queue.Empty:
                return texts

    def test_a_reply_drops_the_oldest_a_say_drops_itself(self):
        speeches = Speeches()
        for suffix, text in (("agent/reply", "1"), ("voice/say", "2"), ("voice/say", "3")):
            speeches.on_message(suffix, {"text": text}, False)
        self.assertEqual(self.drain(speeches), ["1", "2"])
        for text in "123":
            speeches.on_message("agent/reply", {"text": text}, False)
        self.assertEqual(self.drain(speeches), ["2", "3"])

    def test_ignores_retained_other_and_empty(self):
        speeches = Speeches()
        speeches.on_message("voice/say", {"text": "old"}, True)
        speeches.on_message("voice/status", {"text": "x"}, False)
        for payload in ({"text": " "}, {"text": 5}, {}, "x"):
            speeches.on_message("voice/say", payload, False)
        self.assertEqual(self.drain(speeches), [])

    def test_say_limit_matches_the_voice(self):
        self.assertEqual(SAY_MAX_CHARS, MAX_CHARS)


class PlaybackTest(unittest.TestCase):

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir)
        self.wav = os.path.join(self.dir, "say.wav")
        write_wav(self.wav, [0, 1000, -1000, 500])

    def test_devices(self):
        self.assertEqual(playback_devices(), [None])
        self.assertEqual(playback_devices("hw:1", MAC.lower()), ["bluealsa:DEV=%s,PROFILE=a2dp" % MAC, "hw:1"])
        with self.assertRaises(ValueError):
            playback_devices("", "00:E0:4C:5B:0C:4F,PROFILE=sco")

    def test_bluetooth_first_then_fallback(self):
        bt = "bluealsa:DEV=%s,PROFILE=a2dp" % MAC
        run = FakeRun()
        piper = Piper("piper", "m.onnx", bluetooth_speaker=MAC, run=run)
        self.assertEqual(piper.play(self.wav), bt)
        self.assertTrue(run.calls[-1][-1].endswith("say-bt.wav"))    # stereo copy for the speaker
        run.down.add(bt)                          # speaker switched off
        self.assertIsNone(piper.play(self.wav))
        self.assertEqual(run.calls[-1], ["aplay", "-q", self.wav])   # the original for the HAT
        run.down.add(None)
        with self.assertRaises(subprocess.CalledProcessError):
            piper.play(self.wav)

    def test_all_outputs_plays_everywhere_at_once(self):
        bt = "bluealsa:DEV=%s,PROFILE=a2dp" % MAC
        run = FakeRun()
        piper = Piper("piper", "m.onnx", device="hw:2", bluetooth_speaker=MAC, run=run, all_outputs=True)
        self.assertEqual(piper.play(self.wav), [bt, "hw:2"])
        played = {c[c.index("-D") + 1]: c[-1] for c in run.calls}
        self.assertTrue(played[bt].endswith("say-bt.wav"))       # stereo copy for the speaker
        self.assertEqual(played["hw:2"], self.wav)               # the original for the HAT
        run.down.add(bt)                                          # speaker switched off: the HAT alone
        self.assertEqual(piper.play(self.wav), ["hw:2"])
        run.down.add("hw:2")
        with self.assertRaises(subprocess.CalledProcessError):
            piper.play(self.wav)

    def test_to_stereo_doubles_rate_and_channels(self):
        out = os.path.join(self.dir, "bt.wav")
        to_stereo(self.wav, out)
        channels, rate, samples = read_wav(out)
        self.assertEqual((channels, rate), (2, 44100))
        left, right = samples[0::2], samples[1::2]
        self.assertEqual(left, right)
        self.assertEqual(list(left), [0, 500, 1000, 0, -1000, -250, 500, 500])   # interpolated
        write_wav(self.wav, [100, 300, -100, -300], rate=44100, channels=2)        # stereo in
        to_stereo(self.wav, out)
        self.assertEqual(list(read_wav(out)[2]), [200, 200, -200, -200])

    def test_louder_lifts_quiet_parts_without_clipping(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = os.path.join(tmp, "a.wav"), os.path.join(tmp, "b.wav")
            with wave.open(src, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(22050)
                w.writeframes(array("h", [0, 1000, -1000, 32767, -32768]).tobytes())
            louder(src, dst, 8)
            with wave.open(dst, "rb") as w:
                self.assertEqual((w.getnchannels(), w.getframerate()), (1, 22050))
                out = array("h", w.readframes(w.getnframes()))
        self.assertEqual(out[0], 0)
        self.assertAlmostEqual(out[1], 2512, delta=15)      # + 8 dB
        self.assertEqual(out[1], -out[2])
        self.assertTrue(30000 < out[3] <= 32767)

    def test_gain_only_on_the_board_speaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = os.path.join(tmp, "say.wav")
            with wave.open(wav, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(22050)
                w.writeframes(bytes(200))
            p = Piper("piper", "m", "plughw:2", "00:E0:4C:5B:0C:4F", gain_db=8)
            paths = [os.path.basename(p._path(wav, d)) for d in p.devices]
            self.assertEqual(paths, ["say-bt.wav", "say-loud.wav"])
            self.assertEqual(Piper("piper", "m")._path(wav, None), wav)

    def test_say_synthesizes_then_plays(self):
        run = FakeRun()
        Piper("piper", "m.onnx", run=run).say("Hallo")
        self.assertEqual(run.calls[0][:3], ["piper", "--model", "m.onnx"])
        self.assertEqual(run.calls[1][:2], ["aplay", "-q"])


if __name__ == "__main__":
    unittest.main()


class VoiceModelTest(unittest.TestCase):

    def test_model_per_language(self):
        models = {"de": "/v/de.onnx", "en": "/v/en.onnx"}
        self.assertEqual(voice_model(models, "en", "/v/de.onnx"), "/v/en.onnx")
        self.assertEqual(voice_model(models, "fr", "/v/de.onnx"), "/v/de.onnx")
        self.assertEqual(voice_model({}, "en", "/v/de.onnx"), "/v/de.onnx")

