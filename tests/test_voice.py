"""Voice playback device choice (services/voice/__main__.py)."""
import os
import shutil
import subprocess
import tempfile
import unittest
import wave
from array import array

from services.voice.__main__ import Piper, playback_devices, to_stereo, voice_model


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

