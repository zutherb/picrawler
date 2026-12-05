"""Voice playback device choice (services/voice/__main__.py)."""
import subprocess
import unittest

from services.voice.__main__ import Piper, playback_devices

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

    def test_devices(self):
        self.assertEqual(playback_devices(), [None])
        self.assertEqual(playback_devices("hw:1", MAC.lower()), ["bluealsa:DEV=%s,PROFILE=a2dp" % MAC, "hw:1"])
        with self.assertRaises(ValueError):
            playback_devices("", "00:E0:4C:5B:0C:4F,PROFILE=sco")

    def test_bluetooth_first_then_fallback(self):
        bt = "bluealsa:DEV=%s,PROFILE=a2dp" % MAC
        run = FakeRun()
        piper = Piper("piper", "m.onnx", bluetooth_speaker=MAC, run=run)
        self.assertEqual(piper.play("x.wav"), bt)
        run.down.add(bt)                          # speaker switched off
        self.assertIsNone(piper.play("x.wav"))
        self.assertEqual(run.calls[-1], ["aplay", "-q", "x.wav"])
        run.down.add(None)
        with self.assertRaises(subprocess.CalledProcessError):
            piper.play("x.wav")

    def test_say_synthesizes_then_plays(self):
        run = FakeRun()
        Piper("piper", "m.onnx", run=run).say("Hallo")
        self.assertEqual(run.calls[0][:3], ["piper", "--model", "m.onnx"])
        self.assertEqual(run.calls[1][:2], ["aplay", "-q"])


if __name__ == "__main__":
    unittest.main()
