import array
import json
import os
import shutil
import tempfile
import threading
import time
import unittest

from services.sensor_speech.audio import FRAME_SAMPLES, UtteranceDetector
from services.sensor_speech.mics import Candidate, MicSet, MultiDetector, configured_microphones, pick
from services.sensor_speech.monitor import UtteranceArchive
from services.web.utterances import UtteranceStore


def frame(amplitude):
    return array.array("h", [amplitude if i % 2 else -amplitude for i in range(FRAME_SAMPLES)]).tobytes()


QUIET, LOUD = frame(50), frame(5000)
# 1 s quiet, 1 s speech, 1 s quiet
SCRIPT = [QUIET] * 33 + [LOUD] * 33 + [QUIET] * 33


class MultiDetectorTest(unittest.TestCase):

    def test_one_microphone_cuts_like_the_single_detector(self):
        single, multi = UtteranceDetector(), MultiDetector(["mic"])
        a = [single.feed(f) for f in SCRIPT]
        b = [multi.feed({"mic": f}) for f in SCRIPT]
        self.assertEqual([x for x in a if x], [x["mic"] for x in b if x])
        self.assertEqual(len([x for x in a if x]), 1)

    def test_the_louder_microphone_opens_the_window_for_both(self):
        det = MultiDetector(["usb", "hat"])
        out = [det.feed({"usb": f, "hat": QUIET}) for f in SCRIPT]
        cut = [x for x in out if x]
        self.assertEqual(len(cut), 1)
        self.assertEqual(len(cut[0]["usb"]), len(cut[0]["hat"]))        # same time window
        self.assertGreater(det.last_snr["usb"], det.last_snr["hat"] + 20)


class PickTest(unittest.TestCase):

    def test_confidence_then_snr(self):
        usb = Candidate("usb", "steh auf", 0.9, 10.0)
        hat = Candidate("hat", "geh auf", 0.6, 20.0)
        self.assertEqual(pick([usb, hat]), (usb, False))
        close = Candidate("hat", "steh auf", 0.88, 20.0)               # within CONF_TIE: SNR decides
        self.assertEqual(pick([usb, close]), (close, True))
        self.assertEqual(pick([Candidate("usb", "", None, 30.0), hat])[0], hat)   # words beat silence
        whisper = [Candidate("usb", "a", None, 5.0), Candidate("hat", "b", None, 9.0)]
        self.assertEqual(pick(whisper)[0].mic, "hat")

    def test_forced_microphone(self):
        usb, hat = Candidate("usb", "steh auf", 0.9, 10.0), Candidate("hat", "", None, 3.0)
        self.assertEqual(pick([usb, hat], "hat")[0], hat)
        self.assertEqual(pick([usb, hat], "gone")[0], usb)


class MicSetTest(unittest.TestCase):

    def test_missing_second_microphone_is_left_out(self):
        class Mic:
            def __init__(self, index):
                self.index, self.name = index, "dev%d" % index

            def read(self):
                time.sleep(0.001)
                return QUIET

            def close(self):
                pass

        def opener(device, taken):
            if device == "fusion":
                raise RuntimeError("no input device matching 'fusion'")
            return Mic(len(taken))

        mics = MicSet([{"name": "usb", "device": ""}, {"name": "hat", "device": "fusion"}], opener)
        self.assertEqual((mics.order, list(mics.missing)), (["usb"], ["hat"]))
        self.assertEqual(set(mics.read()), {"usb"})
        self.assertFalse(mics.status()["hat"]["ok"])
        mics.close()
        with self.assertRaises(RuntimeError):
            MicSet([{"name": "hat", "device": "fusion"}], opener)

    def numbered(self):
        class Mic:
            """Hands out the numbers 0, 1, ... as frames, as far as allowed."""
            def __init__(self, name):
                self.name, self.index, self.n = name, name, 0
                self.allowed, self.taken = threading.Semaphore(0), threading.Semaphore(0)

            def read(self):
                if self.n:
                    self.taken.release()           # the frame before is in the queue
                self.allowed.acquire()
                self.n += 1
                return self.n - 1

            def record(self, frames):
                for _ in range(frames):
                    self.allowed.release()
                for _ in range(frames):
                    if not self.taken.acquire(timeout=5):
                        raise AssertionError("%s is not read while the loop is busy" % self.name)

            def close(self):
                self.allowed.release()

        opened = {}
        mics = MicSet([{"name": "usb", "device": "usb"}, {"name": "hat", "device": "hat"}],
                      lambda device, taken: opened.setdefault(device, Mic(device)))
        self.addCleanup(mics.close)
        return mics, opened

    def test_blocks_at_different_times_lose_nothing(self):
        mics, opened = self.numbered()
        heard = []
        for _ in range(30):                        # usb delivers 4 frames, read at once, then hat 4
            opened["usb"].record(4)
            heard += [mics.read()["hat"] for _ in range(4)]
            opened["hat"].record(4)
        self.assertEqual(heard[4:], list(range(116)))       # late by one block, then without a gap

    def test_recording_goes_on_while_the_loop_is_busy(self):
        mics, opened = self.numbered()
        opened["hat"].record(40)                   # nobody calls read() meanwhile, e.g. 1.2 s of recognition
        opened["usb"].record(40)
        pairs = [mics.read() for _ in range(40)]
        self.assertEqual([p["usb"] for p in pairs], list(range(40)))          # nothing lost
        self.assertEqual([p["hat"] for p in pairs], list(range(40)))          # and still side by side

    def test_a_silent_microphone_does_not_block_the_end(self):
        mics, _ = self.numbered()
        stopping = threading.Event()
        threading.Timer(0.1, stopping.set).start()
        self.assertIsNone(mics.read(stopping))

    def test_configuration(self):
        self.assertEqual(configured_microphones({"device_name": "USB"}), [{"name": "mic", "device": "USB"}])
        self.assertEqual(configured_microphones({"microphones": [{"name": "USB", "device": "x"}]}),
                         [{"name": "usb", "device": "x"}])
        with self.assertRaises(ValueError):
            configured_microphones({"microphones": [{"name": "a"}, {"name": "a"}]})


class ArecordTest(unittest.TestCase):

    def command(self, script):
        fd, path = tempfile.mkstemp()
        with os.fdopen(fd, "w") as f:
            f.write("#!/bin/sh\n" + script)
        os.chmod(path, 0o755)
        self.addCleanup(os.remove, path)
        return path

    def test_reads_whole_frames_and_reports_the_end(self):
        from services.sensor_speech.__main__ import open_arecord
        # two frames of 4 samples in odd pieces, then the device is gone
        stream = open_arecord("USB Audio (hw:3,0)", 48000, 4, self.command(
            "printf 'aaaaa'; printf 'aaabbbb'; printf 'bbbb'; exit 1\n"))
        self.assertEqual(stream.read(4), b"b" * 8)
        with self.assertRaises(OSError):
            stream.read(4)
        stream.close()

    def test_falls_back_when_the_device_cannot(self):
        from services.sensor_speech.__main__ import open_arecord
        self.assertIsNone(open_arecord("voicehat (hw:2,0)", 48000, 4, self.command("exit 1\n")))
        self.assertIsNone(open_arecord("pulse", 48000, 4, self.command("cat /dev/zero\n")))
        self.assertIsNone(open_arecord("USB (hw:3,0)", 48000, 4, "/nonexistent/arecord"))


    def test_alsa_device_by_name(self):
        from services.sensor_speech.__main__ import AlsaMicrophone
        mic = AlsaMicrophone("default", self.command('[ "$3" = default ] && cat /dev/zero\n'))
        self.addCleanup(mic.close)
        self.assertEqual((mic.name, mic.read()), ("alsa:default", bytes(2 * FRAME_SAMPLES)))
        with self.assertRaises(OSError):              # busy or not there
            AlsaMicrophone("default", self.command("exit 1\n"))


class TracksAndStatsTest(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)

    def record(self, ts, mics, chosen, label=None):
        archive = UtteranceArchive(self.root)
        wav = b"RIFF" + b"\0" * 100
        meta = {"text": dict((m, t) for m, t, _ in mics)[chosen], "mic": chosen, "ts": ts,
                "agree": len({t for _, t, _ in mics if t}) == 1,
                "mics": [{"mic": m, "text": t, "conf": c, "snr_db": 10.0} for m, t, c in mics]}
        path = archive.save(wav, meta, extra={m: wav for m, _, _ in mics})
        if label:
            with open(path[:-4] + ".label.json", "w") as fh:
                json.dump(label, fh)
        return path

    def test_tracks_are_kept_listed_and_deleted(self):
        path = self.record(1796754817.0, [("usb", "steh auf", 0.9), ("hat", "geh auf", 0.5)], "usb")
        self.assertTrue(os.path.isfile(path[:-4] + ".hat.wav"))
        store = UtteranceStore(self.root)
        item = store.list("all")["items"][0]
        self.assertEqual((item["mic"], item["audio"]), ("usb", ["usb", "hat"]))
        self.assertTrue(store.wav_path(item["id"], "hat").endswith(".hat.wav"))
        from services.web.utterances import UtteranceError
        with self.assertRaises(UtteranceError):
            store.wav_path(item["id"], "../x")
        store.delete(item["id"])
        self.assertEqual(os.listdir(os.path.dirname(path)) if os.path.isdir(os.path.dirname(path)) else [], [])

    def test_stats_against_labels(self):
        ok = {"verdict": "ok", "text": "steh auf"}
        self.record(1796754817.0, [("usb", "steh auf", 0.9), ("hat", "geh auf", 0.5)], "usb", ok)
        self.record(1796754818.0, [("usb", "geh auf", 0.7), ("hat", "steh auf", 0.6)], "usb",
                    {"verdict": "fixed", "text": "Steh auf!"})
        self.record(1796754819.0, [("usb", "", None), ("hat", "", None)], "usb", {"verdict": "noise", "text": ""})
        self.record(1796754820.0, [("usb", "x", 0.9), ("hat", "y", 0.5)], "usb", {"verdict": "unclear", "text": ""})
        stats = UtteranceStore(self.root).mic_stats()
        self.assertEqual(stats["choice"], {"n": 3, "right": 2, "oracle": 3, "agree": 0, "agree_right": 0})
        self.assertEqual((stats["mics"]["usb"]["right"], stats["mics"]["hat"]["right"]), (2, 2))
        self.assertEqual((stats["mics"]["usb"]["chosen"], stats["mics"]["usb"]["chosen_right"]), (3, 2))
        self.assertEqual(stats["mics"]["usb"]["mean_conf"], 0.8)
