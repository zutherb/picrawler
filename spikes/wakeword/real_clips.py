#!/usr/bin/env python3
"""Real recordings (record_wakeword.py takes) as openWakeWord training clips.

Synthetic Piper voices alone did not carry over to a real speaker: the
first model scored ~0.001 on real "Roboter" takes. This adds the real takes:

  positive    cut 0.15 s after the end of "Roboter" (Vosk word times), so
              the clip ends on the wake word like the synthetic ones, and
              --variants copies each with its own speed/pitch (0.88-1.14x)
              and gain
  confusable  whole take -> negative (with --variants copies)
  negative    background minutes cut into 3 s pieces -> negative

Writes <out>/positive_train/real-*.wav and <out>/negative_train/real-*.wav;
openwakeword's augmentation adds room echo and background noise on top.

    .venv-train/bin/python ../wakeword/real_clips.py --data work/wake --out /tmp/real

--labels takes the utterances labelled on the Speech page instead (a copy of
the robot's speech/utterances, every microphone's WAV): a label with
"Roboter" in it is a positive, "noise" a negative. --before keeps the later
ones for testing, --skip leaves out doubtful labels.

    ... real_clips.py --labels utterances --before 2026-12-18/0923 --skip 2026-12-11/162705-838 --out /tmp/labels
"""
import argparse
import difflib
import glob
import json
import os
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
from eval_wake import RATE, load_takes, test_sessions   # noqa: E402

VOSK = os.path.join(ROOT, "spikes/functiongemma/work/vosk/vosk-model-small-de-0.15")


def write(path, a):
    peak = np.abs(a).max() or 1.0
    a = a * min(1.0, 30000 / peak)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.clip(a, -32768, 32767).astype(np.int16).tobytes())


def normalize(a, target=3000.0):
    """Loudest 0.5 s window to target RMS: the Pi takes are ~20x quieter."""
    win = RATE // 2
    rms = max(np.sqrt((a[i:i + win] ** 2).mean()) for i in range(0, max(1, len(a) - win + 1), win // 4))
    return a * (target / max(rms, 1.0))


def variant(a, rng):
    speed = rng.uniform(0.88, 1.14)                 # resample: tempo and pitch together
    idx = np.arange(0, len(a) - 1, speed)
    return np.interp(idx, np.arange(len(a)), a) * 10 ** (rng.uniform(-8, 3) / 20)


class WordTimes:
    def __init__(self, model_path):
        from vosk import Model, SetLogLevel
        SetLogLevel(-1)
        self.model = Model(model_path)

    def roboter_end(self, pcm, text):
        """End (s) of "Roboter" in a take of the known text, or None.

        Free recognition hears "Roboter" as "aber da" in half the takes; with
        the prompted sentence as the only grammar Vosk just places the words."""
        from vosk import KaldiRecognizer
        sentence = " ".join(w for w in text.lower().replace(",", " ").split())
        rec = KaldiRecognizer(self.model, RATE, json.dumps([sentence, "roboter", "[unk]"], ensure_ascii=False))
        rec.SetWords(True)
        words = []
        for i in range(0, len(pcm), 8000):
            if rec.AcceptWaveform(pcm[i:i + 8000]):
                words += json.loads(rec.Result()).get("result", [])
        words += json.loads(rec.FinalResult()).get("result", [])
        for w in words:
            if difflib.SequenceMatcher(None, w["word"], "roboter").ratio() >= 0.75:
                return w["end"]
        return None


def load_labels(root, before=None, skip=()):
    """Takes like load_takes() from labelled utterances (<day>/<time>[.<mic>].wav + .label.json)."""
    takes = []
    for path in sorted(glob.glob(os.path.join(root, "*", "*.label.json"))):
        base = path[:-len(".label.json")]
        key = os.path.relpath(base, root)
        if key in skip or (before and key >= before):
            continue
        with open(path, encoding="utf-8") as f:
            label = json.load(f)
        if "roboter" in (label.get("text") or "").lower():
            kind = "positive"
        elif label.get("verdict") == "noise":
            kind = "utterance"
        else:                              # a command without the wake word: it may have been cut off
            continue
        wavs = {p[len(base) + 1:-4]: p for p in glob.glob(base + ".*.wav")} or {"main": base + ".wav"}
        for mic, wav in sorted(wavs.items()):
            with wave.open(wav, "rb") as w:
                if w.getframerate() != RATE or w.getnchannels() != 1:
                    raise ValueError("%s is not 16 kHz mono" % wav)
                takes.append({"mic": mic, "session": key.replace("/", "-"), "kind": kind,
                              "text": label.get("text") or "", "pcm": w.readframes(w.getnframes())})
    return takes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=os.path.join(ROOT, "spikes/functiongemma/work/wake"))
    p.add_argument("--out", required=True)
    p.add_argument("--variants", type=int, default=20, help="copies per positive/confusable take")
    p.add_argument("--vosk-model", default=VOSK)
    p.add_argument("--labels", help="labelled utterances of the robot instead of --data")
    p.add_argument("--before", help="with --labels: only utterances before this <day>/<time>")
    p.add_argument("--skip", nargs="*", default=[], help="with --labels: <day>/<time> to leave out")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    for d in ("positive_train", "negative_train"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    wt = WordTimes(args.vosk_model)
    counts = {"positive": 0, "positive_no_word": 0, "confusable": 0, "negative": 0, "utterance": 0}
    if args.labels:
        takes = load_labels(args.labels, args.before, args.skip)
    else:
        held_out = test_sessions()
        print("left out (test_sessions.txt): %s" % ", ".join(sorted(held_out)) or "-")
        takes = load_takes(args.data, None, exclude=held_out)
    for n, take in enumerate(takes):
        a = np.frombuffer(take["pcm"], np.int16).astype(np.float32)
        a = a - a.mean()
        tag = "real-%s-%s-%04d" % (take["mic"], take["session"][-6:], n)
        if take["kind"] == "positive":
            loud = np.clip(normalize(a), -32768, 32767).astype(np.int16).tobytes()
            end = wt.roboter_end(loud, take["text"])
            if end is None:            # not found: unusable, the word could be anywhere
                counts["positive_no_word"] += 1
                print("no 'Roboter' in %s %s: %s" % (take["mic"], take["session"], take["text"]))
                continue
            a = normalize(a[max(0, int((end - 1.6) * RATE)):int((end + 0.15) * RATE)])
            write(os.path.join(args.out, "positive_train", tag + ".wav"), a)
            for v in range(args.variants - 1):
                write(os.path.join(args.out, "positive_train", "%s-v%02d.wav" % (tag, v)), variant(a, rng))
            counts["positive"] += 1
        elif take["kind"] == "utterance":
            for i in range(0, max(1, len(a) - RATE), 3 * RATE):      # a last piece of 1 s or more counts
                piece = normalize(a[i:i + 3 * RATE])
                name = os.path.join(args.out, "negative_train", "%s-%03d" % (tag, i // (3 * RATE)))
                write(name + ".wav", piece)
                for v in range(2):
                    write("%s-v%02d.wav" % (name, v), variant(piece, rng))
            counts["utterance"] += 1
        elif take["kind"] == "confusable":
            a = normalize(a)
            write(os.path.join(args.out, "negative_train", tag + ".wav"), a)
            for v in range(args.variants - 1):
                write(os.path.join(args.out, "negative_train", "%s-v%02d.wav" % (tag, v)), variant(a, rng))
            counts["confusable"] += 1
        else:
            for i in range(0, len(a) - 3 * RATE + 1, 3 * RATE):
                write(os.path.join(args.out, "negative_train", "%s-%03d.wav" % (tag, i // (3 * RATE))),
                      a[i:i + 3 * RATE])
                counts["negative"] += 1
    print(counts)


if __name__ == "__main__":
    main()
