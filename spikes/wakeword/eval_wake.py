#!/usr/bin/env python3
"""How well does a wake word detector do on real recordings?

Reads the takes of spikes/functiongemma/record_wakeword.py (one JSONL per
session, WAVs per microphone) and counts per microphone:

  positive    "Roboter ..." takes in which the detector woke (want: all)
  confusable  "Roberta", "Motor", ... takes in which it woke (want: none)
  negative    false wakes per hour of talk/TV/noise without the wake word

Detectors:
  vosk   what the robot does today: Vosk small model with the speech
         sensor's grammar (services/sensor_speech/vosk_grammar_de.json),
         input normalized like the sensor does, every final result through
         the agent's wake word rule (Agent.strip_wake_word / is_bare_wake_word)
  oww    an openWakeWord model (--oww model.onnx), woke if any frame's
         score >= --threshold
  oww+vosk  two stages: every oww trigger (low --threshold) is checked by
         Vosk with a one-word grammar on the 2 s before and 0.4 s after
         it; only "roboter" wakes (the robot would add 0.4 s delay)

    .venv-train/bin/python ../wakeword/eval_wake.py vosk --data work/wake
    .venv-litert/bin/python ../wakeword/eval_wake.py oww --oww roboter.onnx --data work/wake
    ... --noise servos.wav --snr 5     # the same with walking servos underneath
"""
import argparse
import collections
import glob
import json
import os
import sys
import time
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
RATE = 16000


TEST_SESSIONS = os.path.join(HERE, "test_sessions.txt")


def test_sessions(path=TEST_SESSIONS):
    """Session ids kept out of training (first word of each line, # comments)."""
    if not os.path.exists(path):
        return set()
    return {line.split("#")[0].split()[0] for line in open(path) if line.split("#")[0].strip()}


def load_takes(data_dir, mics, sessions=None, exclude=()):
    takes = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.jsonl"))):
        session = os.path.basename(path)[:-6]
        if (sessions is not None and session not in sessions) or session in exclude:
            continue
        base = os.path.dirname(os.path.dirname(os.path.abspath(data_dir)))   # paths are relative to functiongemma/
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            for mic, rel in row["files"].items():
                if mics and mic not in mics:
                    continue
                wav = rel if os.path.isabs(rel) else os.path.join(base, rel)
                with wave.open(wav, "rb") as w:
                    assert w.getframerate() == RATE and w.getnchannels() == 1, wav
                    pcm = w.readframes(w.getnframes())
                if len(pcm) < RATE:            # dropped SSH link: empty file
                    continue
                takes.append({"session": os.path.basename(path)[:-6], "mic": mic, "kind": row["kind"],
                              "text": row["text"], "pcm": pcm, "wav": wav})
    return takes


def mix_noise(takes, noise_wav, snr_db, seed=0):
    """Add looped noise (e.g. walking servos) to every take.

    The noise level follows the take's speech: its loudest 0.5 s window
    sits snr_db above the noise. Negatives get the level of the median
    positive, so they are not quieter than the speech they stand in for.
    """
    import numpy as np
    with wave.open(noise_wav, "rb") as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1, noise_wav
        noise = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    noise /= np.sqrt((noise ** 2).mean())
    rng = np.random.default_rng(seed)

    def speech_rms(a):
        win = RATE // 2
        return max(np.sqrt((a[i:i + win] ** 2).mean()) for i in range(0, max(1, len(a) - win + 1), win // 2))

    arrays = [np.frombuffer(t["pcm"], np.int16).astype(np.float32) for t in takes]
    levels = [speech_rms(a) for a in arrays]
    pos = sorted(l for l, t in zip(levels, takes) if t["kind"] == "positive") or [1000.0]
    for t, a, level in zip(takes, arrays, levels):
        if t["kind"] == "negative":
            level = pos[len(pos) // 2]
        start = rng.integers(len(noise))
        n = np.resize(np.roll(noise, -start), len(a))
        out = a + n * level / 10 ** (snr_db / 20)
        t["pcm"] = np.clip(out, -32768, 32767).astype(np.int16).tobytes()
    return takes


class VoskDetector:
    def __init__(self, model_path, grammar_path):
        from vosk import Model, SetLogLevel
        from services.agent.agent import Agent
        from services.sensor_speech.audio import normalize
        SetLogLevel(-1)
        self.model = Model(model_path)
        self.grammar = json.dumps(json.load(open(grammar_path, encoding="utf-8")) + ["[unk]"], ensure_ascii=False)
        self.agent = Agent(lambda *a: None, [], world=object())
        self.normalize = normalize

    def utterances(self, pcm):
        from vosk import KaldiRecognizer
        rec = KaldiRecognizer(self.model, RATE, self.grammar)
        out = []
        step = RATE // 5 * 2
        for i in range(0, len(pcm), step):
            if rec.AcceptWaveform(pcm[i:i + step]):
                out.append(json.loads(rec.Result()).get("text", ""))
        out.append(json.loads(rec.FinalResult()).get("text", ""))
        return [t.replace("[unk]", "").strip() for t in out if t.replace("[unk]", "").strip()]

    def wakes(self, pcm):
        """Number of utterances that wake the agent, and what was heard."""
        # the sensor normalizes each VAD utterance; for long takes do it per 5 s
        chunk = RATE * 2 * 5
        heard = []
        for i in range(0, len(pcm), chunk):
            heard += self.utterances(self.normalize(pcm[i:i + chunk]))
        n = sum(self.agent.strip_wake_word(t) is not None or self.agent.is_bare_wake_word(t) for t in heard)
        return n, heard


class OwwDetector:
    def __init__(self, model_path, threshold, cooldown_s=2.0):
        from openwakeword.model import Model
        self.oww = Model(wakeword_models=[model_path], inference_framework="onnx")
        self.threshold, self.cooldown = threshold, cooldown_s

    def wakes(self, pcm):
        import numpy as np
        self.oww.reset()
        audio = np.frombuffer(pcm, np.int16)
        n, last, best = 0, -1e9, 0.0
        for i in range(0, len(audio) - 1279, 1280):         # 80 ms frames
            score = max(self.oww.predict(audio[i:i + 1280]).values())
            best = max(best, score)
            t = i / RATE
            if score >= self.threshold and t - last > self.cooldown:
                n, last = n + 1, t
        return n, ["max %.2f" % best]


class TwoStageDetector(OwwDetector):
    """oww at a low threshold proposes, Vosk ("roboter" or nothing) confirms."""

    BEFORE_S, AFTER_S, RETRY_S = 2.0, 0.4, 0.5

    def __init__(self, model_path, threshold, vosk_model, cooldown_s=2.0):
        super().__init__(model_path, threshold, cooldown_s)
        from vosk import Model, SetLogLevel
        from services.sensor_speech.audio import normalize
        SetLogLevel(-1)
        self.vosk = Model(vosk_model)
        self.normalize = normalize

    def confirm(self, audio):
        from vosk import KaldiRecognizer
        rec = KaldiRecognizer(self.vosk, RATE, json.dumps(["roboter", "[unk]"]))
        rec.AcceptWaveform(self.normalize(audio.tobytes(), 0.5))
        return "roboter" in json.loads(rec.FinalResult()).get("text", "")

    def wakes(self, pcm):
        import numpy as np
        self.oww.reset()
        audio = np.frombuffer(pcm, np.int16)
        n, last, best, checked, rejected = 0, -1e9, 0.0, -1e9, 0
        for i in range(0, len(audio) - 1279, 1280):
            score = max(self.oww.predict(audio[i:i + 1280]).values())
            best = max(best, score)
            t = i / RATE
            if score >= self.threshold and t - last > self.cooldown and t - checked > self.RETRY_S:
                checked = t
                end = i + 1280
                window = audio[max(0, end - int(self.BEFORE_S * RATE)):end + int(self.AFTER_S * RATE)]
                if self.confirm(window):
                    n, last = n + 1, t
                else:
                    rejected += 1
        return n, ["max %.2f" % best, "vosk rejected %d" % rejected]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("detector", choices=["vosk", "oww", "oww+vosk"])
    p.add_argument("--data", default=os.path.join(ROOT, "spikes/functiongemma/work/wake"))
    p.add_argument("--mic", nargs="*", help="only these microphones (pi, mac)")
    p.add_argument("--vosk-model", default=os.path.join(ROOT, "spikes/functiongemma/work/vosk/vosk-model-small-de-0.15"))
    p.add_argument("--grammar", default=os.path.join(ROOT, "services/sensor_speech/vosk_grammar_de.json"))
    p.add_argument("--oww")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--noise", help="mono 16 kHz WAV mixed under every take (e.g. walking servos)")
    p.add_argument("--snr", type=float, default=10.0, help="speech over --noise in dB (default 10)")
    p.add_argument("--test-only", action="store_true", help="only the sessions in test_sessions.txt")
    p.add_argument("--out")
    p.add_argument("-v", action="store_true", help="print every miss and false wake")
    args = p.parse_args()

    takes = load_takes(args.data, args.mic, sessions=test_sessions() if args.test_only else None)
    if args.noise:
        takes = mix_noise(takes, args.noise, args.snr)
    if args.detector == "vosk":
        det = VoskDetector(args.vosk_model, args.grammar)
    elif args.detector == "oww":
        det = OwwDetector(args.oww, args.threshold)
    else:
        det = TwoStageDetector(args.oww, args.threshold, args.vosk_model)
    stats = collections.defaultdict(lambda: {"takes": 0, "woke": 0, "wakes": 0, "seconds": 0.0})
    rows = []
    t0 = time.monotonic()
    for take in takes:
        n, heard = det.wakes(take["pcm"])
        s = stats[(take["mic"], take["kind"])]
        s["takes"] += 1
        s["woke"] += n > 0
        s["wakes"] += n
        s["seconds"] += len(take["pcm"]) / 2 / RATE
        rows.append({k: take[k] for k in ("session", "mic", "kind", "text", "wav")} | {"wakes": n, "heard": heard})
        bad = (n == 0) if take["kind"] == "positive" else n > 0
        if args.v and bad:
            print("%-10s %-4s %-40s -> %s" % (take["kind"], take["mic"], take["text"][:40], " | ".join(heard)[:90]))
    print("%d takes in %.0f s" % (len(takes), time.monotonic() - t0))
    summary = {}
    for (mic, kind), s in sorted(stats.items()):
        if kind == "negative":
            line = "%d false wakes in %.1f min (%.1f per hour)" % (s["wakes"], s["seconds"] / 60,
                                                                     s["wakes"] / s["seconds"] * 3600)
        else:
            line = "woke in %d/%d takes" % (s["woke"], s["takes"])
        summary["%s %s" % (mic, kind)] = line
        print("  %-4s %-10s %s" % (mic, kind, line))
    if args.out:
        def rel(path):      # results are committed: no home directories in them
            return path and (os.path.relpath(path, ROOT) if os.path.isabs(path) else path)
        rows = [dict(r, wav=rel(r["wav"])) if "wav" in r else r for r in rows]
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"detector": args.detector, "oww": rel(args.oww), "threshold": args.threshold,
                       "noise": args.noise and os.path.basename(args.noise), "snr": args.noise and args.snr,
                       "summary": summary, "rows": rows}, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
