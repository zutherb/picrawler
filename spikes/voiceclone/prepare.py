#!/usr/bin/env python3
"""Cut Whisper-transcribed talks into a Piper training set (LJSpeech style).

Keeps segments of 1-15 s that Whisper was sure about, cut at the word times,
and only the main speaker: each segment's voice embedding (Resemblyzer) is
compared with the talk's average voice, so audience questions drop out.

    .venv-voice/bin/python prepare.py --out work/de raw/A.wav raw/B.wav
Writes <out>/wavs/*.wav (22050 Hz mono) and <out>/metadata.csv (file|text).
"""
import argparse
import os
import re
import json

import numpy as np
import soundfile as sf
from resemblyzer import VoiceEncoder, preprocess_wav

RATE = 22050


def segments(result):
    for s in result["segments"]:
        words = s.get("words") or []
        text = s["text"].strip()
        if not words or not text or re.search(r"[\[\]*♪]|untertitel|copyright", text, re.I):
            continue
        if s["avg_logprob"] < -0.6 or s["no_speech_prob"] > 0.4 or s["compression_ratio"] > 2.4:
            continue
        start, end = words[0]["start"] - 0.15, words[-1]["end"] + 0.25
        if not 1.0 <= end - start <= 15.0:
            continue
        yield start, end, text


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("wavs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--min-sim", type=float, default=0.75, help="voice similarity to the talk's average")
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, "wavs"), exist_ok=True)
    enc = VoiceEncoder("cpu")
    rows, total, kept_s, report = [], 0, 0.0, {}
    for wav in a.wavs:
        audio, rate = sf.read(wav, dtype="float32")
        result = json.load(open(wav + ".whisper.json", encoding="utf-8"))
        cand = list(segments(result))
        clips = [audio[max(0, int(s * rate)):int(e * rate)] for s, e, _ in cand]
        embs = np.array([enc.embed_utterance(preprocess_wav(c, source_sr=rate)) for c in clips])
        ref = embs.mean(0)
        ref /= np.linalg.norm(ref)
        sims = embs @ ref
        name = os.path.splitext(os.path.basename(wav))[0]
        kept = 0
        for i, ((s, e, text), clip, sim) in enumerate(zip(cand, clips, sims)):
            total += 1
            if sim < a.min_sim:
                continue
            if rate != RATE:
                import librosa
                clip = librosa.resample(clip, orig_sr=rate, target_sr=RATE)
            clip = clip / max(1e-6, np.abs(clip).max()) * 0.9
            fn = "%s_%04d.wav" % (name, i)
            sf.write(os.path.join(a.out, "wavs", fn), clip, RATE, subtype="PCM_16")
            rows.append("%s|%s" % (fn, text.replace("|", " ")))
            kept += 1
            kept_s += e - s
        report[name] = {"segments": len(result["segments"]), "candidates": len(cand), "kept": kept,
                        "sim_percentiles": [round(float(x), 2) for x in np.percentile(sims, [5, 25, 50, 75])]}
    with open(os.path.join(a.out, "metadata.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print(json.dumps(report, indent=1))
    print("%d clips, %.1f min -> %s" % (len(rows), kept_s / 60, a.out))


if __name__ == "__main__":
    main()
