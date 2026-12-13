#!/usr/bin/env python3
"""Keep only clips whose audio says what metadata.csv claims.

Each clip is transcribed again (Whisper, MLX) and compared with its text by
character error rate; clips above --max-cer are dropped (text from the
neighbouring segment, words cut off at the edges). Also drops clips with an
implausible speaking rate.

    .venv-voice/bin/python verify.py --data work/de --lang de --out work/de-clean
"""
import argparse
import os
import re
import shutil
import unicodedata

import mlx_whisper
import soundfile as sf


def norm(t):
    t = unicodedata.normalize("NFKC", t.lower())
    return re.sub(r"[^\w]+", "", t)


def cer(a, b):
    a, b = norm(a), norm(b)
    if not a:
        return 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(a)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--lang", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-cer", type=float, default=0.08)
    p.add_argument("--model", default="mlx-community/whisper-large-v3-mlx")
    a = p.parse_args()
    os.makedirs(os.path.join(a.out, "wavs"), exist_ok=True)
    rows = [l.rstrip("\n").split("|", 1) for l in open(os.path.join(a.data, "metadata.csv"), encoding="utf-8") if "|" in l]
    kept, seconds, log = [], 0.0, []
    for fn, text in rows:
        path = os.path.join(a.data, "wavs", fn)
        info = sf.info(path)
        heard = mlx_whisper.transcribe(path, path_or_hf_repo=a.model, language=a.lang,
                                       condition_on_previous_text=False)["text"].strip()
        e = cer(text, heard)
        rate = len(norm(text)) / info.duration          # letters per second
        ok = e <= a.max_cer and 6 <= rate <= 22
        log.append("%s\t%.3f\t%.1f\t%s\t%s\t%s" % (fn, e, rate, "keep" if ok else "drop", text, heard))
        if ok:
            shutil.copy(path, os.path.join(a.out, "wavs", fn))
            kept.append("%s|%s" % (fn, text))
            seconds += info.duration
    with open(os.path.join(a.out, "metadata.csv"), "w", encoding="utf-8") as f:
        f.write("\n".join(kept) + "\n")
    with open(os.path.join(a.out, "verify.tsv"), "w", encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    print("%d of %d clips kept, %.1f min -> %s" % (len(kept), len(rows), seconds / 60, a.out))


if __name__ == "__main__":
    main()
