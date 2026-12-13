#!/usr/bin/env python3
"""Transcribe long recordings of one speaker with Whisper (MLX, on a Mac),
keeping segment and word times, as input for prepare.py.

    .venv-voice/bin/python transcribe.py --lang de work/raw/G7CmsYNKP4A.wav ...
Writes <wav>.whisper.json next to each file.
"""
import argparse
import json

import mlx_whisper


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("wavs", nargs="+")
    p.add_argument("--lang", required=True)
    p.add_argument("--model", default="mlx-community/whisper-large-v3-mlx")
    a = p.parse_args()
    for wav in a.wavs:
        r = mlx_whisper.transcribe(wav, path_or_hf_repo=a.model, language=a.lang, word_timestamps=True,
                                   condition_on_previous_text=False)
        with open(wav + ".whisper.json", "w", encoding="utf-8") as f:
            json.dump(r, f, ensure_ascii=False)
        print(wav, len(r["segments"]), "segments", flush=True)


if __name__ == "__main__":
    main()
