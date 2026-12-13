#!/usr/bin/env python3
"""Background noise and real German speech for openWakeWord training.

- AudioSet parquet shards -> <bg>/audioset/*.wav (16 kHz mono, background
  mixed under every clip by openwakeword's augmentation)
- Multilingual LibriSpeech German (test/dev parquet) -> 3 s pieces of real
  speech as extra negatives in <out>/negative_{train,test}/mls-*.wav
  (dev -> train, test -> test; transcripts with "robot" are left out)

    python3 prep_data.py --data data --out work/roboter
"""
import argparse
import glob
import io
import os

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly


def decode(blob):
    audio, rate = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != 16000:
        audio = resample_poly(audio, 16000, rate)
    return audio


def write(path, audio):
    sf.write(path, np.clip(audio * 32767, -32768, 32767).astype(np.int16), 16000, subtype="PCM_16")


def audioset(data, bg):
    os.makedirs(bg, exist_ok=True)
    n = 0
    for shard in sorted(glob.glob(os.path.join(data, "audioset", "*.parquet"))):
        table = pq.read_table(shard, columns=["audio"])
        for i, item in enumerate(table.column("audio").to_pylist()):
            try:
                write(os.path.join(bg, "%s-%05d.wav" % (os.path.basename(shard)[:-8], i)), decode(item["bytes"]))
                n += 1
            except Exception as e:
                print("skip", i, e)
    print("audioset: %d clips" % n)


def mls(data, out, max_pieces):
    for split, dest in (("dev", "negative_train"), ("test", "negative_test")):
        n = 0
        for shard in sorted(glob.glob(os.path.join(data, "mls", split + "-*.parquet"))):
            table = pq.read_table(shard, columns=["audio", "transcript"])
            for i, (item, text) in enumerate(zip(table.column("audio").to_pylist(),
                                                 table.column("transcript").to_pylist())):
                if "robot" in text.lower():
                    continue
                audio = decode(item["bytes"])
                for k in range(0, len(audio) - 48000, 48000):
                    write(os.path.join(out, dest, "mls-%05d-%02d.wav" % (i, k // 48000)), audio[k:k + 48000])
                    n += 1
                if n >= max_pieces[split]:
                    break
        print("mls %s: %d pieces -> %s" % (split, n, dest))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bg", help="default: <data>/bg/audioset")
    p.add_argument("--mls-train", type=int, default=10000)
    p.add_argument("--mls-test", type=int, default=1000)
    args = p.parse_args()
    for d in ("negative_train", "negative_test"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    audioset(args.data, args.bg or os.path.join(args.data, "bg", "audioset"))
    mls(args.data, args.out, {"dev": args.mls_train, "test": args.mls_test})


if __name__ == "__main__":
    main()
