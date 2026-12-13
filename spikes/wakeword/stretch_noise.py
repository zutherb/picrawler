#!/usr/bin/env python3
"""Stretch a short noise recording (e.g. 10 s of walking servos) into many
background clips for openWakeWord's augmentation.

Each clip is built from random 0.5-3 s pieces of the source, every piece
played 0.85-1.2x as fast (servo whine moves with it), with its own gain
and a short crossfade, sometimes time-reversed. So the model hears the
servos in many variants, not one 10 s loop it can learn by heart.

    python stretch_noise.py servo.wav out_dir --clips 200 --seconds 10

The source must be mono 16 kHz WAV (ffmpeg -i video.mov -vn -ac 1 -ar 16000 servo.wav).
"""
import argparse
import os
import wave

import numpy as np

RATE = 16000


def read(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == RATE and w.getnchannels() == 1, path
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)


def write(path, a):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.clip(a, -32768, 32767).astype(np.int16).tobytes())


def piece(src, rng):
    n = int(rng.uniform(0.5, 3.0) * RATE)
    start = rng.integers(0, max(1, len(src) - n))
    p = src[start:start + n]
    speed = rng.uniform(0.85, 1.2)                 # resample: pitch and tempo together
    idx = np.arange(0, len(p) - 1, speed)
    p = np.interp(idx, np.arange(len(p)), p)
    if rng.random() < 0.2:
        p = p[::-1]
    return p * 10 ** (rng.uniform(-6, 4) / 20)


def clip(src, seconds, rng, fade=int(0.05 * RATE)):
    out = np.zeros(0, np.float32)
    ramp = np.linspace(0, 1, fade, dtype=np.float32)
    while len(out) < seconds * RATE:
        p = piece(src, rng).astype(np.float32)
        if len(out) >= fade and len(p) > 2 * fade:
            out[-fade:] = out[-fade:] * ramp[::-1] + p[:fade] * ramp
            p = p[fade:]
        out = np.concatenate([out, p])
    out = out[:seconds * RATE]
    return out / max(1.0, np.abs(out).max() / 30000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source")
    ap.add_argument("out")
    ap.add_argument("--clips", type=int, default=200)
    ap.add_argument("--seconds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    src = read(args.source)
    src -= src.mean()
    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.source))[0]
    for i in range(args.clips):
        write(os.path.join(args.out, "%s-%04d.wav" % (name, i)), clip(src, args.seconds, rng))
    print("%d clips of %d s in %s" % (args.clips, args.seconds, args.out))


if __name__ == "__main__":
    main()
