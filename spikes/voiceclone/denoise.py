#!/usr/bin/env python3
"""Denoise a Piper training set with DeepFilterNet (48 kHz inside), write
22050 Hz mono WAVs with the same names and copy metadata.csv.

    .venv-df/bin/python denoise.py work/de-clean work/de-final
"""
import os
import shutil
import sys

import soundfile as sf
import torch
import torchaudio
from df.enhance import enhance, init_df


def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(os.path.join(dst, "wavs"), exist_ok=True)
    model, state, _ = init_df()
    names = sorted(os.listdir(os.path.join(src, "wavs")))
    for name in names:
        data, sr = sf.read(os.path.join(src, "wavs", name), dtype="float32", always_2d=True)
        wav = torch.from_numpy(data.T.copy())[:1]
        x = torchaudio.functional.resample(wav, sr, state.sr())
        y = enhance(model, state, x)
        y = torchaudio.functional.resample(y, state.sr(), 22050)
        y = y / y.abs().max().clamp(min=1e-6) * 0.9
        sf.write(os.path.join(dst, "wavs", name), y[0].numpy(), 22050, subtype="PCM_16")
    shutil.copy(os.path.join(src, "metadata.csv"), os.path.join(dst, "metadata.csv"))
    print("%d clips -> %s" % (len(names), dst))


if __name__ == "__main__":
    main()
