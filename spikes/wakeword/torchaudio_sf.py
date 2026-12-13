"""Shims for torch/torchaudio 2.10 under openwakeword 0.6.

torchaudio 2.9+ loads files only through torchcodec (not in the image) and
has no torchaudio.info any more; openwakeword 0.6 and torch-audiomentations
use both. Put soundfile-based ones back. Imported at interpreter start by
torchaudio_sf.pth (see Dockerfile), so every worker process has it."""
import types

import soundfile as sf
import torch
import torchaudio


def load(path, frame_offset=0, num_frames=-1, normalize=True, channels_first=True, **_):
    data, sr = sf.read(str(path), start=frame_offset, frames=num_frames, dtype="float32", always_2d=True)
    t = torch.from_numpy(data)
    return (t.T.contiguous() if channels_first else t), sr


def info(path, **_):
    i = sf.info(str(path))
    return types.SimpleNamespace(sample_rate=i.samplerate, num_frames=i.frames, num_channels=i.channels,
                                 bits_per_sample=16 if "16" in i.subtype else 0, encoding=i.subtype)


torchaudio.load = load
torchaudio.info = info

# torch 2.10 exports ONNX with dynamo by default; openwakeword asks for
# opset 13, which the classic TorchScript exporter writes as before
_export = torch.onnx.export


def export(*args, **kwargs):
    kwargs.setdefault("dynamo", False)
    return _export(*args, **kwargs)


torch.onnx.export = export
