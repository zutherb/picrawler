"""Place descriptor of one frame, for recognizing places (services/mapper/places.py).

The frame becomes a small grey thumbnail (block means), local contrast
replaces brightness (each pixel minus its neighbourhood mean), and the
result is normalized and scaled to int8. Coarse on purpose: a slightly
different pose still matches, lighting matters less, and nothing in 32 x 24
grey values is recognizable as a person. Needs numpy.
"""
import numpy as np

WIDTH, HEIGHT = 32, 24


def descriptor(rgb, width=WIDTH, height=HEIGHT):
    """List of width*height ints in -127..127 (all zero for a flat frame)."""
    grey = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    h, w = grey.shape
    bh, bw = h // height, w // width
    thumb = grey[:bh * height, :bw * width].reshape(height, bh, width, bw).mean(axis=(1, 3))
    p1 = np.pad(thumb, 1, mode="edge")      # a little blur: a slightly different pose still matches
    thumb = sum(p1[r:r + height, c:c + width] for r in range(3) for c in range(3)) / 9.0
    padded = np.pad(thumb, 2, mode="edge")
    local = sum(padded[r:r + height, c:c + width] for r in range(5) for c in range(5)) / 25.0
    detail = thumb - local
    detail -= detail.mean()
    norm = float(np.sqrt((detail ** 2).sum()))
    if norm < 1e-6:
        return [0] * (width * height)
    return np.clip(np.round(detail / norm * 127.0 * np.sqrt(detail.size) / 4.0), -127, 127).astype(int).ravel().tolist()
