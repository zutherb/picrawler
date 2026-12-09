"""How far the floor moved between two camera frames: odometry like an optical mouse.

A patch of floor in front of the crawler is resampled into a top view
(1 cm per cell, `size_cm` square, starting `gap_cm` beyond the nearest
visible floor), so perspective is gone and a shift in cells is a shift in
cm. Phase correlation between the last two patches gives that shift.
The crawler moved by the opposite: floor coming closer = walking forward.

Needs texture: on a plain floor the correlation peak is weak and
`quality` low; the mapper ignores such frames. The head bobs while
walking, which shows up as noise along the forward axis.
"""
import numpy as np

MIN_QUALITY = 0.15            # peak height over the correlation's spread below this: not trusted


class FloorPatch:
    """Top-view sampling grid for one camera geometry (built once, then pure indexing)."""

    def __init__(self, geometry, size_cm=30, gap_cm=1.0):
        near = geometry.nearest_floor_cm() or 20.0
        rights = np.arange(size_cm) - size_cm / 2.0 + 0.5
        aheads = near + gap_cm + np.arange(size_cm)[::-1] + 0.5     # row 0 = farthest
        us = np.zeros((size_cm, size_cm))
        vs = np.zeros((size_cm, size_cm))
        valid = np.ones((size_cm, size_cm), bool)
        for r, ahead in enumerate(aheads):
            for c, right in enumerate(rights):
                p = geometry.pixel(right, ahead)
                if p is None:
                    valid[r, c] = False
                    continue
                us[r, c], vs[r, c] = p
        self.u = np.clip(np.round(us).astype(int), 0, geometry.width - 1)
        self.v = np.clip(np.round(vs).astype(int), 0, geometry.height - 1)
        valid &= (us >= 0) & (us < geometry.width) & (vs >= 0) & (vs < geometry.height)
        self.valid = valid
        self.window = np.outer(np.hanning(size_cm), np.hanning(size_cm))

    def sample(self, rgb):
        gray = rgb[self.v, self.u].astype(np.float32).mean(axis=-1)
        gray[~self.valid] = gray[self.valid].mean() if self.valid.any() else 0.0
        gray -= gray.mean()
        return gray * self.window


def phase_shift(a, b):
    """(rows, cols, quality): b looks like a moved by (rows, cols) cells."""
    fa, fb = np.fft.fft2(a), np.fft.fft2(b)
    cross = fb * np.conj(fa)
    cross /= np.abs(cross) + 1e-9
    corr = np.real(np.fft.ifft2(cross))
    n_r, n_c = corr.shape
    r, c = np.unravel_index(int(np.argmax(corr)), corr.shape)
    peak = corr[r, c]
    quality = float((peak - corr.mean()) / (corr.std() * np.sqrt(corr.size) + 1e-9))

    def refine(m1, m0, p1):          # parabola through three neighbors
        d = m1 - 2 * m0 + p1
        return 0.0 if abs(d) < 1e-12 else 0.5 * (m1 - p1) / d

    dr = refine(corr[(r - 1) % n_r, c], peak, corr[(r + 1) % n_r, c])
    dc = refine(corr[r, (c - 1) % n_c], peak, corr[r, (c + 1) % n_c])
    rows = r + dr if r <= n_r // 2 else r + dr - n_r
    cols = c + dc if c <= n_c // 2 else c + dc - n_c
    return float(rows), float(cols), quality


class FloorFlow:
    """feed(rgb, geometry, now) -> {"ahead_cm", "right_cm", "quality", "dt_s"} or None."""

    def __init__(self, size_cm=30, max_gap_s=0.6):
        self.size_cm = size_cm
        self.max_gap_s = max_gap_s
        self._patch = None
        self._key = None
        self._last = None             # (patch, time)

    def feed(self, rgb, geometry, now):
        key = (geometry.width, geometry.height)
        if self._patch is None or key != self._key:
            self._patch, self._key, self._last = FloorPatch(geometry, self.size_cm), key, None
        patch = self._patch.sample(rgb)
        last, self._last = self._last, (patch, now)
        if last is None or now - last[1] > self.max_gap_s:
            return None
        rows, cols, quality = phase_shift(last[0], patch)
        # rows grow toward the crawler: floor content moving down the patch = crawler moving ahead
        return {"ahead_cm": round(rows, 2), "right_cm": round(-cols, 2), "quality": round(quality, 3),
                "dt_s": round(now - last[1], 3)}
