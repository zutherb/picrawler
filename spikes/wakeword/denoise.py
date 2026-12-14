"""Streaming spectral subtraction against steady noise (walking servos).

No noise profile is needed: every frequency bin follows its own noise
floor, which drops at once to a quieter frame and climbs only slowly
(rise_db_s), so a word of half a second barely lifts it. The gain per
bin is a power subtraction with over-subtraction `beta`, floored at
`floor_db` so speech is never cut to silence, and smoothed over time
against "musical noise". Causal, one hop (16 ms) of delay; numpy only,
so it runs in the speech sensor on the Pi.
"""
import numpy as np

RATE = 16000


class Denoiser:
    def __init__(self, frame=512, hop=256, beta=2.0, floor_db=-15.0, rise_db_s=3.0,
                 smooth=0.7, release=0.5):
        assert frame == 2 * hop
        self.frame, self.hop = frame, hop
        self.window = np.sqrt(np.hanning(frame + 1)[:frame])   # sqrt-Hann both ways: sums to 1 at 50 %
        self.beta, self.floor = beta, 10 ** (floor_db / 20)
        self.rise = 10 ** (rise_db_s / 10 * hop / RATE)
        self.smooth, self.release = smooth, release
        self.reset()

    def reset(self):
        self.inbuf = np.zeros(self.frame, np.float32)
        self.outbuf = np.zeros(self.frame, np.float32)
        self.pending = np.zeros(0, np.float32)
        self.power = None
        self.noise = None
        self.gain = None

    def _frame(self, x):
        spec = np.fft.rfft(x * self.window)
        p = spec.real ** 2 + spec.imag ** 2
        if self.power is None:
            self.power, self.noise, self.gain = p, p.copy(), np.ones_like(p)
        self.power = self.smooth * self.power + (1 - self.smooth) * p
        self.noise = np.minimum(self.noise * self.rise, self.power)
        g = np.sqrt(np.maximum(1 - self.beta * self.noise / np.maximum(p, 1e-9), self.floor ** 2))
        # open at once for speech, close slowly: fewer isolated bins flickering
        self.gain = np.maximum(g, self.release * self.gain)
        return np.fft.irfft(spec * self.gain, self.frame) * self.window

    def process(self, samples):
        """int16 or float samples in, float32 out, len(out) is a multiple of hop."""
        x = np.concatenate([self.pending, np.asarray(samples, np.float32)])
        out = []
        n = (len(x) // self.hop) * self.hop
        for i in range(0, n, self.hop):
            self.inbuf = np.concatenate([self.inbuf[self.hop:], x[i:i + self.hop]])
            self.outbuf += self._frame(self.inbuf)
            out.append(self.outbuf[:self.hop].copy())
            self.outbuf = np.concatenate([self.outbuf[self.hop:], np.zeros(self.hop, np.float32)])
        self.pending = x[n:]
        return np.concatenate(out) if out else np.zeros(0, np.float32)


def denoise(pcm, **kw):
    """Whole int16 clip -> int16 clip of the same length (delay removed)."""
    a = np.frombuffer(pcm, np.int16) if isinstance(pcm, bytes) else np.asarray(pcm)
    d = Denoiser(**kw)
    y = d.process(np.concatenate([a, np.zeros(2 * d.frame, np.int16)]).astype(np.float32))
    y = y[d.frame - d.hop:][:len(a)]
    return np.clip(y, -32768, 32767).astype(np.int16)
