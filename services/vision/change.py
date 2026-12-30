"""Does anything move in the picture? Cheap enough for the CPU while the networks rest.

The frame is averaged down to blocks and compared with a slowly following
background, so somebody walking slowly adds up too. Each row's median change
is taken out first: that is a lamp, the exposure or the bands of flickering
light, not something moving. Blocks that woke the networks for nothing (a
television, a tree in the window) need a bigger change for a few minutes.

Only useful while the camera stands still; needs numpy.
"""
import numpy as np

BLOCKS = 32                   # per side; a person 5 m away still covers a few
STEP = 2                      # every 2nd pixel is enough, the average removes the noise
MIN_CHANGE = 6.0              # gray levels of 255
MIN_BLOCKS = 2
FOLLOW = 0.2                  # share of the new frame in the background, per look
FALSE_ALARM_MARGIN = 1.5
FORGET = 0.9995               # per look: half gone after about 5 minutes at 5 Hz


def blocks(rgb):
    """BLOCKS x BLOCKS mean gray levels."""
    gray = rgb[::STEP, ::STEP].astype(np.float32).mean(axis=-1)
    h, w = gray.shape[0] // BLOCKS, gray.shape[1] // BLOCKS
    return gray[:h * BLOCKS, :w * BLOCKS].reshape(BLOCKS, h, BLOCKS, w).mean(axis=(1, 3))


class SceneChange:
    def __init__(self):
        self._background = None
        self._alarm = None
        self._ignored = np.zeros((BLOCKS, BLOCKS), np.float32)

    def restart(self, for_nothing=False):
        """The networks were awake: the old background is worthless. for_nothing: they found nobody."""
        if for_nothing and self._alarm is not None:
            self._ignored = np.maximum(self._ignored, self._alarm * FALSE_ALARM_MARGIN)
        self._background = self._alarm = None

    def moved(self, rgb):
        """True if something moved since the last looks. The first look only learns the background."""
        now = blocks(rgb)
        if self._background is None:
            self._background = now
            return False
        diff = now - self._background
        diff = np.abs(diff - np.median(diff, axis=1, keepdims=True))
        self._background += FOLLOW * (now - self._background)
        changed = diff > np.maximum(MIN_CHANGE, self._ignored)
        self._ignored *= FORGET
        if changed.sum() < MIN_BLOCKS:
            return False
        self._alarm = np.where(changed, diff, 0.0)
        return True
