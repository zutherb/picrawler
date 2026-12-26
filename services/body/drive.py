"""The open-ended walk of a policy above the gait (cmd/drive): its latest speed and turn rate."""
import time

DRIVE = "drive"                           # cmd/drive as an executor action
DRIVE_STALE_S = 0.5         # updates come every 0.2 s; two may get lost


class Drive:
    """Latest speed and turn rate of cmd/drive; set by the MQTT thread, read by the executor's."""

    def __init__(self, mono=time.monotonic):
        self._mono = mono
        self._now = (0.0, 0.0, None)
        self.walked = (0.0, 0.0)                    # after the slowdown before an obstacle

    def set(self, vx, wz):
        self._now = (vx, wz, self._mono())

    @property
    def command(self):
        return self._now[:2]

    def no_forward(self):
        """Something is close ahead: only turning and walking back until the next update."""
        vx, wz, at = self._now
        self._now = (min(vx, 0.0), wz, at)

    def commands(self):
        """(vx, wz) for every control step, until the updates stop."""
        while True:
            vx, wz, at = self._now
            if at is None or self._mono() - at > DRIVE_STALE_S:
                return
            yield vx, wz
