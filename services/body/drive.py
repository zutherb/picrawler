"""The open-ended walk (cmd/drive) of manual control or a policy above the gait: its latest speed and turn rate."""
import time

DRIVE = "drive"                           # cmd/drive as an executor action
# Senders ask for at most -0.5 backward, what gait v8 was trained for. With v9 that is a stroke so short that the feet
# only drag (0.9 cm/s in MuJoCo, unstick failed); at -1 it walks 3.4.
BACKWARD = 2.0
DRIVE_STALE_S = 0.5         # updates come every 0.2 s; two may get lost
# action name -> (vx, wz) at full speed
MOVES = {"forward": (1.0, 0.0), "backward": (-0.5, 0.0), "turn left": (0.0, 1.0), "turn right": (0.0, -1.0)}


def gait_vx(vx):
    """What a sender asks for -> the gait's command."""
    return max(-1.0, vx * BACKWARD) if vx < 0 else vx


def magnitude(speed):
    """cmd/action speed (0-100) -> command scale: 50 walks at 0.75, 75 and up at full speed."""
    return min(1.0, max(0.3, 0.25 + speed / 100.0))


class Drive:
    """Latest speed and turn rate of cmd/drive; set by the MQTT thread, read by the executor's."""

    def __init__(self, mono=time.monotonic):
        self._mono = mono
        self._now = (0.0, 0.0, None)
        self.walked = (0.0, 0.0)                    # after the slowdown before an obstacle

    def set(self, vx, wz):
        self._now = (gait_vx(vx), wz, self._mono())

    def finish(self):
        """The sender is done: into the stance now, not after DRIVE_STALE_S."""
        self._now = (0.0, 0.0, None)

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
