"""Single key presses from a terminal (works over SSH), for `picrawler drive`."""
import os
import select
import sys
import termios
import tty

ESCAPES = {"[A": "up", "[B": "down", "[C": "right", "[D": "left"}


class RawKeys:
    """Context manager: cbreak mode, read_key(timeout) -> name or None."""

    def __init__(self, stream=None):
        self.stream = stream or sys.stdin
        self.fd = self.stream.fileno()
        self._saved = None

    def __enter__(self):
        self._saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self._saved)

    def _ready(self, timeout):
        return bool(select.select([self.fd], [], [], timeout)[0])

    def read_key(self, timeout):
        if not self._ready(timeout):
            return None
        ch = os.read(self.fd, 1).decode("utf-8", "replace")
        if ch == "\x1b":
            seq = ""
            while len(seq) < 2 and self._ready(0.02):
                seq += os.read(self.fd, 1).decode("utf-8", "replace")
            return ESCAPES.get(seq, "esc")
        if ch == "\x03":
            return "ctrl-c"
        return ch
