"""Whether a sensor's hardware is there, as the retained status of its service."""


class Absent(Exception):
    """The hardware is not there (yet); the text is the reason."""


class Presence:
    """Publishes the status when it changes, and again after every (re)connect: the broker
    published our last will in the meantime."""

    def __init__(self, bus):
        self.bus = bus
        self.current = ("online", {})
        bus.on_connect = self.announce

    def announce(self):
        status, extra = self.current
        self.bus.publish_status(status, **extra)

    def set(self, status, **extra):
        """True if that is news."""
        if status == self.current[0]:
            return False
        self.current = (status, extra)
        self.announce()
        return True
