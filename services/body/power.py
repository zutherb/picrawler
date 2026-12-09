"""Supply watch: the Pi's own under-voltage and throttling flags.

A weak 5 V supply (battery sagging under servo load, the HAT's regulator
at its limit) shows up here before the Pi resets. The body reads
`vcgencmd get_throttled` every few seconds and reports edges, not levels:

    state/power  (retained) {"under_voltage", "throttled", "under_voltage_since_boot",
                             "throttled_since_boot", "events", "ts"}
    event/power  {"message", "ts"} when under-voltage starts or ends, or was
                 already seen since boot when the body starts

Messages are rate-limited, so a flickering flag cannot flood the event log.
"""
import subprocess

from services.common.metrics import parse_throttled


class PowerWatch:
    """feed(flags, now) -> (state or None, [event messages])."""

    def __init__(self, repeat_s=60.0):
        self.repeat_s = repeat_s
        self.last = None              # previous flags
        self.events = 0               # under-voltage starts seen by this process
        self._last_event = None       # mono time of the last message

    def feed(self, flags, now):
        if flags is None:
            return None, []
        messages = []
        first = self.last is None
        before = self.last or {}
        self.last = flags
        if first and flags["under_voltage_since_boot"] and not flags["under_voltage"]:
            messages.append("under-voltage happened since boot (supply dipped below 4.63 V)")
        if flags["under_voltage"] and not before.get("under_voltage"):
            self.events += 1
            if self._last_event is None or now - self._last_event >= self.repeat_s:
                count = " (%d times so far)" % self.events if self.events > 1 else ""
                messages.append("under-voltage: supply below 4.63 V%s" % count)
        elif before.get("under_voltage") and not flags["under_voltage"]:
            if self._last_event is None or now - self._last_event >= self.repeat_s:
                messages.append("supply back above 4.63 V")
        if flags["throttled"] and not before.get("throttled"):
            if self._last_event is None or now - self._last_event >= self.repeat_s:
                messages.append("CPU throttled (heat or supply)")
        if messages:
            self._last_event = now
        changed = first or any(flags[k] != before.get(k) for k in ("under_voltage", "throttled",
                                                                    "under_voltage_since_boot",
                                                                    "throttled_since_boot"))
        state = None
        if changed:
            state = {k: flags[k] for k in ("under_voltage", "throttled", "under_voltage_since_boot",
                                           "throttled_since_boot")}
            state["events"] = self.events
        return state, messages


class Vcgencmd:
    def read(self):
        try:
            out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=3).stdout
        except (OSError, subprocess.SubprocessError):
            return None
        return parse_throttled(out)


class FakeSupply:
    """Fine supply for --fake runs."""

    def read(self):
        return parse_throttled("throttled=0x0")
