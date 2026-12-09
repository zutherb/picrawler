"""Read a gamepad via evdev and turn it into normalized state.

Kept separate from __main__ so the normalization is testable without evdev.
"""
import time

# Pads whose D-pad never reaches evdev. The SteelSeries Nimbus reports it as
# four pressure bytes (HID usages D-pad Up/Right/Down/Left); hid-generic maps
# them to ABS_HAT0X/Y but never sends events and leaves HAT0Y stuck at -1.
# For these the D-pad is read from the raw HID report (hidraw) instead.
# (vendor, product) -> report length and byte offset per direction
RAW_DPAD = {
    (0x0111, 0x1420): {"length": 17, "up": 0, "right": 1, "down": 2, "left": 3},
}
DPAD_PRESSED = 48         # of 255: a light touch on a pressure byte is not a press

# Pads without a kernel driver get HID button n as the n-th code from
# BTN_GAMEPAD (304), a legacy order with BTN_C/BTN_Z. Names by position for
# these, so BTN_WEST is the left face button on every pad.
# (vendor, product) -> {evdev code: name}
BUTTON_NAMES = {
    (0x0111, 0x1420): {306: "BTN_WEST", 307: "BTN_NORTH", 308: "BTN_TL", 309: "BTN_TR",
                       310: "BTN_TL2", 311: "BTN_TR2", 172: "BTN_MODE"},
}


# (vendor, product) -> axes (x, y, rx, ry) that report up/left as positive.
# SteelSeries Nimbus: pushing the left stick forward walked backward.
INVERTED_AXES = {
    (0x0111, 0x1420): {"y"},
}


def inverted_axes(vendor, product, cfg):
    """Axes to flip: the table above, overridden by invert_<axis> = true/false in the config."""
    axes = set(INVERTED_AXES.get((vendor, product), ()))
    for name in ("x", "y", "rx", "ry"):
        if "invert_" + name in cfg:
            (axes.add if cfg["invert_" + name] else axes.discard)(name)
    return axes


def normalize(value, lo, hi, deadzone):
    """Map a raw axis value to -1..1 with a dead zone around the center."""
    if hi <= lo:
        return 0.0
    v = (2.0 * (value - lo) / (hi - lo)) - 1.0
    v = max(-1.0, min(1.0, v))
    if abs(v) < deadzone:
        return 0.0
    # rescale so the output starts at 0 right outside the dead zone
    return round((abs(v) - deadzone) / (1.0 - deadzone) * (1 if v > 0 else -1), 3)


def dpad_from_report(report, layout, pressed=DPAD_PRESSED):
    """(x, y) in -1/0/1 from a raw HID report, or None if it is not one."""
    if len(report) < layout["length"]:
        return None

    def on(direction):
        return 1 if report[layout[direction]] >= pressed else 0

    return on("right") - on("left"), on("down") - on("up")


def sign(value):
    return (value > 0) - (value < 0)


class PadState:
    """Accumulates evdev events into {x, y, rx, ry, dpad, buttons}.

    x/y is what drives the robot: the left stick, or the D-pad while the
    stick is centered. rx/ry (right stick) and dpad are passed on as facts.
    Up is negative everywhere, as in evdev.
    """

    def __init__(self, axis_x, axis_y, deadzone=0.15, axis_rx=None, axis_ry=None, hat_x=None, hat_y=None,
                 invert=()):
        self.invert = set(invert)   # axis names whose sign is flipped (see INVERTED_AXES)
        self.axis_x = axis_x
        self.axis_y = axis_y
        self.axis_rx = axis_rx
        self.axis_ry = axis_ry
        self.hat_x = hat_x
        self.hat_y = hat_y
        self.deadzone = deadzone
        self.ranges = {}            # axis code -> (min, max)
        self.x = self.y = self.rx = self.ry = 0.0
        self.dpad = (0, 0)
        self.buttons = set()

    def set_range(self, code, lo, hi):
        self.ranges[code] = (lo, hi)

    def on_axis(self, code, value):
        if code is None:
            return False
        if code in (self.hat_x, self.hat_y):
            # only events count: the start value of a HAT axis can be stale
            dx, dy = self.dpad
            return self.set_dpad(sign(value) if code == self.hat_x else dx,
                                 sign(value) if code == self.hat_y else dy)
        if code not in self.ranges:
            return False
        v = normalize(value, *self.ranges[code], self.deadzone)
        for name, axis in (("x", self.axis_x), ("y", self.axis_y), ("rx", self.axis_rx), ("ry", self.axis_ry)):
            if code == axis:
                if name in self.invert and v:
                    v = -v
                changed = v != getattr(self, name)
                setattr(self, name, v)
                return changed
        return False

    def set_dpad(self, x, y):
        changed = (x, y) != self.dpad
        self.dpad = (x, y)
        return changed

    def on_button(self, name, pressed):
        before = set(self.buttons)
        if pressed:
            self.buttons.add(name)
        else:
            self.buttons.discard(name)
        return before != self.buttons

    def payload(self):
        x, y = self.x, self.y
        if x == 0.0 and y == 0.0:
            x, y = float(self.dpad[0]), float(self.dpad[1])
        return {"x": x, "y": y, "rx": self.rx, "ry": self.ry, "dpad": list(self.dpad),
                "buttons": sorted(self.buttons), "ts": time.time()}


class FakePad:
    """Walks in a square and presses a button now and then (for --fake)."""

    name = "Fake gamepad"

    def __init__(self):
        self._t0 = time.monotonic()

    def read(self):
        t = (time.monotonic() - self._t0) % 16
        state = {"x": 0.0, "y": 0.0, "rx": 0.0, "ry": 0.0, "dpad": [0, 0], "buttons": []}
        if t < 4:
            state["y"] = -1.0
        elif t < 6:
            state["x"] = 1.0
        elif 8 < t < 9:
            state["dpad"] = [-1, 0]
            state["x"] = -1.0
        elif 10 < t < 10.3:
            state["buttons"] = ["BTN_NORTH"]
        return state
