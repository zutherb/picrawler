"""Robot HAT buttons and LED, without hardware or MQTT.

HatNode is transport-agnostic like the body adapter and the arbiter: feed
messages to on_message(), call tick() with the raw button levels, and it
returns whether the LED should be lit; outgoing messages go through the
injected publish(suffix, payload, qos, retain).

Buttons are facts (sensor/hat/buttons, sensor/hat/event); what a press
does is decided elsewhere, e.g. an arbiter rule that stops on "usr == 1".
One exception needs no MQTT: a long press of the hotspot button calls
on_hotspot(), which asks picrawler-netwatch for the hotspot (it has to
work when the Wi-Fi is gone and nothing else reaches the robot).

Without a battery the HAT is unpowered and both button pins read low,
i.e. "pressed" (this powered the Pi off on every boot). While the body
reports no battery (state/battery present false) the buttons count as
released and sensor/hat/buttons carries "powered": false.
The LED shows the robot's state from the facts the node reads:

    pressed   a button is held                  solid
    offline   body offline or never heard of    fast blink
    battery   battery low or critical           double blink
    busy      a motion runs or the agent works  solid
    idle      all fine                          short blip every 2 s
"""
import time

BUTTONS_TOPIC = "sensor/hat/buttons"
EVENT_TOPIC = "sensor/hat/event"

# name -> (period s, [(on from, on until) as fractions of the period])
PATTERNS = {
    "pressed": (1.0, [(0.0, 1.0)]),
    "offline": (0.4, [(0.0, 0.5)]),
    "battery": (2.0, [(0.0, 0.05), (0.125, 0.175)]),
    "busy": (1.0, [(0.0, 1.0)]),
    "idle": (2.0, [(0.0, 0.04)]),
}


def lit(pattern, t):
    """Whether `pattern` has the LED on at time t (seconds, any origin)."""
    period, windows = PATTERNS[pattern]
    phase = (t % period) / period
    return any(start <= phase < end for start, end in windows)


class Button:
    """Debounced state of one button from polled raw levels."""

    def __init__(self, name, pressed_level=0, debounce_s=0.03, long_press_s=2.0):
        self.name = name
        self.pressed_level = pressed_level
        self.debounce_s = debounce_s
        self.long_press_s = long_press_s
        self.pressed = False
        self.since = None           # mono time of the last accepted change
        self._raw = None            # (pressed?, mono time it was first seen)
        self._long_sent = False

    def feed(self, level, now):
        """A raw level; returns a list of events ("press", "release", "long_press") with held time."""
        raw = level == self.pressed_level
        if self._raw is None or self._raw[0] != raw:
            self._raw = (raw, now)
        events = []
        if raw != self.pressed and now - self._raw[1] >= self.debounce_s:
            held = now - self.since if self.since is not None and self.pressed else None
            self.pressed, self.since = raw, now
            if raw:
                self._long_sent = False
                events.append(("press", None))
            else:
                events.append(("release", held))
        if self.pressed and not self._long_sent and now - self.since >= self.long_press_s:
            self._long_sent = True
            events.append(("long_press", now - self.since))
        return events


class HatNode:

    def __init__(self, publish, buttons, rate_hz=5.0, wall=time.time, mono=time.monotonic,
                 hotspot_button=None, on_hotspot=None):
        self.publish = publish              # fn(suffix, payload, qos, retain)
        self.buttons = buttons              # [Button]
        self.hotspot_button = hotspot_button
        self.on_hotspot = on_hotspot        # fn(), on a long press of hotspot_button
        self.period = 1.0 / rate_hz
        self._wall = wall
        self._mono = mono
        self.body_online = False
        self.motion_running = False
        self.agent_busy = False
        self.battery_level = None
        self.hat_powered = True             # until the body says the battery is gone
        self.pattern = "offline"
        self._last_state = None
        self._last_sent = None

    # --- incoming ---

    def on_message(self, suffix, payload, retain=False):
        if not isinstance(payload, dict):
            return
        if suffix == "status":
            self.body_online = payload.get("status") == "online"
        elif suffix == "state/motion":
            self.motion_running = payload.get("status") == "running"
        elif suffix == "state/battery":
            self.battery_level = payload.get("level") if payload.get("present", True) else None
            self.hat_powered = payload.get("present", True) is not False
        elif suffix == "agent/status":
            self.agent_busy = payload.get("status") == "online" and bool(payload.get("busy"))

    # --- periodic ---

    def choose_pattern(self):
        if any(b.pressed for b in self.buttons):
            return "pressed"
        if not self.body_online:
            return "offline"
        if self.battery_level in ("low", "critical"):
            return "battery"
        if self.motion_running or self.agent_busy:
            return "busy"
        return "idle"

    def tick(self, levels):
        """levels: {button name: raw level}. Returns True if the LED should be on."""
        now = self._mono()
        for button in self.buttons:
            if button.name not in levels:
                continue
            level = levels[button.name] if self.hat_powered else 1 - button.pressed_level   # released
            for event, held in button.feed(level, now):
                payload = {"button": button.name, "event": event, "ts": self._wall()}
                if held is not None:
                    payload["held_s"] = round(held, 2)
                self.publish(EVENT_TOPIC, payload, 1, False)
                if event == "long_press" and button.name == self.hotspot_button and self.on_hotspot:
                    self.on_hotspot()
        self.pattern = self.choose_pattern()
        state = {b.name: int(b.pressed) for b in self.buttons}
        if state != self._last_state or self._last_sent is None or now - self._last_sent >= self.period:
            # numbers, so arbiter rules can test them ("usr == 1")
            self.publish(BUTTONS_TOPIC, dict(state, led=self.pattern, powered=self.hat_powered, ts=self._wall()),
                         0, False)
            self._last_state, self._last_sent = state, now
        return lit(self.pattern, now)
