"""Power button: hold a Robot HAT button to sit down and power off.

PowerNode is transport-agnostic like the arbiter: feed messages to
on_message(), call tick() regularly, outgoing messages go through the
injected publish(suffix, payload, qos, retain), the power-off through the
injected poweroff().

It watches the button state the HAT sensor publishes (sensor/hat/buttons,
at its rate and on every change), so it never acts on a single message:

    idle ──press──▶ holding ──held hold_s──▶ stopping ──sit_s──▶ poweroff
                       └──release or stale──▶ idle

While holding it publishes power/state {"state": "holding", "remaining_s"}
for the display's countdown; on reaching hold_s it sends cmd/stop with
sit=True (the body sits down, a stop is never rejected) and powers off
sit_s later. Stale button state (the HAT sensor went quiet while the button
was held) cancels: the robot never powers off on old information.

A press only counts after the button has been seen released once since
the service started: a pin that reads "pressed" from boot on (stuck,
floating, or held while switching on) must not power the Pi off again
right after every boot.
"""
import os
import time

BUTTONS_TOPIC = "sensor/hat/buttons"
STATE_TOPIC = "power/state"
STOP_TOPIC = "cmd/stop"
STALE_S = 1.0           # the HAT sensor publishes at 5 Hz


class PowerNode:

    def __init__(self, publish, poweroff, button="rst", hold_s=3.0, sit_s=3.0, mono=time.monotonic,
                 wall=time.time):
        self.publish = publish              # fn(suffix, payload, qos, retain)
        self.poweroff = poweroff            # fn(), powers the Pi off
        self.button = button
        self.hold_s = hold_s
        self.sit_s = sit_s
        self._mono = mono
        self._wall = wall
        self.state = "idle"
        self._since = None                  # mono time the state began
        self._heard = None                  # mono time of the last button state
        self._pressed = False
        self._armed = False                 # seen released since start
        self._warned = False
        self._last_sent = None

    # --- incoming ---

    def on_message(self, suffix, payload, retain=False):
        if suffix != BUTTONS_TOPIC or retain or not isinstance(payload, dict):
            return
        self._heard = self._mono()
        self._pressed = payload.get(self.button) == 1
        if not self._pressed:
            self._armed = True
        elif not self._armed and not self._warned:
            self._warned = True
            print("power: %s reads pressed since start, ignored until it is released" % self.button, flush=True)

    # --- periodic ---

    def tick(self):
        now = self._mono()
        fresh = self._heard is not None and now - self._heard <= STALE_S
        if self.state == "idle":
            if self._pressed and fresh and self._armed:
                self._enter("holding", now)
        elif self.state == "holding":
            if not (self._pressed and fresh):
                self._enter("idle", now)
            elif now - self._since >= self.hold_s:
                self.publish(STOP_TOPIC, {"id": os.urandom(8).hex(), "sit": True, "reason": "button:poweroff",
                                          "ts": self._wall()}, 1, False)
                self._enter("stopping", now)
        elif self.state == "stopping":
            if now - self._since >= self.sit_s:
                self._enter("poweroff", now)
                self.poweroff()
        self._send(now)

    def remaining_s(self, now=None):
        if self.state != "holding":
            return None
        return max(0.0, self.hold_s - ((now if now is not None else self._mono()) - self._since))

    def _enter(self, state, now):
        self.state, self._since = state, now
        self._last_sent = None              # publish the change at once

    def _send(self, now):
        # holding: every tick for a smooth countdown; otherwise on change
        if self._last_sent is not None and self.state != "holding":
            return
        payload = {"state": self.state, "ts": self._wall()}
        if self.state == "holding":
            payload["remaining_s"] = round(self.remaining_s(now), 1)
        self.publish(STATE_TOPIC, payload, 0, self.state != "holding")
        self._last_sent = now
