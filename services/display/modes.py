"""What the display shows, from MQTT facts and the clock (no hardware, no broker).

Priority, highest first:

    power countdown / shutting down   power/state from services/power
    voice screen                      agent/status: listening or thinking
    mode title                        for TITLE_S after a switch
    the current mode                  screens.MODES, switched by a short press

A short press is a "release" in sensor/hat/event of the mode button held
less than SHORT_PRESS_S; a long hold is the power service's business and
never switches the mode.
"""
from .render import render, render_voice, voice_state
from .screens import (MODES, blank, next_mode, render_network, render_power, render_speech, render_temps,
                      render_title)

SHORT_PRESS_S = 1.0
TITLE_S = 1.0
POWER_STALE_S = 1.5     # a countdown without updates is over (power service gone)


class Display:

    def __init__(self, mode_button="rst", modes=MODES, web_url=None, thresholds=None, hotspot=None):
        self.mode_button = mode_button
        self.modes = tuple(m for m in modes if m in MODES) or MODES
        self.mode = self.modes[0]
        self.web_url = web_url
        self.hotspot = hotspot          # (ssid, psk) for the join QR code, or None
        self.thresholds = thresholds
        self.battery = None
        self.vision = {}
        self.agent = None
        self.heard = None
        self.reply = None
        self.power = None           # (payload, mono time)
        self._title_until = None

    def on_message(self, suffix, payload, now):
        """True if the picture should change at once."""
        if not isinstance(payload, dict):
            return False
        if suffix == "state/battery":
            self.battery = payload
        elif suffix == "sensor/vision/status":
            self.vision = payload if payload.get("status") == "online" else {}
        elif suffix == "agent/status":
            self.agent = payload
            return True
        elif suffix == "sensor/speech/text":
            self.heard, self.reply = payload.get("text"), None
            return self.mode == "voice"
        elif suffix == "agent/reply" and payload.get("source", "speech") == "speech":
            self.reply = payload.get("text")
            return self.mode == "voice"
        elif suffix == "power/state":
            self.power = (payload, now)
            return True
        elif suffix == "sensor/hat/event":
            if (payload.get("button") == self.mode_button and payload.get("event") == "release"
                    and (payload.get("held_s") or 0) < SHORT_PRESS_S):
                self.mode = next_mode(self.mode, self.modes)
                self._title_until = now + TITLE_S
                return True
        return False

    def power_state(self, now):
        if not self.power:
            return None
        payload, at = self.power
        state = payload.get("state")
        if state == "holding" and now - at > POWER_STALE_S:
            return None
        return payload if state in ("holding", "stopping", "poweroff") else None

    def screen(self, now):
        """Name of what frame() draws now (for tests and the frame rate)."""
        if self.power_state(now):
            return "power"
        if voice_state(self.agent):
            return "voice-anim"
        if self._title_until is not None and now < self._title_until:
            return "title"
        return self.mode

    def frame(self, now, read_info, shift=(0, 0), elapsed=0.0, voice_frame_s=0.4, page_every_s=3):
        """The image for this moment. read_info() is only called by the
        modes that show system values."""
        screen = self.screen(now)
        if screen == "power":
            p = self.power_state(now)
            return render_power(p["state"], p.get("remaining_s"), shift)
        if screen == "voice-anim":
            return render_voice(voice_state(self.agent), shift, step=int(elapsed / voice_frame_s))
        if screen == "title":
            return render_title(self.mode, shift)
        if screen == "off":
            return blank()
        if screen == "voice":
            return render_speech(self.heard, self.reply, shift)
        info = read_info()
        if screen == "network":
            return render_network(info, self.web_url, shift, hotspot=self.hotspot)
        if screen == "temps":
            if info.get("tpu_temp") is None:            # no Coral: the Hailo's, from the vision service
                info["tpu_temp"] = self.vision.get("tpu_temp")
            info["accelerator"] = self.vision.get("accelerator")
            return render_temps(info, shift, thresholds=self.thresholds, blink=int(elapsed) % 2 == 1)
        info["battery"] = self.battery
        return render(info, shift, page=int(elapsed // page_every_s), blink=int(elapsed) % 2 == 1,
                      thresholds=self.thresholds)

    def wait_s(self, now, interval):
        """How long until the next frame: fast while something animates."""
        return 0.2 if self.screen(now) in ("power", "voice-anim", "title") else interval
