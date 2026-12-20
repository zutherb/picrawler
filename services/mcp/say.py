"""The say tool: an MCP client lets the robot speak a text (voice/say).

Not one of the agent's tools, and only for clients with `say = true`. It has
its own topic: agent/reply stays the agent's voice.
"""
from services.web.auth import RateLimiter

SAY_TOPIC = "voice/say"
SAYS_PER_MINUTE = 6                        # all clients together: there is one speaker


class Say:

    def __init__(self, publish, limiter=None):
        self._publish = publish
        self._limiter = limiter or RateLimiter(limit=SAYS_PER_MINUTE, window_s=60.0)
        self.voice_online = False

    def on_message(self, suffix, payload, retain=False):
        if suffix == "voice/status" and isinstance(payload, dict):
            self.voice_online = payload.get("status") == "online"

    def say(self, text):
        text = " ".join(text.split())      # line breaks would split it into several utterances
        if not text:
            return "Failed: the text is empty."
        if not self.voice_online:
            return "Failed: the voice service is offline."
        if not self._limiter.allow("say"):
            return "Failed: too many announcements, wait a minute."
        self._publish(SAY_TOPIC, {"text": text}, 1, False)
        return "Sent to the robot's voice."
