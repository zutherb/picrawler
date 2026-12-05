#!/usr/bin/env python3
"""Spike M-A1b: the real agent service on the robot, end to end over MQTT.

Sends requests to agent/ask exactly like the web UI's "Ask" box and times
the chain: agent/ask -> agent (brain, tools) -> agent/reply -> voice
(Piper) -> voice/speaking. Speech input (microphone, VAD, whisper) is not
part of it; add the whisper numbers from bench_asr.py.

Stop the body service first (`sudo systemctl stop picrawler-body`, the robot
sits down): the agent's World then answers every movement tool with "the
body service is offline" at once, so nothing can move even if the model
calls walk or turn unasked. Movement requests are therefore only timed up to
that failure; their tool choice is measured by bench_agent.py.

Run as the web user, whose config holds the "ui" MQTT account:
    sudo -u picrawler-web python bench_service.py --config /etc/picrawler/web.toml
"""
import argparse
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.environ.get("PICRAWLER_SRC", "/opt/picrawler/src"))

from services.common import config  # noqa: E402

REQUESTS = [
    "Was siehst du gerade?",
    "Wie weit ist das nächste Hindernis vor dir?",
    "Wie heißt du?",
    "Erzähl mir einen kurzen Witz.",
    "Setz dich hin.",
    "Such die Katze.",
    "Stopp!",
]


class Recorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.events = []            # (monotonic, suffix, payload)
        self.changed = threading.Condition(self.lock)

    def add(self, suffix, payload):
        with self.changed:
            self.events.append((time.monotonic(), suffix, payload))
            self.changed.notify_all()

    def wait_for(self, start, match, timeout):
        """First event after index `start` for which match(suffix, payload) is true."""
        deadline = time.monotonic() + timeout
        with self.changed:
            while True:
                for t, suffix, payload in self.events[start:]:
                    if match(suffix, payload):
                        return t, payload
                left = deadline - time.monotonic()
                if left <= 0:
                    return None, None
                self.changed.wait(left)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="/etc/picrawler/web.toml")
    parser.add_argument("--timeout", type=float, default=180, help="seconds to wait for a reply")
    parser.add_argument("--gap", type=float, default=3, help="pause between requests (after speech ended)")
    parser.add_argument("--request", action="append", help="own request text (repeatable)")
    args = parser.parse_args()

    import paho.mqtt.client as paho

    cfg = config.load(args.config)
    prefix = config.topic_prefix(cfg)
    mqtt_cfg = cfg.get("mqtt", {})
    rec = Recorder()

    client = paho.Client(paho.CallbackAPIVersion.VERSION2, client_id="bench-service-%d" % os.getpid())
    if mqtt_cfg.get("username"):
        client.username_pw_set(mqtt_cfg["username"], config.read_password(mqtt_cfg))
    connected = threading.Event()

    def on_connect(c, userdata, flags, reason, props):
        for suffix in ("agent/reply", "agent/goal", "agent/status", "voice/speaking", "cmd/stop", "status"):
            c.subscribe(prefix + suffix, 1)
        connected.set()

    def on_message(c, userdata, msg):
        try:
            payload = json.loads(msg.payload)
        except ValueError:
            return
        rec.add(msg.topic[len(prefix):], payload)

    client.on_connect, client.on_message = on_connect, on_message
    client.connect(mqtt_cfg.get("host", "127.0.0.1"), int(mqtt_cfg.get("port", 1883)))
    client.loop_start()
    if not connected.wait(10):
        sys.exit("no MQTT connection")
    time.sleep(1)                       # retained messages (body status) arrive
    body = [p for _, s, p in rec.events if s == "status"]
    print(json.dumps({"body_status": body[-1] if body else None}), file=sys.stderr)

    rows = []
    for text in args.request or REQUESTS:
        start = len(rec.events)
        t0 = time.monotonic()
        client.publish(prefix + "agent/ask", json.dumps({"id": os.urandom(8).hex(), "text": text,
                                                          "user": "bench", "ts": time.time()}), qos=1)
        t_reply, reply = rec.wait_for(start, lambda s, p: s == "agent/reply" and p.get("request") == text,
                                      args.timeout)
        row = {"request": text, "reply_s": round(t_reply - t0, 2) if t_reply else None,
               "brain": (reply or {}).get("brain"), "agent_seconds": (reply or {}).get("seconds"),
               "reply": (reply or {}).get("text", "")[:200]}
        if t_reply:
            t_on, _ = rec.wait_for(start, lambda s, p: s == "voice/speaking" and p.get("speaking"), 30)
            t_off, _ = rec.wait_for(start, lambda s, p: s == "voice/speaking" and p.get("speaking") is False, 60)
            row["speech_start_s"] = round(t_on - t0, 2) if t_on else None
            row["speech_end_s"] = round(t_off - t0, 2) if t_off else None
        with rec.lock:
            seen = rec.events[start:]
        row["goals"] = [p.get("name") for _, s, p in seen if s == "agent/goal"]
        row["stops"] = sum(1 for _, s, _ in seen if s == "cmd/stop")
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), file=sys.stderr)
        time.sleep(args.gap)

    client.loop_stop()
    print(json.dumps({"results": rows}, ensure_ascii=False))


if __name__ == "__main__":
    main()
