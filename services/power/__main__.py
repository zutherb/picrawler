"""Power service: hold a Robot HAT button to sit down and power the Pi off.

    python -m services.power --config /etc/picrawler/power.toml [--fake]

Reads sensor/hat/buttons (from sensor-hat), publishes power/state for the
display's countdown and, after the button was held for hold_s, cmd/stop
with sit=True, then runs `systemctl poweroff` sit_s later (a polkit rule
lets only this service's user do that). Logic: services/power/logic.py.
With --fake it prints instead of powering off.
"""
import signal
import subprocess
import threading

from services.common import config
from services.common.mqtt import make_bus

from .logic import PowerNode

TICK_S = 0.1
SUBSCRIPTIONS = ("sensor/hat/buttons",)   # literal: tests/test_topics.py checks it


def poweroff():
    print("power: powering off", flush=True)
    subprocess.run(["systemctl", "poweroff"], check=False, timeout=30)


def main():
    args = config.arg_parser("PiCrawler power button").parse_args()
    cfg = config.load(args.config)
    power_cfg = cfg.get("power", {})
    bus = make_bus(cfg, "picrawler-power", status_topic="power/status", fake=args.fake)
    node = PowerNode(bus.publish, (lambda: print("power: would power off now", flush=True)) if args.fake else poweroff,
                     button=power_cfg.get("button", "rst"), hold_s=power_cfg.get("hold_s", 3.0),
                     sit_s=power_cfg.get("sit_s", 3.0))
    lock = threading.Lock()     # paho delivers on its own thread, tick runs here

    def on_message(suffix, payload, retain):
        with lock:
            node.on_message(suffix, payload, retain)

    for topic in SUBSCRIPTIONS:
        bus.subscribe(topic)
    bus.on_message = on_message
    bus.on_connect = lambda: bus.publish_status("online")

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    bus.start()
    print("power: hold %s for %.0f s to power off%s" % (node.button, node.hold_s, " (fake)" if args.fake else ""),
          flush=True)
    while not stopping.is_set():
        with lock:
            node.tick()
        if node.state == "poweroff":
            break
        stopping.wait(TICK_S)
    bus.stop()


if __name__ == "__main__":
    main()
