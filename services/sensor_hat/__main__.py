"""Robot HAT node: the USR and RST buttons as facts, the LED as status light.

    python -m services.sensor_hat --config /etc/picrawler/sensor-hat.toml [--fake]

Publishes sensor/hat/buttons {"usr": 0|1, "rst": 0|1, "led": pattern, "ts"}
at rate_hz and on every change, sensor/hat/event {"button", "event":
"press"|"release"|"long_press", "held_s"?, "ts"} and a retained
sensor/hat/status (LWT offline). Reads status, state/motion, state/battery
and agent/status for the LED (patterns: services/sensor_hat/logic.py).
Never publishes commands; the arbiter turns a press into a stop.
A long press of hotspot_button (default "usr") creates hotspot_request,
which picrawler-netwatch takes as "toggle the Wi-Fi hotspot".

Buttons are polled (50 Hz, a GPIO read each), not interrupt-driven, so
nothing busy-waits and a missed edge cannot leave a button stuck.

The board comes from `board` in the config (picrawler/board.py). Robot HAT:
USR and RST on GPIOs, the LED on GPIO26. Fusion HAT+: only USR, read from
its driver's sysfs like the LED; its power button is the driver's own
business (hold 2 s: orderly shutdown). Never touch the Robot HAT pins on a
Fusion HAT+: GPIO26 is its power-off detect, GPIO20 its I2S audio.
"""
import signal
import threading
import time

from services.common import config
from services.common.mqtt import make_bus

from .logic import Button, HatNode

POLL_S = 0.02
SUBSCRIPTIONS = ("status", "state/motion", "state/battery", "agent/status")   # for the LED
# Robot HAT v4: USR on GPIO25 ("SW"), RST on GPIO16, both read 0 while
# pressed (pulled up); the LED on GPIO26 ("LED") is lit when high.


class RealHat:

    def __init__(self, pins, pressed_level=0, led_pin="LED"):
        """pins: {button name: robot_hat pin name}."""
        from robot_hat import Pin
        pull = Pin.PULL_UP if pressed_level == 0 else Pin.PULL_DOWN
        self._buttons = {name: Pin(pin, mode=Pin.IN, pull=pull) for name, pin in pins.items()}
        self._led = Pin(led_pin, mode=Pin.OUT) if led_pin else None
        self._lit = None

    def levels(self):
        return {name: pin.value() for name, pin in self._buttons.items()}

    def led(self, on):
        if self._led is not None and on != self._lit:
            self._led.value(1 if on else 0)
            self._lit = on

    def close(self):
        self.led(False)


class FusionHat:
    """Fusion HAT+: USR button and LED through the driver (sysfs)."""

    def __init__(self, pressed_level=0, root=None):
        from picrawler.board import FUSION_SYSFS
        import os
        root = root or FUSION_SYSFS
        self._button = os.path.join(root, "button")
        self._led_path = os.path.join(root, "led")
        self._pressed, self._released = pressed_level, 1 - pressed_level
        self._lit = None

    def levels(self):
        with open(self._button) as f:
            pressed = f.read().strip() == "1"
        return {"usr": self._pressed if pressed else self._released}

    def led(self, on):
        if on != self._lit:
            with open(self._led_path, "w") as f:
                f.write("1" if on else "0")
            self._lit = on

    def close(self):
        self.led(False)


class FakeHat:
    """USR pressed for half a second every 10 s; the LED goes to stdout when it changes."""

    def __init__(self, pins):
        self._names = list(pins)
        self._t0 = time.monotonic()
        self._lit = None

    def levels(self):
        t = (time.monotonic() - self._t0) % 10
        return {name: 0 if name == "usr" and 5.0 <= t < 5.5 else 1 for name in self._names}

    def led(self, on):
        if on != self._lit:
            print("led", "on" if on else "off", flush=True)
            self._lit = on

    def close(self):
        pass


def request_hotspot(path):
    """Create the request file picrawler-netwatch watches for."""
    try:
        with open(path, "w") as f:
            f.write("%f\n" % time.time())
        print("sensor-hat: hotspot requested", flush=True)
    except OSError as e:
        print("sensor-hat: cannot request the hotspot (%s): %s" % (path, e), flush=True)


def main():
    args = config.arg_parser("PiCrawler Robot HAT buttons and LED").parse_args()
    cfg = config.load(args.config)
    sensor_cfg = cfg.get("sensor", {})
    pins = dict(zip(sensor_cfg.get("button_names", ["usr", "rst"]), sensor_cfg.get("button_pins", ["SW", "RST"])))
    level = sensor_cfg.get("pressed_level", 0)
    if args.fake:
        hat = FakeHat(pins)
    else:
        from picrawler.board import FUSION_HAT, BoardError, resolve
        try:
            found = resolve(cfg.get("board", "auto"))
        except BoardError as e:
            print("sensor-hat: %s" % e, flush=True)
            raise SystemExit(1)
        print("sensor-hat: board %s" % found.describe(), flush=True)
        if found.board == FUSION_HAT:
            pins = {"usr": "sysfs"}         # no RST button on the Fusion HAT+
            hat = FusionHat(level)
        else:
            hat = RealHat(pins, level, sensor_cfg.get("led_pin", "LED"))
    buttons = [Button(name, level, long_press_s=sensor_cfg.get("long_press_s", 2.0)) for name in pins]

    bus = make_bus(cfg, "picrawler-sensor-hat", status_topic="sensor/hat/status", fake=args.fake)
    hotspot_path = sensor_cfg.get("hotspot_request", "/run/picrawler/requests/hotspot")
    node = HatNode(bus.publish, buttons, rate_hz=sensor_cfg.get("rate_hz", 5),
                   hotspot_button=sensor_cfg.get("hotspot_button", "usr") or None,
                   on_hotspot=lambda: request_hotspot(hotspot_path))
    lock = threading.Lock()   # paho delivers on its own thread, tick runs here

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
    print("sensor-hat: buttons %s%s" % (", ".join(pins), " (fake)" if args.fake else ""), flush=True)
    try:
        while not stopping.is_set():
            try:
                levels = hat.levels()
            except Exception as e:      # one failed read is not fatal
                print("read failed: %s" % e, flush=True)
                levels = {}
            with lock:
                on = node.tick(levels)
            hat.led(on)
            stopping.wait(POLL_S)
    finally:
        hat.close()
        bus.stop()


if __name__ == "__main__":
    main()
