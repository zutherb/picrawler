"""Current sensor node: what the battery delivers, as facts.

    python -m services.sensor_current --config /etc/picrawler/sensor-current.toml [--fake]

Publishes sensor/current/reading, mean and peak since the last message:

    {"a": 0.62, "a_max": 0.71, "v": 7.81, "v_min": 7.79, "w": 4.8,
     "out_mah": 12.3, "in_mah": 0.0, "out_wh": 0.1, "ts": ...}

a > 0: the pack is being emptied, a < 0: it is being charged. out_mah and
in_mah count since the service started. "over": the current was beyond the
module's range. v and w are null while the module's VBS pin is not wired.
Retained sensor/current/status (LWT offline). Never publishes commands.

The service looks for an INA226 itself (ina226.py) and reports "absent"
until one is wired. Wiring and the shunt's value: docs/wiring.md.
"""
import signal
import threading
import time

from services.common import config
from services.common.mqtt import Bus, now
from services.common.presence import Absent, Presence

from .ina226 import FakeIna226, Ina226
from .meter import Meter

TOPIC = "sensor/current/reading"
STATUS_TOPIC = "sensor/current/status"
REOPEN_AFTER = 5            # consecutive read errors


class Node:
    """One step() per reading; returns how long to wait before the next."""

    def __init__(self, hardware, bus, presence, rate_hz=25.0, publish_hz=5.0, mono=time.monotonic):
        self.hardware, self.bus, self.presence, self.mono = hardware, bus, presence, mono
        self.period, self.every = 1.0 / rate_hz, max(1, round(rate_hz / publish_hz))
        self.meter, self.chip, self.errors, self.n = Meter(), None, 0, 0

    def step(self):
        started = self.mono()
        try:
            if self.chip is None:
                self.chip = self.hardware.open()
            reading = self.chip.read()
            if self.n % self.every == 0:
                self.chip.check()
        except Absent as e:
            if self.presence.set("absent", reason=str(e)):
                print("sensor-current: %s, looking again every %g s" % (e, self.hardware.retry_s), flush=True)
            return self.hardware.retry_s
        except OSError as e:
            self.errors += 1
            if self.errors >= REOPEN_AFTER:
                print("sensor-current: read failed: %s" % e, flush=True)
                self.presence.set("error", reason=str(e)[:80])
                self.close()
                self.errors = 0
                return 1.0
            return self.period
        self.errors = 0
        self.presence.set("online")
        self.meter.feed(*reading, now=self.mono())
        self.n += 1
        if self.n % self.every == 0:
            self.bus.publish(TOPIC, dict(self.meter.message(), ts=now()))
        return max(0.0, self.period - (self.mono() - started))

    def close(self):
        if self.chip is not None:
            self.chip.close()
            self.chip = None


def main():
    args = config.arg_parser("PiCrawler battery current sensor").parse_args()
    cfg = config.load(args.config)
    sensor_cfg = cfg.get("sensor", {})
    hardware = FakeIna226() if args.fake else Ina226(sensor_cfg)
    bus = Bus(cfg, client_id="picrawler-sensor-current", status_topic=STATUS_TOPIC)
    node = Node(hardware, bus, Presence(bus), sensor_cfg.get("rate_hz", 25), sensor_cfg.get("publish_hz", 5))

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())
    bus.start()
    while not stopping.wait(node.step()):
        pass
    node.close()
    bus.stop()


if __name__ == "__main__":
    main()
