"""Distance sensor node: publishes how far the way ahead is clear, as facts.

    python -m services.sensor_ultrasonic --config /etc/picrawler/sensor-ultrasonic.toml [--fake]

Publishes sensor/ultrasonic/distance {"cm": 12.4, "ts": ...} and a retained
sensor/ultrasonic/status (LWT offline). Never publishes commands.

The hardware is chosen by `board` in the config: the ultrasonic sensor (sonar.py),
or with "microduck" the 8x8 depth sensor in the duck's head (microduck.py), which
also gives sensor/ultrasonic/grid {"rows", "cols", "cm", "max_cm", "ts"}: all
zones, only to look at.
"""
import signal
import threading
import time

from services.common import config, microduck
from services.common.mqtt import Bus, now
from services.common.presence import Absent, Presence

TOPIC = "sensor/ultrasonic/distance"
GRID_TOPIC = "sensor/ultrasonic/grid"


def make_hardware(cfg, fake):
    """read() -> (cm or None, zones or None), or raises Absent."""
    if not fake and cfg.get("board") == microduck.BOARD:
        from .microduck import DuckDepth
        return DuckDepth.connect(cfg.get("duck", {}))
    from .sonar import FakeSonar, RealSonar, Sonar
    sensor_cfg = cfg.get("sensor", {})
    return Sonar(FakeSonar() if fake else RealSonar(
        sensor_cfg.get("trig_pin", "D1"), sensor_cfg.get("echo_pin", "D0")))


def step(hardware, bus, presence):
    """One reading to its messages."""
    try:
        cm, zones = hardware.read()
    except Absent as e:
        if presence.set("absent", reason=str(e)):
            print("sensor-ultrasonic: %s" % e, flush=True)
        return
    except Exception as e:
        print("read failed: %s" % e)
        return
    presence.set("online")
    if zones is not None:
        bus.publish(GRID_TOPIC, dict(zones, ts=now()))
    if cm is not None:
        bus.publish(TOPIC, {"cm": cm, "ts": now()})


def main():
    args = config.arg_parser("PiCrawler distance sensor").parse_args()
    cfg = config.load(args.config)
    rate_hz = cfg.get("sensor", {}).get("rate_hz", 10)

    hardware = make_hardware(cfg, args.fake)
    bus = Bus(cfg, client_id="picrawler-sensor-ultrasonic", status_topic="sensor/ultrasonic/status")
    presence = Presence(bus)

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    bus.start()
    print("sensor-ultrasonic: publishing at %s Hz%s" % (rate_hz, " (fake)" if args.fake else ""))
    period = 1.0 / rate_hz
    while not stopping.is_set():
        started = time.monotonic()
        step(hardware, bus, presence)
        stopping.wait(max(0.0, period - (time.monotonic() - started)))
    bus.stop()


if __name__ == "__main__":
    main()
