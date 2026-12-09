"""Mapper service: a live map while the crawler moves (see logic.py).

    python -m services.mapper --config /etc/picrawler/mapper.toml [--fake]

Waits for the IMU: without sensor/imu/attitude it only publishes
map/world {"status": "waiting_imu"}. Never publishes commands.
"""
import signal
import threading

from services.common import config
from services.common.mqtt import Bus

from .logic import WorldMapper

TICK_S = 0.1
SUBSCRIPTIONS = ("sensor/imu/attitude", "sensor/imu/status", "sensor/ultrasonic/distance", "sensor/vision/floor",
                 "sensor/vision/flow", "sensor/vision/depth", "map/local", "state/motion", "cmd/action", "event/stop")


def main():
    args = config.arg_parser("PiCrawler mapper").parse_args()
    cfg = config.load(args.config)

    bus = Bus(cfg, client_id="picrawler-mapper", status_topic="mapper/status")
    mapper = WorldMapper(bus.publish, cfg.get("mapper", {}))
    lock = threading.Lock()   # paho delivers on its own thread, tick runs here

    def on_message(suffix, payload, retain):
        with lock:
            mapper.on_message(suffix, payload, retain)

    for topic in SUBSCRIPTIONS:
        bus.subscribe(topic)
    bus.on_message = on_message
    bus.on_connect = lambda: bus.publish_status("online")

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    bus.start()
    print("mapper: running, map/world starts once the IMU sends yaw", flush=True)
    while not stopping.wait(TICK_S):
        with lock:
            mapper.tick()
    bus.stop()


if __name__ == "__main__":
    main()
