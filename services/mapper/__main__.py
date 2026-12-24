"""Mapper service: a live map while the crawler moves (see logic.py).

    python -m services.mapper --config /etc/picrawler/mapper.toml [--fake]

Waits for the IMU: without sensor/imu/attitude it only publishes
map/world {"status": "waiting_imu"}. Never publishes commands. Keeps
step_cm, the map and camera places in [store] path (store.py), only while
[store] require_mount is mounted (the NVMe).
"""
import signal
import threading

from services.common import config
from services.common.mqtt import Bus

from . import wifi
from .logic import WorldMapper
from .store import MapperStore

TICK_S = 0.1
WIFI_EVERY_S = 30.0
SUBSCRIPTIONS = ("sensor/imu/attitude", "sensor/imu/status", "sensor/ultrasonic/distance", "sensor/vision/floor",
                 "sensor/vision/flow", "sensor/vision/depth", "sensor/vision/points",
                 "sensor/vision/place", "map/local", "state/motion",
                 "cmd/action", "state/drive", "event/stop", "agent/mission", "agent/room", "sensor/vision/detections")


def main():
    args = config.arg_parser("PiCrawler mapper").parse_args()
    cfg = config.load(args.config)

    bus = Bus(cfg, client_id="picrawler-mapper", status_topic="mapper/status")
    store_cfg = cfg.get("store", {})
    store = None
    if store_cfg.get("enabled", True):
        store = MapperStore(store_cfg.get("path", "/var/lib/picrawler/mapper/state.json"),
                            require_mount=store_cfg.get("require_mount") or None)
    mapper = WorldMapper(bus.publish, cfg.get("mapper", {}), store=store)
    if store and store.error:
        print("mapper: %s" % store.error, flush=True)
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

    def read_wifi():                 # nmcli can take a moment: off the tick thread
        while not stopping.wait(WIFI_EVERY_S):
            fingerprint = wifi.read()
            if fingerprint is not None:
                with lock:
                    mapper.on_wifi(fingerprint)

    if cfg.get("mapper", {}).get("wifi", True):
        threading.Thread(target=read_wifi, daemon=True).start()
    bus.start()
    print("mapper: running, map/world starts once the IMU sends yaw", flush=True)
    while not stopping.wait(TICK_S):
        with lock:
            mapper.tick()
    with lock:
        mapper.save()
    bus.stop()


if __name__ == "__main__":
    main()
