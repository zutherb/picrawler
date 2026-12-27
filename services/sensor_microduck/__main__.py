"""The Microduck's own sensors as our facts: distance ahead and attitude.

    python -m services.sensor_microduck --config /var/lib/robot/picrawler/etc/sensor-microduck.toml

Publishes what our services know from the crawler, so that arbiter, agent, web
and body need no change:

    sensor/ultrasonic/distance  {"cm", "ts"}  from the head's 8x8 depth sensor (tofd, distance.py)
    sensor/ultrasonic/grid      {"rows", "cols", "cm", "max_cm", "ts"}  all 64 zones, only to look at
    sensor/imu/attitude         roll, pitch, yaw, tilt, gyro  from the trunk IMU (robotd)

with the retained status of both. One process, two broker accounts: each
sensor may only write its own subtree (services/common/topics.py).

    [mqtt]        username = "sensor-ultrasonic", password_file
    [mqtt_imu]    username = "sensor-imu", password_file
    [duck]        socket, tof_socket
"""
import signal
import threading
import time

from services.body_microduck.__main__ import connect
from services.body_microduck.motion import UP_POLICIES
from services.body_microduck.rpc import DuckLink, Latest
from services.common import config
from services.common.mqtt import Bus, now
from services.sensor_imu.attitude import Attitude

from .distance import ahead_cm, grid

DISTANCE_TOPIC = "sensor/ultrasonic/distance"
GRID_TOPIC = "sensor/ultrasonic/grid"
ATTITUDE_TOPIC = "sensor/imu/attitude"
DEFAULT_TOF_SOCKET = "/run/tofd/tof.sock"
RATE_HZ = 10
FRESH_S = 0.3
GRID_EVERY_S = 0.3


class Reporter:
    """Turns the newest state and depth frame into the two messages; one online status each."""

    def __init__(self, state, depth, distance_bus, attitude_bus):
        self.state, self.depth = state, depth
        self.distance_bus, self.attitude_bus = distance_bus, attitude_bus
        self.attitude = Attitude()
        self._frame = None                # sent already
        self._grid_at = None
        self._status = {}

    def tick(self):
        state = self.state.get(FRESH_S)
        frame = self.depth.get(FRESH_S)
        imu = (state or {}).get("imu")
        self._report(self.distance_bus, state is not None and frame is not None)
        self._report(self.attitude_bus, bool(imu))
        if imu:
            w, x, y, z = imu["quat"]
            message = self.attitude.message((x, y, z, w), gyro_rad_s=imu["gyro"])
            self.attitude_bus.publish(ATTITUDE_TOPIC, dict(message, ts=now()))
        if frame is not None and frame is not self._frame and (
                self._grid_at is None or time.monotonic() - self._grid_at >= GRID_EVERY_S):
            zones = grid(frame)
            if zones is not None:
                self._grid_at = time.monotonic()
                self.distance_bus.publish(GRID_TOPIC, dict(zones, ts=now()))
        if state is not None and frame is not None and frame is not self._frame:
            self._frame = frame
            # sitting or getting up, its height is unknown and the floor would look like a wall
            cm = ahead_cm(frame, state) if state.get("policy") in UP_POLICIES else None
            if cm is not None:
                self.distance_bus.publish(DISTANCE_TOPIC, {"cm": cm, "ts": now()})

    def announce(self, bus):
        """After a (re)connect: the broker published our last will in the meantime."""
        self._status.pop(id(bus), None)

    def _report(self, bus, there):
        if self._status.get(id(bus)) != there:
            self._status[id(bus)] = there
            bus.publish_status("online" if there else "absent")


def main():
    args = config.arg_parser("PiCrawler sensors of a Microduck").parse_args()
    cfg = config.load(args.config)
    duck_cfg = cfg.get("duck", {})

    robot, state = connect(duck_cfg, client="picrawler-sensors")
    depth = Latest()
    tof = DuckLink(duck_cfg.get("tof_socket", DEFAULT_TOF_SOCKET), None,       # tofd takes no greeting
                   on_connect=lambda link: link.request("tof.stream"),
                   on_notify=lambda method, params: depth.set(params) if "distance_mm" in params else None,
                   log=lambda text: print("sensors: " + text, flush=True))
    distance_bus = Bus(cfg, client_id="picrawler-sensor-ultrasonic", status_topic="sensor/ultrasonic/status")
    attitude_bus = Bus(dict(cfg, mqtt=dict(cfg.get("mqtt", {}), **cfg.get("mqtt_imu", {}))),
                       client_id="picrawler-sensor-imu", status_topic="sensor/imu/status")
    reporter = Reporter(state, depth, distance_bus, attitude_bus)
    for bus in (distance_bus, attitude_bus):
        bus.on_connect = lambda bus=bus: reporter.announce(bus)

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    robot.start()
    tof.start()
    distance_bus.start()
    attitude_bus.start()
    print("sensors: publishing distance and attitude of the duck", flush=True)
    while not stopping.wait(1.0 / RATE_HZ):
        reporter.tick()
    distance_bus.stop()
    attitude_bus.stop()
    robot.stop()
    tof.stop()


if __name__ == "__main__":
    main()
