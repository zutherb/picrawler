"""IMU node (BNO085/BNO080 9-DOF): publishes the body's attitude as facts.

    python -m services.sensor_imu --config /etc/picrawler/sensor-imu.toml [--fake]

Publishes sensor/imu/attitude

    {"roll": 1.2, "pitch": -0.4, "yaw": 37.0, "tilt": 1.3,
     "gyro": [x, y, z], "accel": [x, y, z], "ts": ...}

(degrees, deg/s and m/s^2 in body axes: x forward, y left, z up) and a
retained sensor/imu/status (LWT offline). Never publishes commands.

The chip's game rotation vector is used: gyro + accelerometer, no
magnetometer, because the servo motors next to it would bend a compass
heading. Roll and pitch are absolute (gravity), yaw is relative to the
start of the service and drifts slowly.
"""
import math
import signal
import threading
import time

from services.common import config
from services.common.mqtt import Bus, now

from .attitude import Attitude, axis_angle, multiply

TOPIC = "sensor/imu/attitude"
REINIT_AFTER = 5            # consecutive read errors before resetting the chip
REINIT_WAIT_S = 1.0


class RealImu:
    """BNO08x on I2C through the Adafruit driver (Blinka)."""

    def __init__(self, bus=1, address=0x4A):
        from adafruit_bno08x import (BNO_REPORT_ACCELEROMETER, BNO_REPORT_GAME_ROTATION_VECTOR,
                                     BNO_REPORT_GYROSCOPE)
        from adafruit_bno08x.i2c import BNO08X_I2C
        from adafruit_extended_bus import ExtendedI2C

        self._i2c = ExtendedI2C(bus)
        self._bno = BNO08X_I2C(self._i2c, address=address)
        for feature in (BNO_REPORT_GAME_ROTATION_VECTOR, BNO_REPORT_GYROSCOPE, BNO_REPORT_ACCELEROMETER):
            self._bno.enable_feature(feature)

    def read(self):
        """(quaternion (x, y, z, w), gyro rad/s, accel m/s^2) in sensor axes."""
        return self._bno.game_quaternion, self._bno.gyro, self._bno.acceleration

    def close(self):
        try:
            self._i2c.deinit()
        except Exception:
            pass


class FakeImu:
    """Sways gently and turns slowly (for testing without hardware)."""

    def __init__(self):
        self._t0 = time.monotonic()

    def read(self):
        t = time.monotonic() - self._t0
        roll, pitch, yaw = 4 * math.sin(t / 2), 3 * math.sin(t / 3), (10 * t) % 360
        q = multiply(multiply(axis_angle("z", yaw), axis_angle("y", pitch)), axis_angle("x", roll))
        gyro = (math.radians(2 * math.cos(t / 2)), math.radians(math.cos(t / 3)), math.radians(10))
        return q, gyro, (0.0, 0.0, 9.81)

    def close(self):
        pass


def open_imu(sensor_cfg, fake):
    if fake:
        return FakeImu()
    return RealImu(sensor_cfg.get("bus", 1), int(str(sensor_cfg.get("address", "0x4A")), 0))


def main():
    args = config.arg_parser("PiCrawler IMU sensor (BNO085)").parse_args()
    cfg = config.load(args.config)
    sensor_cfg = cfg.get("sensor", {})
    rate_hz = sensor_cfg.get("rate_hz", 20)
    attitude = Attitude(
        mount_yaw_deg=sensor_cfg.get("mount_yaw_deg", 0),
        upside_down=sensor_cfg.get("upside_down", False),
        roll_offset_deg=sensor_cfg.get("roll_offset_deg", 0),
        pitch_offset_deg=sensor_cfg.get("pitch_offset_deg", 0),
    )

    bus = Bus(cfg, client_id="picrawler-sensor-imu", status_topic="sensor/imu/status")
    bus.on_connect = lambda: bus.publish_status("online")

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    bus.start()
    imu, errors, healthy = None, 0, True
    print("sensor-imu: publishing at %s Hz%s" % (rate_hz, " (fake)" if args.fake else ""))
    period = 1.0 / rate_hz
    while not stopping.is_set():
        started = time.monotonic()
        try:
            if imu is None:
                imu = open_imu(sensor_cfg, args.fake)
            quat, gyro, accel = imu.read()
            msg = attitude.message(quat, gyro, accel)
        except Exception as e:
            # The BNO08x stretches the I2C clock, which the Pi's controller
            # handles badly: expect the odd failed read, reset when it sticks.
            errors += 1
            print("read failed (%d): %s" % (errors, e))
            if errors >= REINIT_AFTER or imu is None:
                if imu is not None:
                    imu.close()
                imu, errors, healthy = None, 0, False
                bus.publish_status("error", reason=str(e)[:80])
                stopping.wait(REINIT_WAIT_S)
            else:
                stopping.wait(period)
            continue
        errors = 0
        if not healthy:
            healthy = True
            bus.publish_status("online")
        msg["ts"] = now()
        bus.publish(TOPIC, msg)
        stopping.wait(max(0.0, period - (time.monotonic() - started)))
    if imu is not None:
        imu.close()
    bus.stop()


if __name__ == "__main__":
    main()
