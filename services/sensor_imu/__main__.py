"""IMU node (BNO085/BNO080 9-DOF): publishes the body's attitude as facts.

    python -m services.sensor_imu --config /etc/picrawler/sensor-imu.toml [--fake]

Publishes sensor/imu/attitude

    {"roll": 1.2, "pitch": -0.4, "yaw": 37.0, "tilt": 1.3,
     "gyro": [x, y, z], "accel": [x, y, z], "bump_ms2": 0.0,
     "mag": {"heading_deg", "north_deg", "field_ut", "dip_deg", "accuracy"}, "ts": ...}

(degrees, deg/s and m/s^2 in body axes: x forward, y left, z up) and a
retained sensor/imu/status (LWT offline). Never publishes commands.
bump_ms2 is a jolt against the forward direction beyond the gait's own
shaking (attitude.BumpDetector): running into something the ultrasonic
missed. The mapper marks an obstacle; an arbiter rule can stop on it.

The chip's game rotation vector is used: gyro + accelerometer, no
magnetometer, because the servo motors next to it would bend a compass
heading. Roll and pitch are absolute (gravity), yaw is relative to the
start of the service and drifts slowly.

With [sensor] compass = true (the default) the magnetometer is read as
well, for diagnosis only (System tab): "mag" says where magnetic north lies
in the gyro frame (north_deg, constant while undisturbed), the field
strength and the dip angle, and the chip's calibration accuracy (0-3).
Nothing steers by it.

Hardware detection: the service runs whether or not a module is wired.
It looks for a BNO08x on the configured I2C bus(es) at 0x4A and 0x4B
(address = "auto", the default) and, while none answers, publishes the
status "absent" and looks again every PROBE_EVERY_S, so plugging one in
needs no deploy, only a few seconds.
"""
import fcntl
import math
import os
import signal
import threading
import time

from services.common import config
from services.common.mqtt import Bus, now

from .attitude import Attitude, axis_angle, conjugate, multiply, rotate

TOPIC = "sensor/imu/attitude"
REINIT_AFTER = 5            # consecutive read errors before resetting the chip
REINIT_WAIT_S = 1.0
PROBE_EVERY_S = 30.0
BNO08X_ADDRESSES = (0x4A, 0x4B)     # 0x4B with the DI/ADR pad bridged
I2C_SLAVE = 0x0703                  # linux/i2c-dev.h


def i2c_probe(bus, address):
    """True if a device acknowledges a one-byte read, False if not, None without the bus."""
    try:
        fd = os.open("/dev/i2c-%d" % bus, os.O_RDWR)
    except OSError:
        return None
    try:
        fcntl.ioctl(fd, I2C_SLAVE, address)
        os.read(fd, 1)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def candidates(sensor_cfg):
    """[(bus, address)] to look at, from [sensor] bus (int or list) and address ("auto" or one)."""
    buses = sensor_cfg.get("bus", 1)
    buses = buses if isinstance(buses, list) else [buses]
    address = sensor_cfg.get("address", "auto")
    addresses = BNO08X_ADDRESSES if str(address).lower() == "auto" else (int(str(address), 0),)
    return [(int(b), a) for b in buses for a in addresses]


def find_imu(sensor_cfg, probe=i2c_probe):
    """(bus, address) of the first device that answers, or None."""
    for bus, address in candidates(sensor_cfg):
        if probe(bus, address):
            return bus, address
    return None


class RealImu:
    """BNO08x on I2C through the Adafruit driver (Blinka)."""

    def __init__(self, bus=1, address=0x4A, compass=True):
        from adafruit_bno08x import (BNO_REPORT_ACCELEROMETER, BNO_REPORT_GAME_ROTATION_VECTOR,
                                     BNO_REPORT_GYROSCOPE, BNO_REPORT_MAGNETOMETER)
        from adafruit_bno08x.i2c import BNO08X_I2C
        from adafruit_extended_bus import ExtendedI2C

        self._i2c = ExtendedI2C(bus)
        self._bno = BNO08X_I2C(self._i2c, address=address)
        self._compass = compass
        features = [BNO_REPORT_GAME_ROTATION_VECTOR, BNO_REPORT_GYROSCOPE, BNO_REPORT_ACCELEROMETER]
        for feature in features + ([BNO_REPORT_MAGNETOMETER] if compass else []):
            self._bno.enable_feature(feature)

    def read(self):
        """(quaternion (x, y, z, w), gyro rad/s, accel m/s^2, mag uT or None, mag accuracy 0-3 or None)
        in sensor axes."""
        bno = self._bno
        if not self._compass:
            return bno.game_quaternion, bno.gyro, bno.acceleration, None, None
        try:
            accuracy = bno.calibration_status
        except Exception:
            accuracy = None
        return bno.game_quaternion, bno.gyro, bno.acceleration, bno.magnetic, accuracy

    def close(self):
        try:
            self._i2c.deinit()
        except Exception:
            pass


class FakeImu:
    """Sways gently and turns slowly (for testing without hardware); the compass
    sees the earth's field (49 uT, dip 66 deg) bent a little by "servos"."""

    def __init__(self):
        self._t0 = time.monotonic()

    def read(self):
        t = time.monotonic() - self._t0
        roll, pitch, yaw = 4 * math.sin(t / 2), 3 * math.sin(t / 3), (10 * t) % 360
        q = multiply(multiply(axis_angle("z", yaw), axis_angle("y", pitch)), axis_angle("x", roll))
        gyro = (math.radians(2 * math.cos(t / 2)), math.radians(math.cos(t / 3)), math.radians(10))
        bend = 6 * math.sin(t / 1.3) + (12 if int(t) % 20 < 4 else 0)       # walking now and then
        north = math.radians(30 + bend)
        field = 49.0 + (8 if int(t) % 20 < 4 else 0) + math.sin(t)
        dip = math.radians(66)
        world = (field * math.cos(dip) * math.cos(north), field * math.cos(dip) * math.sin(north),
                 -field * math.sin(dip))
        mag = rotate(conjugate(q), world)
        return q, gyro, (0.0, 0.0, 9.81), mag, 2

    def close(self):
        pass


def open_imu(found, fake, compass=True):
    if fake:
        return FakeImu()
    return RealImu(*found, compass=compass)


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
    state = {"absent": False}
    # after a broker restart too: say what is true, not just "online"
    bus.on_connect = lambda: (bus.publish_status("absent", reason="no BNO08x on I2C") if state["absent"]
                              else bus.publish_status("online"))

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    bus.start()
    imu, errors, healthy = None, 0, True
    found = None
    print("sensor-imu: publishing at %s Hz%s" % (rate_hz, " (fake)" if args.fake else ""))
    period = 1.0 / rate_hz
    while not stopping.is_set():
        started = time.monotonic()
        try:
            if imu is None:
                found = (0, 0) if args.fake else find_imu(sensor_cfg)
                if found is None:
                    if not state["absent"]:
                        state["absent"] = True
                        where = ", ".join("i2c-%d 0x%02x" % c for c in candidates(sensor_cfg))
                        print("sensor-imu: no BNO08x found (%s), looking again every %.0f s"
                              % (where, PROBE_EVERY_S), flush=True)
                        bus.publish_status("absent", reason="no BNO08x on I2C")
                    stopping.wait(PROBE_EVERY_S)
                    continue
                if not args.fake:
                    print("sensor-imu: BNO08x on i2c-%d at 0x%02x" % found, flush=True)
                state["absent"], healthy = False, False     # "online" once the first reading is in
                imu = open_imu(found, args.fake, compass=sensor_cfg.get("compass", True))
            quat, gyro, accel, mag, mag_accuracy = imu.read()
            msg = attitude.message(quat, gyro, accel, mag, mag_accuracy)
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
