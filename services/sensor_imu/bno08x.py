"""The crawler's IMU: a BNO085/BNO080 on I2C, and a fake one."""
import fcntl
import math
import os
import time

from services.common.presence import Absent

from . import recovery
from .attitude import axis_angle, conjugate, multiply, rotate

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


class Bno08x:
    """The crawler's IMU: looks for the module, wired or not."""
    retry_s = PROBE_EVERY_S

    def __init__(self, sensor_cfg, free=recovery.free):
        self.cfg = sensor_cfg
        self._free = free

    def free_buses(self):
        """True if one of the buses was blocked and is free again."""
        freed = False
        for bus in dict.fromkeys(b for b, _ in candidates(self.cfg)):
            result = self._free(bus)
            if result is not None:
                print("sensor-imu: i2c-%d was blocked (SDA held low), %s" % (bus, "free again" if result else "still is"),
                      flush=True)
            freed = freed or bool(result)
        return freed

    def open(self):
        found = find_imu(self.cfg)
        if found is None and self.free_buses():
            found = find_imu(self.cfg)
        if found is None:
            raise Absent("no BNO08x on I2C")
        print("sensor-imu: BNO08x on i2c-%d at 0x%02x" % found, flush=True)
        return RealImu(*found, compass=self.cfg.get("compass", True))


class FakeImu:
    """Sways gently and turns slowly (for testing without hardware); the compass
    sees the earth's field (49 uT, dip 66 deg) bent a little by "servos"."""

    retry_s = PROBE_EVERY_S

    def __init__(self):
        self._t0 = time.monotonic()

    def open(self):
        return self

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
