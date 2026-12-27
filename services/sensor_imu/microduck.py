"""The Microduck's two IMUs, both read by robotd; [sensor] source says which one this service is.

"trunk"  the balance IMU, in every robot.state: attitude and gyro of the body
"head"   the one in the head: attitude, gyro and acceleration in the head's axes. Its yaw has
         its own zero; it does not say how the body stands, because the head moves
"""
from services.common.microduck import head_imu_link, robot_link
from services.common.presence import Absent

FRESH_S = 0.3
SOURCES = ("trunk", "head")


class DuckImu:
    """robotd reconnects by itself; without a fresh sample there is no IMU."""
    retry_s = 0.5

    def __init__(self, samples, source="trunk"):
        if source not in SOURCES:
            raise ValueError("[sensor] source is %r, not one of %s" % (source, ", ".join(SOURCES)))
        self.samples = samples            # Latest robot.state or head_imu.frame
        self.source = source

    @classmethod
    def connect(cls, duck_cfg, source, name):
        link, samples = (head_imu_link if source == "head" else robot_link)(
            duck_cfg, "picrawler-" + name, log=lambda text: print("sensor-%s: %s" % (name, text), flush=True))
        found = cls(samples, source)
        link.start()
        return found

    def open(self):
        self.read()
        return self

    def read(self):
        """(quaternion (x, y, z, w), gyro rad/s, accel m/s^2 or None)"""
        sample = self.samples.get(FRESH_S) or {}
        if self.source == "trunk":
            sample = sample.get("imu") or {}
        if not sample:
            raise Absent("no data of the %s IMU from robotd" % self.source)
        w, x, y, z = sample["quat"]
        return (x, y, z, w), sample["gyro"], sample.get("accel")

    def close(self):
        pass
