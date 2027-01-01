"""Pure math for the IMU node: quaternion -> roll/pitch/yaw in the body frame.

Body frame as everywhere in the project: x forward, y left, z up. Angles in
degrees: roll > 0 = right side down, pitch > 0 = nose down,
yaw > 0 = turned left (right-handed rotations about x, y, z).
"""
import math


def axis_angle(axis, deg):
    """Unit quaternion (x, y, z, w) for a rotation about 'x', 'y' or 'z'."""
    half = math.radians(deg) / 2
    s = math.sin(half)
    v = {"x": (s, 0.0, 0.0), "y": (0.0, s, 0.0), "z": (0.0, 0.0, s)}[axis]
    return (*v, math.cos(half))


def multiply(a, b):
    """Hamilton product a * b of (x, y, z, w) quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz)


def conjugate(q):
    x, y, z, w = q
    return (-x, -y, -z, w)


def normalize(q):
    n = math.sqrt(sum(c * c for c in q))
    if not math.isfinite(n) or n < 1e-6:
        raise ValueError("not a rotation quaternion")
    return tuple(c / n for c in q)


def mount_quaternion(mount_yaw_deg=0.0, upside_down=False):
    """How the sensor board sits on the body.

    mount_yaw_deg: the board's x arrow is turned this far to the left of the
    robot's forward direction. upside_down: chip faces the floor (board
    flipped about the robot's x axis).
    """
    q = axis_angle("z", mount_yaw_deg)
    if upside_down:
        q = multiply(q, axis_angle("x", 180))
    return q


def to_body(q_sensor, q_mount):
    """Orientation of the body from the sensor's (both map local -> world)."""
    return multiply(normalize(q_sensor), conjugate(q_mount))


def rotate(q, v):
    """Rotate vector v by unit quaternion q."""
    p = multiply(multiply(q, (*v, 0.0)), conjugate(q))
    return p[:3]


def euler_deg(q):
    """(roll, pitch, yaw) in degrees, ZYX convention."""
    x, y, z, w = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return tuple(math.degrees(a) for a in (roll, pitch, yaw))


def tilt_deg(roll, pitch):
    """Angle between the body's z axis and straight up: 0 level, 180 on its back."""
    up_z = math.cos(math.radians(roll)) * math.cos(math.radians(pitch))
    return math.degrees(math.acos(max(-1.0, min(1.0, up_z))))


def wrap180(deg):
    return (deg + 180.0) % 360.0 - 180.0


FIELD_UT = (35.0, 62.0)         # the earth's 49 uT (Germany), as far as a home leaves it alone
DIP_DEG = (50.0, 82.0)          # its 66 deg


def compass(q_body, mag_body_ut):
    """What the magnetometer says, for judging how far it can be trusted.

    q_body: body orientation (game rotation vector, yaw relative to the start);
    mag_body_ut: magnetic field in body axes (uT). Returns heading_deg (body x
    clockwise from magnetic north), north_deg (direction of north in the gyro
    frame, counter-clockwise from the start heading: constant while the
    compass is undisturbed), field_ut and dip_deg (in Germany about 49 uT and
    66 deg)."""
    wx, wy, wz = rotate(q_body, mag_body_ut)
    horizontal = math.hypot(wx, wy)
    north = math.degrees(math.atan2(wy, wx))
    yaw = euler_deg(q_body)[2]
    return {"heading_deg": round((north - yaw) % 360.0, 1), "north_deg": round(north % 360.0, 1),
            "field_ut": round(math.sqrt(wx * wx + wy * wy + wz * wz), 1),
            "dip_deg": round(math.degrees(math.atan2(-wz, horizontal)), 1)}


def trusted(mag):
    """Whether compass() looks like the earth's field and not like a magnet nearby."""
    return FIELD_UT[0] <= mag["field_ut"] <= FIELD_UT[1] and DIP_DEG[0] <= mag["dip_deg"] <= DIP_DEG[1]


class BumpDetector:
    """A jolt against walking forward: the forward acceleration drops well
    below its recent course, by more than the gait's own shaking.

    The slowly changing part (gravity on a slope, the IMU's own offset) is
    taken out with a running mean, so no orientation is needed. Returns the
    deceleration beyond the noise floor in m/s^2, 0.0 for none."""

    def __init__(self, mean_gain=0.1, window=40, k=4.0, floor_ms2=2.0):
        self.mean = None
        self.mean_gain = mean_gain
        self.recent = []                    # recent deviations, for the gait's shaking
        self.window, self.k, self.floor = window, k, floor_ms2

    def feed(self, forward_ms2):
        if self.mean is None:
            self.mean = forward_ms2
        deviation = forward_ms2 - self.mean
        noise = 0.0
        if len(self.recent) >= self.window // 2:
            noise = math.sqrt(sum(d * d for d in self.recent) / len(self.recent))
        jolt = max(0.0, -deviation - max(self.floor, self.k * noise)) if len(self.recent) >= self.window // 2 else 0.0
        if jolt == 0.0:                     # a jolt must not raise its own noise floor
            self.recent.append(deviation)
            del self.recent[:-self.window]
            self.mean += self.mean_gain * deviation
        return round(jolt, 2)


class Attitude:
    """Turns raw sensor readings into the published message."""

    def __init__(self, mount_yaw_deg=0.0, upside_down=False, roll_offset_deg=0.0, pitch_offset_deg=0.0,
                 mag_offset_ut=None):
        self.mag_offset = tuple(mag_offset_ut or (0.0, 0.0, 0.0))     # the robot's own field, chip axes
        self.mount = mount_quaternion(mount_yaw_deg, upside_down)
        self.roll_offset = roll_offset_deg
        self.pitch_offset = pitch_offset_deg
        self.bump = BumpDetector()

    def vector_to_body(self, v):
        """Sensor-frame vector (gyro, accel) in body axes."""
        return rotate(self.mount, v)

    def message(self, quat, gyro_rad_s=None, accel_m_s2=None, mag_ut=None, mag_accuracy=None):
        q = to_body(quat, self.mount)
        roll, pitch, yaw = euler_deg(q)
        roll = wrap180(roll - self.roll_offset)
        pitch = wrap180(pitch - self.pitch_offset)
        msg = {
            "roll": round(roll, 1),
            "pitch": round(pitch, 1),
            "yaw": round(wrap180(yaw), 1),
            "tilt": round(tilt_deg(roll, pitch), 1),
        }
        if gyro_rad_s is not None:
            msg["gyro"] = [round(math.degrees(c), 1) for c in self.vector_to_body(gyro_rad_s)]
        if accel_m_s2 is not None:
            msg["accel"] = [round(c, 2) for c in self.vector_to_body(accel_m_s2)]
            msg["bump_ms2"] = self.bump.feed(msg["accel"][0])
        if mag_ut is not None and any(mag_ut):
            msg["mag"] = compass(q, self.vector_to_body([m - o for m, o in zip(mag_ut, self.mag_offset)]))
            msg["mag"]["trusted"] = trusted(msg["mag"])
            if mag_accuracy is not None:
                msg["mag"]["accuracy"] = int(mag_accuracy)
        return msg
