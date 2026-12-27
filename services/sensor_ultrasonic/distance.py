"""Distance ahead from the duck's 8x8 depth sensor in the head. Pure math.

The head moves, so every zone is placed with the sensor's pose that robotd
reports with each state (frames.tof, trunk frame) and levelled by gravity.
Counted is what stands in the corridor the body walks through: not the floor,
not what is higher than the duck. Geometry and limits follow the duck's own
obstacle stop (kinematics/src/tof.rs, autod/src/obstacle.rs in
pollen-robotics/microduck).
"""
import math

from services.sensor_imu.attitude import rotate

SIZE = 8
FOV_DEG = 45.0
TRUSTED = (4, 5, 6, 9, 10, 12, 13)        # the sensor's status codes with a usable distance
NOTHING = 255                             # looked, nothing in range
FLOOR_SHARE = 0.85                        # a beam this far down to the floor has hit the floor
MIN_RANGE_M = 0.10                        # closer is the sensor's own crosstalk
MAX_RANGE_M = 1.5
MAX_HEIGHT_M = 0.35                       # it walks under what is higher
HALF_WIDTH_M = 0.12
BEAK_M = 0.18                             # trunk origin to the tip of the beak
CONFIRM_M = 0.08                          # a zone alone is noise: another one must be this near
AHEAD_RAD = 0.3
GRID_MAX_CM = 300                         # what is drawn darkest


def beams():
    """Unit directions in the sensor's frame (x forward, y left, z up), row 0 on top, column 0 left."""
    half = math.radians(FOV_DEG / 2 - FOV_DEG / SIZE / 2)
    step = 2 * half / (SIZE - 1)
    angles = [half - i * step for i in range(SIZE)]
    return [(math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)) for e in angles for a in angles]


BEAMS = beams()


def level_from_gravity(gravity):
    """Quaternion (x, y, z, w) that turns the measured gravity straight down."""
    n = math.sqrt(sum(c * c for c in gravity))
    if n < 0.5:
        return (0.0, 0.0, 0.0, 1.0)
    gx, gy, gz = (c / n for c in gravity)
    w = 1.0 - gz                          # 1 + dot(gravity, down)
    if w < 1e-6:
        return (1.0, 0.0, 0.0, 0.0)       # upside down
    x, y = -gy, gx                        # cross(gravity, down)
    n = math.sqrt(x * x + y * y + w * w)
    return (x / n, y / n, 0.0, w / n)


def grid(frame):
    """The zones as the web UI's depth panel shows them: cm per zone, None where nothing was measured.
    As the head sees them, in any posture; nothing decides by it."""
    distances, status = frame.get("distance_mm") or (), frame.get("status") or ()
    if len(distances) != SIZE * SIZE or len(status) != SIZE * SIZE:
        return None
    cm = [round(mm / 10) if code in TRUSTED and mm > 0 else None for mm, code in zip(distances, status)]
    return {"rows": SIZE, "cols": SIZE, "max_cm": GRID_MAX_CM, "cm": [cm[i:i + SIZE] for i in range(0, SIZE * SIZE, SIZE)]}


def ahead_cm(frame, state):
    """cm from the beak to the nearest thing in the way; MAX_RANGE_M in cm when the way was
    seen and is clear; None when the sensor did not look ahead or there is no pose."""
    distances, status = frame.get("distance_mm") or (), frame.get("status") or ()
    pose = (state.get("frames") or {}).get("tof")
    if len(distances) != SIZE * SIZE or len(status) != SIZE * SIZE or not pose:
        return None
    w, x, y, z = pose["quat"]
    q, origin = (x, y, z, w), pose["pos"]
    level = level_from_gravity((state.get("safety") or {}).get("gravity") or (0.0, 0.0, -1.0))
    trunk_height = state["odom"]["position"][2]
    floor = (rotate(level, origin)[2] + trunk_height) * FLOOR_SHARE

    looked = 0
    hits = []
    for beam, mm, code in zip(BEAMS, distances, status):
        measured = code in TRUSTED and mm > 0
        if not measured and code != NOTHING:
            continue
        direction = rotate(q, beam)
        if direction[0] > 0 and abs(math.atan2(direction[1], direction[0])) < AHEAD_RAD:
            looked += 1
        if not measured:
            continue
        r = mm / 1000.0
        levelled = rotate(level, direction)
        if levelled[2] < 0 and -levelled[2] * r >= floor:
            continue
        if not MIN_RANGE_M <= r * math.hypot(levelled[0], levelled[1]) <= MAX_RANGE_M:
            continue
        point = tuple(o + r * d for o, d in zip(origin, direction))
        if rotate(level, point)[2] + trunk_height <= MAX_HEIGHT_M:
            hits.append(point)
    near = [p[0] for i, p in enumerate(hits)
            if p[0] > 0 and abs(p[1]) < HALF_WIDTH_M
            and any(j != i and math.dist(p, other) <= CONFIRM_M for j, other in enumerate(hits))]
    if near:
        return round(max(0.0, min(near) - BEAK_M) * 100, 1)
    return MAX_RANGE_M * 100 if looked >= 2 else None
