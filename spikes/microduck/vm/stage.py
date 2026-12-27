"""A room for the simulated duck, with a second duck in it (vm.sh start --stage, away.sh start --stage).

The duck sees it with its own head camera instead of a webcam, and its own depth sensor measures it, so
what the detector finds and what the duck stops at are in the same world. In front of the empty blue
scene the detector found a second duck up to 0.8 m; in a light room up to 1.5 m, with scores of 0.6 to 0.9.

The second duck is a puppet: it has no software and no physics, it cannot be pushed. It plays gait.json,
the joints of the first duck recorded while it walked here, along the points it is sent.
"""
import json
import math
import pathlib
import threading

START = (-0.45, 0.60, -0.6)           # x, y, heading: behind the first duck, which looks along x
WALL = ((0.95, 0.0, 0.15), (0.03, 0.55, 0.15), (0.62, 0.40, 0.32, 1.0))
FLOOR, SIDES, HALF, HEIGHT = (0.72, 0.60, 0.46, 1.0), (0.88, 0.86, 0.82, 1.0), 2.6, 0.6
PREFIX = "friend_"
JOINTS = 7                            # qpos of a duck: x y z, quaternion, then the joints
TURN = 0.9                            # rad/s
NEAR_M = 0.04
BLEND_S = 0.4                         # between standing and walking


def build(spec, robot):
    """Adds room and second duck to the scene (MjSpec)."""
    import mujoco
    box = mujoco.mjtGeom.mjGEOM_BOX

    def add(pos, size, rgba, name, solid=1):
        spec.worldbody.add_geom(name=name, type=box, pos=pos, size=size, rgba=rgba, contype=solid, conaffinity=solid)

    add((0, 0, -0.0005), (HALF, HALF, 0.001), FLOOR, "stage_floor", 0)      # only colour, the scene's floor carries
    for i, (x, y) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        add((x * HALF, y * HALF, HEIGHT), (HALF if y else 0.05, HALF if x else 0.05, HEIGHT), SIDES, "stage_side%d" % i)
    add(*WALL, "wall")
    friend = mujoco.MjSpec.from_file(str(robot))
    for geom in friend.geoms:
        geom.contype = geom.conaffinity = 0
    spec.attach(friend, prefix=PREFIX, frame=spec.worldbody.add_frame())


class Friend:
    """The second duck: qpos over time."""

    def __init__(self, stand):
        """stand: qpos of a standing duck."""
        gait = json.loads(pathlib.Path(__file__).with_name("gait.json").read_text())
        self.frames, self.hz, self.speed = gait["frames"], gait["hz"], gait["speed"]
        self.still = [stand[2], 0.0, 0.0, *stand[JOINTS:]]
        self.x, self.y, self.heading = START
        self.path, self.face, self.phase, self.share = [], None, 0.0, 0.0
        self.lock = threading.Lock()

    def told(self, message):
        """{"walk": [[x, y], ...], "face": heading at the end} or {"place": [x, y, heading]}"""
        with self.lock:
            if "place" in message:
                self.x, self.y, self.heading = map(float, message["place"])
                self.path, self.face = [], None
            if "walk" in message:
                self.path = [(float(x), float(y)) for x, y in message["walk"]]
                self.face = message.get("face")

    def step(self, dt):
        """The pose dt seconds later."""
        with self.lock:
            ahead, wanted = 0.0, self.face
            if self.path:
                dx, dy = self.path[0][0] - self.x, self.path[0][1] - self.y
                if math.hypot(dx, dy) < NEAR_M:
                    self.path.pop(0)
                else:
                    wanted = math.atan2(dy, dx)
            off = 0.0 if wanted is None else math.remainder(wanted - self.heading, 2 * math.pi)
            if self.path and abs(off) < 0.5:
                ahead = self.speed
            self.heading += max(-TURN * dt, min(TURN * dt, off))
            moving = bool(self.path) or abs(off) > 0.03
            self.share = max(0.0, min(1.0, self.share + (dt if moving else -dt) / BLEND_S))
            self.x += self.share * ahead * dt * math.cos(self.heading)
            self.y += self.share * ahead * dt * math.sin(self.heading)
            self.phase = (self.phase + dt * self.hz) % len(self.frames) if self.share else 0.0
            i, part = int(self.phase), self.phase % 1
            one, two = self.frames[i], self.frames[(i + 1) % len(self.frames)]
            z, roll, pitch, *joints = [s + self.share * (a + part * (b - a) - s) for a, b, s in zip(one, two, self.still)]
            return [self.x, self.y, z, *quaternion(roll, pitch, self.heading), *joints]


def quaternion(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (f(a / 2) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)
