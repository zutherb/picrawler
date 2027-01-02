"""Printed adapter: a VL53L8CX board in place of the HC-SR04 behind PiCrawler's front plate.

    uvx --with manifold3d --with trimesh --with numpy --with scipy --with rtree python make_adapter.py
    # tof_adapter.stl, template.pdf

It has the outline and the four screw holes of the HC-SR04's board. The sensor looks through one of
the two round holes of the front plate, the other one is closed from behind. Turned by 180 degrees
the sensor sits on the other side. Units mm; x to the right, y up, z to the front, z = 0 is the back of
the front plate. Checks the view: no zone of the sensor may see the adapter or the front plate.
"""
import math
import os
import sys

import numpy as np
import trimesh
from trimesh.creation import box, cylinder

# The HC-SR04 (usual dimensions, not measured on our robot: compare with template.pdf before printing)
BOARD = (45.0, 20.0)
SCREWS = (42.0, 17.0)          # distance of the holes
SCREW_D = 1.7                  # M1.4
EYES, EYE_D = 26.0, 16.0       # distance and diameter of the front plate's holes
FRONT_PLATE = 2.0              # thickest front plate the view is checked for

# The sensor's board: Pololu 3419, drawing 0J2032. Lies across, its long side along x.
TOF = {"size": (22.9, 12.7), "holes": ((-8.95, 3.85), (8.95, 3.85)),       # from the board's middle = the sensor's middle
       "high": 1.8, "thick": 1.02, "chip": (3.0, 6.4)}
SENSOR_X = 11.0                # 2 mm nearer to the middle than the eye, or the board sticks out at the side
HALF_ANGLE = 29.0              # datasheet: 57.9 x 57.9 degrees down to 10 % signal; the 64 zones see less

BASE = 1.6                     # thickness of the adapter
GAP = 2.0                      # between adapter and board, for parts and solder joints
WINDOW = 13.0
PILOT = 1.6                    # M2 screws cut their own thread


def move(mesh, x=0.0, y=0.0, z=0.0):
    mesh.apply_translation((x, y, z))
    return mesh


def rod(d, z0, z1, x=0.0, y=0.0):
    return move(cylinder(radius=d / 2, height=z1 - z0, sections=96), x, y, (z0 + z1) / 2)


def adapter():
    back = -BASE - GAP
    parts = [move(box((*BOARD, BASE)), z=-BASE / 2)]
    parts += [rod(4.4, back, -BASE + 0.01, SENSOR_X + x, y) for x, y in TOF["holes"]]
    holes = [rod(SCREW_D, -9, 9, sx * SCREWS[0] / 2, sy * SCREWS[1] / 2) for sx in (-1, 1) for sy in (-1, 1)]
    holes.append(move(box((WINDOW, WINDOW, 9)), SENSOR_X, 0))
    holes += [rod(PILOT, back - 1, -0.4, SENSOR_X + x, y) for x, y in TOF["holes"]]
    return trimesh.boolean.difference([trimesh.boolean.union(parts)] + holes)


def front_plate():
    """Stand-in for the robot's front plate, for the check of the view and the picture."""
    plate = move(box((46, 26, FRONT_PLATE)), z=FRONT_PLATE / 2)
    return trimesh.boolean.difference([plate] + [rod(EYE_D, -9, 9, s * EYES / 2) for s in (-1, 1)])


def sensor_board():
    top = -BASE - GAP
    parts = [move(box((*TOF["size"], TOF["thick"])), SENSOR_X, 0, top - TOF["thick"] / 2),
             move(box((*TOF["chip"], TOF["high"])), SENSOR_X, 0, top + TOF["high"] / 2)]
    return parts


def check_view(walls):
    """(rays, blocked) from the whole top of the chip, not only its two small openings."""
    z = -BASE - GAP + TOF["high"] + 0.01
    t = np.tan(np.radians(np.linspace(-HALF_ANGLE, HALF_ANGLE, 25)))
    origins, rays = [], []
    for x in (-0.5, 0, 0.5):
        for y in (-0.5, 0, 0.5):
            for a in t:
                for b in t:
                    origins.append((SENSOR_X + x * TOF["chip"][0], y * TOF["chip"][1], z))
                    rays.append((a, b, 1.0))
    blocked = walls.ray.intersects_any(np.array(origins), np.array(rays))
    return len(rays), int(blocked.sum())


def template(path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))
    from calibration_gauge import Page
    p = Page()
    p.gray(0)
    p.text(15, 280, "VL53L8CX adapter: does it fit our front plate?", 6, bold=True)
    for i, line in enumerate((
            "Print at 100 % (no \"fit to page\"); the bar must measure 100 mm.",
            "Take the HC-SR04 out and lay it on the outline: the four screw holes and both eyes must match.",
            "If not, measure and change BOARD, SCREWS, EYES and EYE_D in make_adapter.py.")):
        p.text(15, 270 - 6 * i, line, 3.4)
    p.width(0.4)
    p.line(15, 245, 115, 245)
    for mm in range(0, 101, 10):
        p.line(15 + mm, 245, 15 + mm, 248)
    cx, cy = 60, 215
    p.width(0.25)
    p.rect(cx - BOARD[0] / 2, cy - BOARD[1] / 2, *BOARD)
    for sx in (-1, 1):
        p.circle(cx + sx * EYES / 2, cy, EYE_D / 2)
        for sy in (-1, 1):
            p.circle(cx + sx * SCREWS[0] / 2, cy + sy * SCREWS[1] / 2, SCREW_D / 2)
            p.cross(cx + sx * SCREWS[0] / 2, cy + sy * SCREWS[1] / 2, 1.5)
    p.text(cx - 22, cy - 16, "HC-SR04: %g x %g mm, screws %g x %g, eyes %g apart" % (*BOARD, *SCREWS, EYES), 3)
    cx = 150
    p.rect(cx - TOF["size"][0] / 2, cy - TOF["size"][1] / 2, *TOF["size"])
    p.rect(cx - TOF["chip"][0] / 2, cy - TOF["chip"][1] / 2, *TOF["chip"])
    for x, y in TOF["holes"]:
        p.circle(cx + x, cy + y, 1.09)
    p.text(cx - 22, cy - 16, "VL53L8CX board (Pololu 3419), from the front", 3)
    with open(path, "wb") as f:
        f.write(p.pdf())


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    part, plate = adapter(), front_plate()
    assert part.is_watertight and part.body_count == 1, "not one closed body"
    rays, blocked = check_view(trimesh.util.concatenate([part, plate]))
    left, right = SENSOR_X - TOF["size"][0] / 2, SENSOR_X + TOF["size"][0] / 2
    nut = math.hypot(SCREWS[0] / 2 - min(SCREWS[0] / 2, right), SCREWS[1] / 2 - TOF["size"][1] / 2)
    print("size %s mm, %.1f cm3" % (np.round(part.extents, 1).tolist(), part.volume / 1000))
    print("view +-%g degrees: %d of %d rays blocked" % (HALF_ANGLE, blocked, rays))
    print("board from x = %.1f to %.1f (adapter to %.1f), %.1f mm from its edge to the next screw" % (left, right, BOARD[0] / 2, nut))
    assert not blocked and right <= BOARD[0] / 2
    flat = part.copy()                                    # for the printer: on its flat front, no support
    flat.apply_transform(trimesh.transformations.rotation_matrix(math.pi, (1, 0, 0)))
    flat.apply_translation((0, 0, -flat.bounds[0][2]))
    flat.export(os.path.join(here, "tof_adapter.stl"))
    template(os.path.join(here, "template.pdf"))


if __name__ == "__main__":
    main()
