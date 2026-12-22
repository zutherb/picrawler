"""3D-printable top plate for the Pi 5 stack: OLED display and BNO085 IMU.

    pip install manifold3d numpy
    python hardware/top_plate/top_plate.py            # -> top_plate.stl next to this file

The plate sits on four M2.5 standoffs on the HAT mounting holes (58 x 49 mm,
the Raspberry Pi HAT pattern) above the Fusion HAT+. Layout, seen from above
with the camera/front of the robot at +y:

    +-------------------------------+
    | o                           o |      o  M2.5 holes to the standoffs
    |   [ OLED 0.96" ]   [BNO085]   |      the IMU sits on the robot's centre
    |   (header slot)   (cable slot)|      line, the OLED beside it
    | o        vent slots         o |
    +-------------------------------+

The OLED screws onto printed bosses with M2 screws (self-tapping into the
1.8 mm holes, or M2 nuts from below); the holes are slots, so clones with
slightly different spacing fit. The IMU sits in a pocket instead, because
the BNO085 clone boards (Ulegqin, AOUGO, GY-BNO08X, ...) differ in their
holes: a rim holds it square, corner ledges keep solder joints off the
plate, a slot lets the pin header through; fix it with thin double-sided
tape (no foam: the IMU must not wobble). Measure your boards and change
the numbers below if they differ:
- OLED: AZDelivery 0.96" SSD1306, board ~27 x 27 mm, holes ~23.5 x 23.8 mm
- IMU: Ulegqin BNO085, board ~25.8 x 15.5 mm (seller size of the same
  clone, not measured), pin header along a long edge

Keep the IMU flat and its x/y axes square to the plate; set its mounting
rotation in the sensor_imu config (roll/pitch offsets) after the first run.
"""
import os
import struct

import numpy as np
from manifold3d import Manifold, CrossSection

HERE = os.path.dirname(os.path.abspath(__file__))

# plate
PLATE = (65.0, 56.5)          # HAT size
THICK = 2.4
CORNER_R = 3.0
HAT_HOLES = (58.0, 49.0)      # centre distances
HAT_HOLE_D = 2.8              # M2.5 clearance
STANDOFF_PAD_D = 6.0          # flat area around each hole

# modules: centre (x, y) on the plate, hole spacing (x, y), board size (x, y)
OLED = dict(centre=(-15.5, 2.0), holes=(23.5, 23.8), board=(27.5, 28.0))
IMU = dict(centre=(16.0, 2.0), board=(25.8, 15.5))
POCKET_GAP = 0.3              # clearance around the IMU board
POCKET_WALL = 1.6
POCKET_LEDGE = (1.0, 3.0)     # corner ledges: height, size
BOARD_T = 1.6
BOSS_H = 4.0                  # board clearance above the plate (solder joints, SMD parts)
BOSS_D = 5.0
SCREW_D = 1.8                 # M2 self-tapping
SLOT = 1.2                    # extra slot length per direction, for other hole spacings
HEADER_SLOT = (14.0, 4.5)     # pass-through for the pin header / cable, at the board's +y edge


def rounded_rect(w, h, r):
    sq = CrossSection.square((w - 2 * r, h - 2 * r), center=True)
    return sq.offset(r, quality=48)


def slot(length, d, h, along_x=True):
    """Vertical slot of width d, total length length + d, centred."""
    c = CrossSection.circle(d / 2, 32)
    a, b = c.translate((-length / 2, 0)), c.translate((length / 2, 0))
    shape = CrossSection.batch_hull([a, b])
    if not along_x:
        shape = shape.rotate(90)
    return shape.extrude(h)


def module_bosses(m):
    cx, cy = m["centre"]
    hx, hy = m["holes"]
    solid, holes = [], []

    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = cx + sx * hx / 2, cy + sy * hy / 2
            boss = CrossSection.batch_hull([CrossSection.circle(BOSS_D / 2, 40).translate((-SLOT / 2, 0)),
                                      CrossSection.circle(BOSS_D / 2, 40).translate((SLOT / 2, 0))])
            solid.append(boss.extrude(THICK + BOSS_H).translate((x, y, 0)))
            holes.append(slot(SLOT, SCREW_D, THICK + BOSS_H + 2).translate((x, y, -1)))
    # pin header / cable pass-through at the board's +y edge, inside the bosses
    hw, hh = HEADER_SLOT
    holes.append(Manifold.cube((hw, hh, THICK + 2), center=True).translate((cx, cy + hy / 2 - 3.5, THICK / 2)))
    return solid, holes


def module_pocket(m):
    cx, cy = m["centre"]
    bx, by = m["board"]
    ix, iy = bx + 2 * POCKET_GAP, by + 2 * POCKET_GAP
    rim_h = POCKET_LEDGE[0] + BOARD_T + 0.4
    outer = Manifold.cube((ix + 2 * POCKET_WALL, iy + 2 * POCKET_WALL, rim_h), center=True)
    inner = Manifold.cube((ix, iy, rim_h + 2), center=True)
    rim = (outer - inner).translate((cx, cy, THICK + rim_h / 2))
    solid = [rim]
    ledge_h, ledge = POCKET_LEDGE
    for sx in (-1, 1):
        for sy in (-1, 1):
            solid.append(Manifold.cube((ledge, ledge, ledge_h), center=True).translate(
                (cx + sx * (ix - ledge) / 2, cy + sy * (iy - ledge) / 2, THICK + ledge_h / 2)))
    # header slot along the +y edge, cable notch in the rim there, window under the board
    cut = [Manifold.cube((bx - 4.0, 4.0, THICK + 2), center=True).translate((cx, cy + by / 2 - 2.5, THICK / 2)),
           Manifold.cube((bx - 4.0, POCKET_WALL + 2, rim_h + 2), center=True).translate(
               (cx, cy + iy / 2 + POCKET_WALL / 2, THICK + rim_h / 2 + 0.6)),
           Manifold.cube((bx - 8.0, by - 9.0, THICK + 2), center=True).translate((cx, cy - 1.5, THICK / 2))]
    return solid, cut


def plate():
    w, h = PLATE
    base = rounded_rect(w, h, CORNER_R).extrude(THICK)
    solid, cut = [base], []
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * HAT_HOLES[0] / 2, sy * HAT_HOLES[1] / 2
            cut.append(Manifold.cylinder(THICK + 2, HAT_HOLE_D / 2, HAT_HOLE_D / 2, 32).translate((x, y, -1)))
    for s, c in (module_bosses(OLED), module_pocket(IMU)):
        solid += s
        cut += c
    # vent slots along the -y edge, between the standoff holes (warm air from the Pi's cooler)
    for i in range(-3, 4):
        cut.append(slot(8.0, 3.0, THICK + 2, along_x=False).translate((i * 6.0, -h / 2 + 9.0, -1)))
    body = solid[0]
    for s in solid[1:]:
        body = body + s
    for c in cut:
        body = body - c
    return body


def write_stl(manifold, path):
    mesh = manifold.to_mesh()
    verts = np.asarray(mesh.vert_properties)[:, :3]
    tris = np.asarray(mesh.tri_verts)
    with open(path, "wb") as f:
        f.write(b"picrawler top plate".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for t in tris:
            a, b, c = verts[t]
            n = np.cross(b - a, c - a)
            n = n / (np.linalg.norm(n) or 1.0)
            f.write(struct.pack("<12fH", *n, *a, *b, *c, 0))
    return len(tris)


def main():
    body = plate()
    path = os.path.join(HERE, "top_plate.stl")
    n = write_stl(body, path)
    lo, hi = body.bounding_box()[:3], body.bounding_box()[3:]
    print("wrote %s: %d triangles, %.1f x %.1f x %.1f mm, %.1f cm3"
          % (path, n, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], body.volume() / 1000))


if __name__ == "__main__":
    main()
