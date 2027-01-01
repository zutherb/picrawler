"""The robot's own magnetic field (mag_offset_ut) from a recording of record.py; needs numpy.

    python3 fit_offset.py turn.log [--mount 90] [--offset X Y Z]      mount and offset as set while recording

A field that turns with the robot and one that stays with the room: R(measured - offset) = earth, least squares.
"""
import argparse

import numpy as np


def rotation(roll, pitch, yaw):
    (cr, cp, cy), (sr, sp, sy) = np.cos((roll, pitch, yaw)), np.sin((roll, pitch, yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("log")
    parser.add_argument("--mount", type=float, default=0.0)
    parser.add_argument("--offset", type=float, nargs=3, default=(0.0, 0.0, 0.0))
    args = parser.parse_args()
    with open(args.log, encoding="utf-8") as f:
        rows = [line.split()[1:8] for line in f if len(line.split()) == 9 and "None" not in line]
    roll, pitch, yaw, _, north, field, dip = np.array(rows, float).T
    angles, north, dip = np.radians(np.stack([roll, pitch, yaw], 1)), np.radians(north), np.radians(dip)
    turned = np.array([rotation(*a) for a in angles])
    world = np.stack([field * np.cos(dip) * np.cos(north), field * np.cos(dip) * np.sin(north), -field * np.sin(dip)], 1)
    body = np.einsum("nji,nj->ni", turned, world)
    chip = body @ rotation(0.0, 0.0, np.radians(args.mount)) + np.array(args.offset)
    turned = turned @ rotation(0.0, 0.0, np.radians(args.mount))
    keep = [0]                                  # one reading every 4 degrees, so that resting does not count more
    for i in range(1, len(chip)):
        cos = [(np.trace(turned[i].T @ turned[j]) - 1) / 2 for j in keep[-40:]]
        if np.degrees(np.arccos(np.clip(cos, -1, 1))).min() > 4:
            keep.append(i)
    keep = np.array(keep)
    for _ in range(3):
        a = np.concatenate([np.concatenate([turned[i], np.eye(3)], 1) for i in keep])
        solution = np.linalg.lstsq(a, np.concatenate([turned[i] @ chip[i] for i in keep]), rcond=None)[0]
        offset, earth = solution[:3], solution[3:]
        rest = np.array([np.linalg.norm(turned[i] @ (chip[i] - offset) - earth) for i in keep])
        keep = keep[rest < max(3 * np.median(rest), 5.0)]
    print("%d positions, mag_offset_ut: [%.1f, %.1f, %.1f]" % (len(keep), *offset))
    print("left over: %.1f uT, dip %.1f deg (Germany: 49, 66); unexplained %.1f uT"
          % (np.linalg.norm(earth), np.degrees(np.arctan2(-earth[2], np.hypot(*earth[:2]))), np.median(rest)))


if __name__ == "__main__":
    main()
