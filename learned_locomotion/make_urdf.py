"""Write learned_locomotion/picrawler.urdf from a parts list.

    python -m learned_locomotion.make_urdf            # rewrites picrawler.urdf next to this file

The leg chain is fixed by picrawler/kinematics.py (coxa C=33, femur A=48,
tibia B=78 mm, hips on a 77 mm square). Everything else is an estimate
until the robot is weighed: parts are boxes with a mass, a size and a
centre in the body frame (x right, y forward, z up, origin in the hip
plane). The torso is one rigid link, so its parts are summed into one
mass, centre of mass and inertia; each part still gets its own visual.

Masses (grams), build of 2026-12: Pi 5 with the stock active cooler,
Fusion HAT+ on top, Dual NVMe Raft with the Hailo-10H and an NVMe below
the Pi, the 7.4 V 2000 mAh pack under the Raft, OLED and IMU on top,
camera (Camera Module 3 wide) and ultrasonic in the head. Servos after
SunFounder's SF006 datasheet: 13.5 g, 0.17 s/60 deg, 2.2 kgf*cm dynamic,
5 kgf*cm stall. The whole robot weighs 680 g (on a scale, 2026-12); what the
listed parts lack to that is in standoffs_cables. Replace TORSO_PARTS masses
with weighed ones when known.
"""
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "picrawler.urdf")

COXA, FEMUR, TIBIA = 0.033, 0.048, 0.078
HIP_HALF = 0.0385
SERVO_G = 0.0135
# Effort is between the datasheet's dynamic load (0.22 Nm) and stall (0.49 Nm);
# sim_env randomizes it per episode around this value.
SERVO_EFFORT_NM = 0.40
SERVO_SPEED = 6.2              # rad/s, 0.17 s / 60 deg

WHITE = "0.92 0.92 0.90 1"
BLACK = "0.10 0.10 0.11 1"
PCB = "0.13 0.40 0.22 1"
BLUE = "0.15 0.35 0.75 1"
METAL = "0.70 0.72 0.75 1"
SERVO = "0.12 0.13 0.15 1"
AMBER = "1.0 0.69 0.13 1"

# name, mass kg, size (x, y, z) m, centre (x, y, z) m, colour or None (no visual)
TORSO_PARTS = [
    ("frame_plates", 0.060, (0.095, 0.100, 0.006), (0.0, 0.0, 0.010), WHITE),
    ("frame_bottom", 0.000, (0.085, 0.090, 0.004), (0.0, 0.0, -0.012), WHITE),
    ("hip_servos", 4 * SERVO_G, (0.077, 0.077, 0.020), (0.0, 0.0, 0.0), None),
    ("battery", 0.110, (0.042, 0.075, 0.025), (0.0, -0.008, 0.026), BLACK),
    ("raft_hailo_nvme", 0.045, (0.056, 0.085, 0.012), (0.0, 0.0, 0.047), PCB),
    ("hailo_heatsink", 0.000, (0.022, 0.050, 0.006), (0.0, -0.010, 0.055), METAL),
    ("pi5_cooler", 0.064, (0.056, 0.085, 0.020), (0.0, 0.0, 0.066), PCB),
    ("fusion_hat", 0.025, (0.056, 0.065, 0.010), (0.0, 0.010, 0.082), BLUE),
    ("oled_imu", 0.010, (0.030, 0.026, 0.006), (0.0, 0.015, 0.090), BLACK),
    ("standoffs_cables", 0.054, (0.050, 0.070, 0.060), (0.0, 0.0, 0.045), None),
    ("ultrasonic", 0.020, (0.046, 0.016, 0.021), (0.0, 0.058, 0.002), BLUE),
    ("camera", 0.010, (0.025, 0.010, 0.024), (0.0, 0.060, 0.026), BLACK),
]
# the torso's collision boxes: frame and the stack above it
TORSO_COLLISION = [((0.095, 0.100, 0.030), (0.0, 0.0, 0.0)), ((0.058, 0.088, 0.070), (0.0, 0.0, 0.050))]

LEGS = [("rf", 1, 1), ("lf", -1, 1), ("lr", -1, -1), ("rr", 1, -1)]
# per leg link: parts along the link's x axis (towards the foot)
COXA_PARTS = [("femur_servo", SERVO_G + 0.006, (0.030, 0.024, 0.014), (0.018, 0.0, 0.0), SERVO)]
FEMUR_PARTS = [("femur_bar", 0.010, (0.048, 0.014, 0.010), (0.024, 0.0, 0.0), WHITE)]
TIBIA_PARTS = [("knee_servo", SERVO_G, (0.024, 0.014, 0.030), (0.008, 0.0, 0.0), SERVO),
               ("tibia_shell", 0.012, (0.060, 0.016, 0.016), (0.045, 0.0, 0.0), WHITE)]
FOOT_RADIUS = 0.004            # hard plastic tip


def box_inertia(m, size):
    x, y, z = size
    return np.diag([m * (y * y + z * z), m * (x * x + z * z), m * (x * x + y * y)]) / 12.0


def combine(parts):
    """Total mass, centre of mass and inertia about it."""
    mass = sum(p[1] for p in parts)
    com = sum(p[1] * np.array(p[3]) for p in parts) / mass
    inertia = np.zeros((3, 3))
    for _, m, size, centre, _ in parts:
        d = np.array(centre) - com
        inertia += box_inertia(m, size) + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return mass, com, inertia


def xyz(v):
    return " ".join("%.4f" % c for c in v)


def inertial(parts, min_mass=1e-3):
    mass, com, i = combine(parts)
    return ('    <inertial>\n      <origin xyz="%s"/>\n      <mass value="%.4f"/>\n'
            '      <inertia ixx="%.3e" ixy="%.3e" ixz="%.3e" iyy="%.3e" iyz="%.3e" izz="%.3e"/>\n    </inertial>\n'
            % (xyz(com), max(min_mass, mass), i[0, 0], i[0, 1], i[0, 2], i[1, 1], i[1, 2], i[2, 2]))


def visuals(parts):
    out = []
    for name, _, size, centre, colour in parts:
        if colour is None:
            continue
        out.append('    <visual name="%s">\n      <origin xyz="%s"/>\n      <geometry><box size="%s"/></geometry>\n'
                   '      <material name="%s"><color rgba="%s"/></material>\n    </visual>\n'
                   % (name, xyz(centre), xyz(size), name, colour))
    return "".join(out)


def link(name, parts, collisions):
    col = "".join('    <collision>\n      <origin xyz="%s"/>\n      <geometry><box size="%s"/></geometry>\n    </collision>\n'
                  % (xyz(c), xyz(s)) for s, c in collisions)
    return '  <link name="%s">\n%s%s%s  </link>\n' % (name, inertial(parts), visuals(parts), col)


def joint(name, parent, child, origin, rpy, axis, lower, upper):
    return ('  <joint name="%s" type="revolute">\n    <parent link="%s"/>\n    <child link="%s"/>\n'
            '    <origin xyz="%s" rpy="%s"/>\n    <axis xyz="%s"/>\n'
            '    <limit lower="%.4f" upper="%.4f" effort="%.2f" velocity="%.2f"/>\n'
            '    <dynamics damping="0.01" friction="0.005"/>\n  </joint>\n'
            % (name, parent, child, xyz(origin), xyz(rpy), axis, lower, upper, SERVO_EFFORT_NM, SERVO_SPEED))


def leg(prefix, sx, sy):
    yaw = math.atan2(sy, sx)
    out = [joint(prefix + "_hip", "torso", prefix + "_coxa", (sx * HIP_HALF, sy * HIP_HALF, 0), (0, 0, yaw),
                 "0 0 1", -math.radians(60), math.radians(60)),
           link(prefix + "_coxa", COXA_PARTS, [((0.030, 0.024, 0.014), (0.018, 0, 0))]),
           joint(prefix + "_femur", prefix + "_coxa", prefix + "_femur", (COXA, 0, 0), (0, 0, 0),
                 "0 -1 0", 0.0, math.radians(100)),
           link(prefix + "_femur", FEMUR_PARTS, [((0.048, 0.014, 0.010), (0.024, 0, 0))]),
           joint(prefix + "_knee", prefix + "_femur", prefix + "_tibia", (FEMUR, 0, 0), (0, 0, 0),
                 "0 1 0", 0.0, math.pi),
           link(prefix + "_tibia", TIBIA_PARTS, [((0.060, 0.016, 0.016), (0.045, 0, 0))]),
           '  <link name="%s_foot">\n%s    <visual>\n      <geometry><sphere radius="%.3f"/></geometry>\n'
           '      <material name="tip"><color rgba="%s"/></material>\n    </visual>\n'
           '    <collision>\n      <geometry><sphere radius="%.3f"/></geometry>\n    </collision>\n  </link>\n'
           % (prefix, inertial([("tip", 0.002, (0.008, 0.008, 0.008), (0, 0, 0), None)], 0.002),
              FOOT_RADIUS, WHITE, FOOT_RADIUS),
           '  <joint name="%s_foot_fixed" type="fixed">\n    <parent link="%s_tibia"/>\n    <child link="%s_foot"/>\n'
           '    <origin xyz="%.3f 0 0"/>\n  </joint>\n' % (prefix, prefix, prefix, TIBIA)]
    return "".join(out)


def urdf():
    head = ('<?xml version="1.0"?>\n<!-- Generated by learned_locomotion/make_urdf.py, do not edit. Units m / kg.\n'
            '     Body frame: x right, y forward, z up. Joint zero: leg on its diagonal, femur\n'
            '     horizontal, tibia in line with the femur. See learned_locomotion/common.py joint_angles(). -->\n'
            '<robot name="picrawler">\n')
    torso_parts = [p if p[1] > 0 else (p[0], 1e-6) + p[2:] for p in TORSO_PARTS]
    camera = ('  <link name="camera_lens">\n%s  </link>\n  <joint name="camera_mount" type="fixed">\n'
              '    <parent link="torso"/>\n    <child link="camera_lens"/>\n    <origin xyz="0 0.066 0.026"/>\n  </joint>\n'
              % inertial([("lens", 1e-4, (0.005, 0.005, 0.005), (0, 0, 0), None)], 1e-4))
    return head + link("torso", torso_parts, TORSO_COLLISION) + camera + "".join(leg(*l) for l in LEGS) + "</robot>\n"


def total_mass():
    legs = sum(p[1] for p in COXA_PARTS + FEMUR_PARTS + TIBIA_PARTS) + 0.002
    return sum(p[1] for p in TORSO_PARTS) + 4 * legs


def main():
    with open(OUT, "w") as f:
        f.write(urdf())
    mass, com, _ = combine(TORSO_PARTS)
    print("wrote %s: robot %.0f g, torso %.0f g, torso centre of mass %s mm"
          % (OUT, total_mass() * 1000, mass * 1000, np.round(com * 1000, 1)))


if __name__ == "__main__":
    main()
