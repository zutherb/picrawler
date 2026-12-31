"""`picrawler test servos|ultrasonic`: check the wiring after moving the robot
to another board (Robot HAT <-> Fusion HAT+), with a map of what goes where.

The maps are pure functions (tests/test_cli.py); hardware is only opened in
run_servos/run_ultrasonic, as root, with the robot's own service stopped.
"""
import os
import subprocess
import sys
import time

from picrawler.picrawler import DIRECTION, Picrawler

from . import logic

# Picrawler.PIN_LIST in leg order: right front, left front, left rear, right rear
LEGS = [("RF", "right front"), ("LF", "left front"), ("LR", "left rear"), ("RR", "right rear")]
LEG_CHANNELS = {leg: Picrawler.PIN_LIST[3 * i:3 * i + 3] for i, (leg, _) in enumerate(LEGS)}
JOINT_NAMES = ("knee", "thigh", "hip")
JOINTS = ("joint 1 (knee)", "joint 2 (thigh)", "joint 3 (hip, swings the leg sideways)")
WIGGLE_DEG = 20
TRIG, ECHO = "D1", "D0"     # services/sensor_ultrasonic defaults (as wired on our robot)
# Robot HAT D0-D3 -> Pi GPIO -> Pi header pin; the Fusion HAT+ prints the GPIO
# numbers instead and orders its DIGITAL columns 22 27 4 17 from the left
DIGITAL_GPIO = {"D0": 17, "D1": 4, "D2": 27, "D3": 22}
# Pi GPIO -> 40-pin header pin
PI_PIN = {2: 3, 3: 5, 4: 7, 14: 8, 15: 10, 17: 11, 18: 12, 27: 13, 22: 15, 23: 16, 24: 18, 10: 19, 9: 21,
          25: 22, 11: 23, 8: 24, 7: 26, 0: 27, 1: 28, 5: 29, 6: 31, 12: 32, 13: 33, 19: 35, 16: 36, 26: 37,
          20: 38, 21: 40}
# GPIOs the Fusion HAT+ uses itself (docs/wiring.md): I2S audio, power-off detect
FUSION_RESERVED = {18: "I2S audio", 19: "I2S audio", 20: "I2S audio", 21: "I2S audio", 26: "power-off detect"}
FUSION_DIGITAL = (22, 27, 4, 17)
ORDINAL = ("1st", "2nd", "3rd", "4th")


def channel_info(channel):
    """(leg code, leg name, joint index 0-2) of a servo channel."""
    for leg, name in LEGS:
        if channel in LEG_CHANNELS[leg]:
            return leg, name, LEG_CHANNELS[leg].index(channel)
    raise ValueError("channel %r is not one of the crawler's servos" % (channel,))


def _mark(text, color):
    """(shown text, visible width): reverse video on a terminal, else [brackets]."""
    shown = logic.paint(" %s " % text, "mark", True) if color else "[%s]" % text
    return shown, len(text) + 2


def _channels_text(leg, active, color):
    parts, width = [], 2 * (len(LEG_CHANNELS[leg]) - 1)
    for ch, joint in zip(LEG_CHANNELS[leg], JOINT_NAMES):
        label = "%d %s" % (ch, joint)
        text, w = _mark(label, color) if ch == active else (label, len(label))
        parts.append(text)
        width += w
    return ", ".join(parts), width


def _title_text(leg, active, color):
    text = "%s (%s)" % (dict(LEGS)[leg], leg)
    return _mark(text, color) if active in LEG_CHANNELS[leg] else (text, len(text))


def servo_map(active=None, color=False):
    """The crawler from above with each leg's channels and joints; `active` is marked."""
    def pair(render, left, right, gap=37):
        ltext, lwidth = render(left, active, color)
        rtext, _ = render(right, active, color)
        return "      " + ltext + " " * max(1, gap - lwidth) + rtext

    def leg_line(left, right):
        return pair(_channels_text, left, right)

    def title_line(left, right):
        return pair(_title_text, left, right)

    return "\n".join([
        "                     FRONT (head, ultrasonic)",
        "",
        title_line("LF", "RF"),
        leg_line("LF", "RF"),
        "               \\                              /",
        "                \\     +----------------+     /",
        "                 -----|                |-----",
        "                      |    Pi + HAT    |",
        "                 -----|                |-----",
        "                /     +----------------+     \\",
        "               /                              \\",
        title_line("LR", "RR"),
        leg_line("LR", "RR"),
        "",
        "                          REAR",
    ])


def _gpio(pin):
    """Pi GPIO of "D1", "4" or 4; ValueError for anything else."""
    from picrawler.board import digital_pin
    gpio = digital_pin(pin)
    if gpio not in PI_PIN:
        raise ValueError("GPIO%d is not on the Pi's header" % gpio)
    return gpio


def _robot_hat(pin):
    """Robot HAT label of a pin: D0-D3, or the bare GPIO (not on its DIGITAL header)."""
    gpio = _gpio(pin)
    names = [name for name, g in DIGITAL_GPIO.items() if g == gpio]
    return names[0] if names else "GPIO%d" % gpio


def _fusion_digital(pin):
    gpio = _gpio(pin)
    if gpio in FUSION_DIGITAL:
        return gpio, "DIGITAL %d (%s column)" % (gpio, ORDINAL[FUSION_DIGITAL.index(gpio)])
    return gpio, "GPIO%d (not on DIGITAL)" % gpio


def _supply_column(trig, echo):
    """The DIGITAL column whose 3V3 and GND rows feed the module: ECHO's, else TRIG's, else None."""
    for pin in (echo, trig):
        if _gpio(pin) in FUSION_DIGITAL:
            return _gpio(pin)
    return None


def pin_warnings(trig=TRIG, echo=ECHO):
    """Lines about pins the Fusion HAT+ needs for itself."""
    return ["Warning: %s on GPIO%d, which the Fusion HAT+ uses (%s). Move it to DIGITAL 22, 27, 4 or 17."
            % (name, _gpio(pin), FUSION_RESERVED[_gpio(pin)])
            for name, pin in (("TRIG", trig), ("ECHO", echo)) if _gpio(pin) in FUSION_RESERVED]


def board_map(trig=TRIG, echo=ECHO):
    """Where each plug goes on the other board (labels and layout as printed on the boards)."""
    rows = [("servo 0-11", "PWM header, same number", "PWM column left of the speaker,"),
            ("", "", "11 at the top, 0 at the bottom; plug"),
            ("", "", "sideways: SIG left, GND (brown) right")]
    for name, pin in (("TRIG", trig), ("ECHO", echo)):
        rows.append(("ultrasonic " + name, "DIGITAL %s, SIG" % _robot_hat(pin), _fusion_digital(pin)[1] + ", SIG"))
    column, robot = _supply_column(trig, echo), _robot_hat(echo)
    rows += [("ultrasonic VCC", "DIGITAL %s, 3V3 row" % robot,
              "DIGITAL %d, 3V3 row" % column if column else "3V3, Pi pin 1"),
             ("ultrasonic GND", "DIGITAL %s, GND row" % robot,
              "DIGITAL %d, - row" % column if column else "GND, Pi pin 6")]
    lines = ["%-16s %-36s %s" % ("plug", "Robot HAT V4", "Fusion HAT+"), "-" * 92]
    lines += ["%-16s %-36s %s" % row for row in rows]
    lines.append("Same servo channel number on both boards. The Fusion HAT+ prints GPIO numbers on its")
    lines.append("DIGITAL header (22 27 4 17 from the left), not D0-D3. The 3V3 and GND rows are shared.")
    return "\n".join(lines)


def ultrasonic_map(trig=TRIG, echo=ECHO):
    def row(name, pin):
        gpio, fusion = _fusion_digital(pin)
        return " | %-4s -------+------- %-6s SIG ---------- %-27s -- GPIO%d, pin %d" % (
            name, _robot_hat(pin), fusion.replace("DIGITAL ", "") + " SIG", gpio, PI_PIN[gpio])
    column, robot = _supply_column(trig, echo), _robot_hat(echo)
    return "\n".join([
        " ultrasonic module      Robot HAT V4         Fusion HAT+                      Pi",
        " +-------------+",
        " | VCC  -------+------- %-6s 3V3 ---------- %-27s -- 3.3 V" % (robot, "%d 3V3" % column if column else "3V3"),
        row("TRIG", trig),
        row("ECHO", echo),
        " | GND  -------+------- %-6s GND ---------- %-27s -- GND" % (robot, "%d -" % column if column else "GND"),
        " +-------------+",
    ] + pin_warnings(trig, echo))


def distance_bar(cm, width=40, max_cm=200.0):
    if cm is None or cm <= 0:
        return "no echo"
    filled = int(min(cm, max_cm) / max_cm * width)
    return "%6.1f cm |%s%s|" % (cm, "#" * filled, " " * (width - filled))


# --- hardware (root) ---

def _as_root(argv):
    if os.geteuid() != 0:
        os.execvp("sudo", ["sudo", sys.executable, "-m", "services.cli"] + list(argv))


def offsets_file(unit="picrawler-body.service"):
    """The calibration file of the user the body runs as (~/.config/.picrawler.config)."""
    import pwd
    user = subprocess.run(["systemctl", "show", "-p", "User", "--value", unit],
                          capture_output=True, text=True).stdout.strip() or "root"
    try:
        home = pwd.getpwnam(user).pw_dir
    except KeyError:
        home = os.path.expanduser("~")
    return os.path.join(home, ".config", ".picrawler.config")


def _unit_active(unit):
    return subprocess.call(["systemctl", "is-active", "-q", unit]) == 0


class _Paused:
    """Stop a service for the test and start it again afterwards (if it ran)."""

    def __init__(self, unit):
        self.unit, self.was_active = unit, False

    def __enter__(self):
        self.was_active = _unit_active(self.unit)
        if self.was_active:
            print("stopping %s for the test ..." % self.unit)
            subprocess.call(["systemctl", "stop", self.unit])
        return self

    def __exit__(self, *exc):
        if self.was_active:
            print("starting %s again" % self.unit)
            subprocess.call(["systemctl", "start", self.unit])


def run_servos(args, argv):
    from picrawler import board as boards
    from .term import RawKeys
    _as_root(argv)
    color = sys.stdout.isatty()
    order = [args.channel] if args.channel is not None else list(Picrawler.PIN_LIST)
    print(board_map())
    print("\nLift the robot so the legs hang free, battery on. Each servo goes to its")
    print("calibrated centre, swings %d degrees and back. Enter/space: next, r: again," % WIGGLE_DEG)
    print("b: back, q: quit.")
    input("Press Enter to start ")
    with _Paused("picrawler-body.service"):
        found = boards.resolve(args.board)
        print("board: %s (%s)" % (found.board, found.describe()))
        driver = boards.open_driver(found.board, list(range(12)))
        path = offsets_file()
        offsets = boards.OffsetStore(path, "picrawler", 12).load()
        print("calibration offsets: %s" % path)
        i = 0
        with RawKeys() as keys:
            while 0 <= i < len(order):
                ch = order[i]
                leg, name, joint = channel_info(ch)
                print("\033[2J\033[H" if color else "\n")
                print(servo_map(ch, color))
                print("\nchannel %d: %s (%s), %s" % (ch, name, leg, JOINTS[joint]))
                idx = Picrawler.PIN_LIST.index(ch)
                centre = DIRECTION[idx] * offsets[idx]     # as ServoBank._raw at angle 0
                for angle in (centre, centre + WIGGLE_DEG, centre):
                    driver.write(ch, angle)
                    time.sleep(0.5)
                key = None
                while key not in ("\n", " ", "r", "b", "q", "ctrl-c", "esc"):
                    key = keys.read_key(0.5)
                if key in ("q", "ctrl-c", "esc"):
                    break
                i += {"r": 0, "b": -1}.get(key, 1)
                i = max(i, 0)
    print("done")


def run_ultrasonic(args, argv):
    from services.sensor_ultrasonic.sonar import RealSonar, valid
    _as_root(argv)
    print(ultrasonic_map(args.trig, args.echo))
    print("\nHold a hand 10-50 cm in front of the sensor. Ctrl-C ends.\n")
    good = total = 0
    with _Paused("picrawler-sensor@ultrasonic.service"):
        sonar = RealSonar(args.trig, args.echo)
        try:
            for _ in range(args.count):
                cm = sonar.read()
                ok = valid(cm)
                good, total = good + ok, total + 1
                print(distance_bar(cm if ok else None), flush=True)
                time.sleep(0.3)
        except KeyboardInterrupt:
            pass
    print("\n%d of %d readings had an echo." % (good, total))
    if total and good == 0:
        print("No echo at all: TRIG/ECHO swapped, wrong header, or no supply (check VCC and GND).")
