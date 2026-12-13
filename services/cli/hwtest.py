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
JOINTS = ("joint 1", "joint 2", "joint 3 (hip, swings the leg sideways)")
WIGGLE_DEG = 20
TRIG, ECHO = "D2", "D3"     # services/sensor_ultrasonic defaults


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
    parts, width = [], len("Channels ") + 2 * (len(LEG_CHANNELS[leg]) - 1)
    for ch in LEG_CHANNELS[leg]:
        text, w = _mark(str(ch), color) if ch == active else (str(ch), len(str(ch)))
        parts.append(text)
        width += w
    return "Channels " + ", ".join(parts), width


def _title_text(leg, active, color):
    text = "%s (%s)" % (dict(LEGS)[leg], leg)
    return _mark(text, color) if active in LEG_CHANNELS[leg] else (text, len(text))


def servo_map(active=None, color=False):
    """The crawler from above with each leg's channels; `active` is marked."""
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


def board_map():
    """Where each plug goes on the other board (labels and layout as printed on the boards)."""
    rows = [("servo 0-11", "PWM row, bottom left; plug upright,", "PWM column left of the speaker,"),
            ("", "SIG top, GND (brown) bottom", "11 at the top, 0 at the bottom; plug"),
            ("", "", "sideways: SIG left, GND (brown) right"),
            ("ultrasonic TRIG", "DIGITAL 2 (D2), SIG", "DIGITAL 27 (2nd column), SIG"),
            ("ultrasonic ECHO", "DIGITAL 3 (D3), SIG", "DIGITAL 22 (1st column), SIG"),
            ("ultrasonic VCC", "DIGITAL, 3V3 row", "DIGITAL, 3V3 row"),
            ("ultrasonic GND", "DIGITAL, GND row", "DIGITAL, - row")]
    lines = ["%-16s %-36s %s" % ("plug", "Robot HAT V4", "Fusion HAT+"), "-" * 92]
    lines += ["%-16s %-36s %s" % row for row in rows]
    lines.append("Same channel number on both boards. Fusion HAT+ DIGITAL reads 22 27 4 17 from the left:")
    lines.append("TRIG and ECHO swap places compared to D2/D3.")
    return "\n".join(lines)


def ultrasonic_map():
    return "\n".join([
        " ultrasonic module      Robot HAT V4        Fusion HAT+          Pi",
        " +-------------+",
        " | VCC  -------+------- DIGITAL 3V3 ------- DIGITAL 3V3 ------- 3.3 V",
        " | TRIG -------+------- D2 SIG ------------ 27 SIG (2nd col.) -- GPIO27, pin 13",
        " | ECHO -------+------- D3 SIG ------------ 22 SIG (1st col.) -- GPIO22, pin 15",
        " | GND  -------+------- DIGITAL GND ------- DIGITAL - --------- GND",
        " +-------------+",
    ])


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
    from services.sensor_ultrasonic.__main__ import RealSonar, valid
    _as_root(argv)
    print(ultrasonic_map())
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
