"""Frees an I2C bus whose data line a device holds low.

A read that breaks off in the middle of a byte leaves the chip waiting for the next clock with SDA
low, and every other device on that bus (servo controller, display) is cut off, until the power goes.
Clocking by hand lets the chip finish the byte and release the line (I2C specification, 3.1.16).
Seen on the robot on 2027-01-01 with the BNO085. Uses Raspberry Pi OS's `pinctrl`, needs the group gpio.
"""
import os
import re
import subprocess
import time

BUS_PINS = {1: (2, 3), 3: (27, 22)}     # bus: (SDA, SCL); 3 = the IMU's own, docs/wiring.md
LOOKS = 5                               # a busy bus has SDA low now and then, a stuck one always
CLOCKS = 18                             # two bytes, one more than needed
LINE = re.compile(r":\s*(\w+)\s+.*\|\s*(hi|lo)")


def pinctrl(*args):
    return subprocess.run(["pinctrl", *map(str, args)], capture_output=True, text=True, timeout=2, check=True).stdout


def line(pin, run=pinctrl):
    """(function, high) of a pin, like ("a3", True)."""
    found = LINE.search(run("get", pin))
    if not found:
        raise ValueError("pinctrl get %d not understood" % pin)
    return found.group(1), found.group(2) == "hi"


def stuck(bus, run=pinctrl, sleep=time.sleep):
    """SDA low and SCL high in every look: nobody clocks, somebody holds the data line."""
    sda, scl = BUS_PINS[bus]
    for _ in range(LOOKS):
        if line(sda, run)[1] or not line(scl, run)[1]:
            return False
        sleep(0.02)
    return True


def free(bus, run=pinctrl, sleep=time.sleep, exists=os.path.exists):
    """None if the bus was not stuck (or cannot be checked), else True if it is free again."""
    if bus not in BUS_PINS or not exists("/dev/i2c-%d" % bus):     # then the pins are somebody else's
        return None
    sda, scl = BUS_PINS[bus]
    try:
        if not stuck(bus, run, sleep):
            return None
        functions = line(sda, run)[0], line(scl, run)[0]
    except (OSError, ValueError, subprocess.SubprocessError):      # no pinctrl, not allowed
        return None

    def release(pin):
        run("set", pin, "ip", "pu")

    def low(pin):
        run("set", pin, "op", "dl")
    try:
        release(sda)
        for _ in range(CLOCKS):
            low(scl)
            release(scl)
        low(scl)                        # stop condition: SDA rises while SCL is high
        low(sda)
        release(scl)
        release(sda)
        return line(sda, run)[1]
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    finally:
        for pin, function in zip((sda, scl), functions):
            try:
                run("set", pin, "ip" if function == "op" else function, "pu")
            except (OSError, subprocess.SubprocessError):
                pass
