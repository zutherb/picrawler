"""The crawler's ultrasonic sensor on the servo board's digital pins, and a fake one."""
import math
import time

MAX_CM = 400.0


class RealSonar:
    def __init__(self, trig="D1", echo="D0", timeout=0.02):
        # D0-D3 are the same Pi GPIOs on the Robot HAT and the Fusion HAT+;
        # robot_hat's Pin/Ultrasonic only use lgpio here, not the HAT's MCU
        from robot_hat import Pin, Ultrasonic
        from picrawler.board import digital_pin
        self._sonar = Ultrasonic(Pin(digital_pin(trig)), Pin(digital_pin(echo)), timeout=timeout)

    def read(self):
        # One attempt per tick: robot_hat busy-waits on the echo pin, and its
        # default of 10 retries kept a whole core at ~90 % whenever echoes
        # were lost (the Pi 5 reached 94 C and dropped its NVMe). A missed
        # reading is skipped; the next tick comes 1/rate_hz later anyway.
        return self._sonar.read(times=1)


class FakeSonar:
    """Slowly approaches an obstacle and backs off again (for testing)."""

    def __init__(self):
        self._t0 = time.monotonic()

    def read(self):
        t = time.monotonic() - self._t0
        return 40 + 30 * math.sin(t / 3)


def valid(cm):
    # robot_hat returns -1/-2 on timeouts; very large values are echoes lost.
    return isinstance(cm, (int, float)) and 0 < cm <= MAX_CM


class Sonar:
    """The sonar as the service reads it: (cm or None, no zones)."""

    def __init__(self, device):
        self.device = device

    def read(self):
        cm = self.device.read()
        return (round(float(cm), 1) if valid(cm) else None), None
