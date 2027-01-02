"""The battery's current and voltage from an INA226 module in the pack's plus wire (I2C), and a fake one.

Only the kernel's /dev/i2c-N is used. The current is calculated from the shunt
voltage here, so the chip's calibration and current registers stay unused.
Numbers from TI's datasheet SBOS547.
"""
import fcntl
import math
import os
import time

from services.common.presence import Absent

PROBE_EVERY_S = 30.0
I2C_SLAVE = 0x0703                  # linux/i2c-dev.h
ADDRESSES = (0x40, 0x41, 0x44, 0x45)     # the module's two solder jumpers; 0x4A and 0x4B belong to the IMU
CONFIG, SHUNT, BUS, MANUFACTURER = 0x00, 0x01, 0x02, 0xFE
TEXAS_INSTRUMENTS = 0x5449
# Continuous, shunt and bus 1.1 ms each, mean of 16: one value in 35 ms without a gap in between,
# so a servo's short peak is part of the mean instead of being missed.
SETTINGS = 0x4000 | 0b010 << 9 | 0b100 << 6 | 0b100 << 3 | 0b111
SHUNT_V, BUS_V = 2.5e-6, 1.25e-3    # per step
FULL_SCALE = 0x7FFF                 # 81.92 mV at the shunt
NO_BUS_V = 1.0                      # below it the module's VBS pin is not connected


class Registers:
    """16-bit registers of one chip, highest byte first."""

    def __init__(self, bus, address):
        self.fd = os.open("/dev/i2c-%d" % bus, os.O_RDWR)
        try:
            fcntl.ioctl(self.fd, I2C_SLAVE, address)
        except OSError:
            self.close()
            raise

    def read(self, register):
        os.write(self.fd, bytes([register]))
        return int.from_bytes(os.read(self.fd, 2), "big")

    def write(self, register, value):
        os.write(self.fd, bytes([register]) + value.to_bytes(2, "big"))

    def close(self):
        os.close(self.fd)


def candidates(cfg):
    """[(bus, address)] to look at, from [sensor] bus (int or list) and address ("auto" or one)."""
    buses = cfg.get("bus", 1)
    buses = buses if isinstance(buses, list) else [buses]
    address = cfg.get("address", "auto")
    addresses = ADDRESSES if str(address).lower() == "auto" else (int(str(address), 0),)
    return [(int(b), a) for b in buses for a in addresses]


class Ina226:
    """Looks for the module, wired or not. read() -> (amps, volts or None, whether the range was exceeded);
    amps > 0: the pack is being emptied."""

    retry_s = PROBE_EVERY_S

    def __init__(self, cfg, registers=Registers):
        self.cfg, self._registers = cfg, registers
        self.shunt_ohm = float(cfg.get("shunt_mohm", 2.0)) / 1000.0
        if self.shunt_ohm <= 0:
            raise ValueError("shunt_mohm must be above 0")
        self.sign = -1.0 if cfg.get("reversed", False) else 1.0
        self.max_a = FULL_SCALE * SHUNT_V / self.shunt_ohm
        self.chip = None

    def open(self):
        for bus, address in candidates(self.cfg):
            chip = None
            try:
                chip = self._registers(bus, address)
                if chip.read(MANUFACTURER) == TEXAS_INSTRUMENTS:
                    chip.write(CONFIG, SETTINGS)
                    self.chip = chip
                    print("sensor-current: INA226 on i2c-%d at 0x%02x, shunt %g mOhm, up to %.1f A"
                          % (bus, address, self.shunt_ohm * 1000, self.max_a), flush=True)
                    return self
            except OSError:
                pass                                # nobody there, or no such bus
            if chip is not None:
                chip.close()
        raise Absent("no INA226 on I2C")

    def check(self):
        """After a dip of its supply the chip measures again with other settings: put ours back."""
        if self.chip.read(CONFIG) != SETTINGS:
            self.chip.write(CONFIG, SETTINGS)

    def read(self):
        raw = self.chip.read(SHUNT)
        raw -= 0x10000 if raw & 0x8000 else 0
        volts = self.chip.read(BUS) * BUS_V
        return (self.sign * raw * SHUNT_V / self.shunt_ohm, volts if volts >= NO_BUS_V else None,
                abs(raw) >= FULL_SCALE)

    def close(self):
        if self.chip is not None:
            self.chip.close()
            self.chip = None


class FakeIna226:
    """0.6 A at rest, 2-3 A while "walking", every other ten seconds."""

    retry_s = PROBE_EVERY_S

    def __init__(self, clock=time.monotonic):
        self._clock = clock

    def open(self):
        return self

    def check(self):
        pass

    def read(self):
        t = self._clock()
        amps = 0.6 + (1.9 + 0.5 * math.sin(7 * t) if int(t / 10) % 2 else 0.0)
        return amps, 7.9 - 0.12 * amps, False

    def close(self):
        pass
