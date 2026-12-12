"""Which servo board sits on the Pi, and its servos.

Two SunFounder boards drive the PiCrawler's 12 servos:

    robot_hat   Robot HAT (v4/v5): MCU at I2C 0x14, servos through the
                robot_hat library, 5 V / 3 A for the Pi and the servos
    fusion_hat  Fusion HAT+: MCU at I2C 0x17 behind a kernel driver (DKMS,
                overlay sunfounder-fusionhat) that exposes the PWM channels
                in sysfs, 5 V / 5 A

detect() finds the board without moving anything, cheapest first:

    1. the HAT EEPROM (/proc/device-tree/hat*/product_id): Fusion HAT+
       0x0774, Robot HAT v5 0x076e (the v4 has no EEPROM)
    2. the Fusion HAT+ driver's sysfs directory
    3. an I2C probe of 0x17 and 0x14 (a Fusion HAT+ found here has no
       driver loaded: servos will not work until it is installed)

Nothing found usually means the board has no power (no battery: the
Robot HAT then does not even answer on I2C). The caller reports that
instead of guessing.

ServoBank replaces robot_hat.Robot for the crawler: same offsets file
(~/.config/.picrawler.config, "picrawler_servo_offset_list = [...]"), same
interpolation in servo_move (10 ms steps, at most 428 deg/s), and both
boards map -90..90 deg to 500..2500 us, so a calibration carries over.
Unlike robot_hat, the start-up writes already honour `direction`, so a
reversed servo does not twitch by twice its offset at the first move.
"""
import errno
import glob
import os
import time

ROBOT_HAT = "robot_hat"
FUSION_HAT = "fusion_hat"
BOARDS = (ROBOT_HAT, FUSION_HAT)

ROBOT_HAT_ADDR = 0x14
FUSION_HAT_ADDR = 0x17
PRODUCT_IDS = {0x0774: FUSION_HAT, 0x076E: ROBOT_HAT}

FUSION_SYSFS = "/sys/class/fusion_hat/fusion_hat"
FUSION_BATTERY = "/sys/class/power_supply/fusion-hat"
DEVICE_TREE = "/proc/device-tree"

# The 3-pin digital headers carry the same Pi GPIOs on both boards
# (Robot HAT names D0-D3); the Fusion HAT+ has no named pins of its own.
DIGITAL_GPIO = {"D0": 17, "D1": 4, "D2": 27, "D3": 22}

MIN_PW, MAX_PW, PERIOD_US = 500, 2500, 20000


class BoardError(RuntimeError):
    pass


class Detection:
    """board: ROBOT_HAT, FUSION_HAT or None; how: what told us; note: a warning or ''."""

    def __init__(self, board, how, note=""):
        self.board, self.how, self.note = board, how, note

    def __repr__(self):
        return "Detection(%r, %r%s)" % (self.board, self.how, ", %r" % self.note if self.note else "")

    def describe(self):
        if self.board is None:
            return "no servo board found (%s)" % self.how
        return "%s (%s)%s" % (self.board, self.how, ": " + self.note if self.note else "")


def _read(path):
    try:
        with open(path, "rb") as f:
            return f.read().rstrip(b"\0\n").decode("ascii", "replace").strip()
    except OSError:
        return None


def from_eeprom(device_tree=DEVICE_TREE):
    """Board named by a HAT EEPROM, or None."""
    for hat in sorted(glob.glob(os.path.join(device_tree, "hat*"))):
        raw = _read(os.path.join(hat, "product_id"))
        try:
            product = int(raw, 16) if raw else None
        except ValueError:
            product = None
        if product in PRODUCT_IDS:
            return PRODUCT_IDS[product]
        uuid = (_read(os.path.join(hat, "uuid")) or "").lower()
        for pid, board in PRODUCT_IDS.items():         # uuid "9daeea78-0000-0774-..."
            if "-%04x-" % pid in uuid:
                return board
    return None


def i2c_present(addr, bus=1):
    """True if a device answers at addr on /dev/i2c-<bus>; also True when a
    kernel driver holds the address (EBUSY). None if the bus cannot be opened."""
    import fcntl
    I2C_SLAVE = 0x0703
    try:
        fd = os.open("/dev/i2c-%d" % bus, os.O_RDWR)
    except OSError:
        return None
    try:
        try:
            fcntl.ioctl(fd, I2C_SLAVE, addr)
        except OSError as e:
            return e.errno == errno.EBUSY
        try:
            os.read(fd, 1)
            return True
        except OSError:
            return False
    finally:
        os.close(fd)


def detect(device_tree=DEVICE_TREE, fusion_sysfs=FUSION_SYSFS, probe=i2c_present):
    board = from_eeprom(device_tree)
    if board == FUSION_HAT and not os.path.isdir(fusion_sysfs):
        return Detection(board, "HAT EEPROM", "Fusion HAT+ driver not loaded (overlay sunfounder-fusionhat, DKMS)")
    if board:
        return Detection(board, "HAT EEPROM")
    if os.path.isdir(fusion_sysfs):
        return Detection(FUSION_HAT, "driver sysfs")
    fusion, robot = probe(FUSION_HAT_ADDR), probe(ROBOT_HAT_ADDR)
    if fusion:
        return Detection(FUSION_HAT, "I2C 0x17", "Fusion HAT+ driver not loaded (overlay sunfounder-fusionhat, DKMS)")
    if robot:
        return Detection(ROBOT_HAT, "I2C 0x14")
    if fusion is None and robot is None:
        return Detection(None, "I2C bus 1 not available")
    return Detection(None, "nothing at I2C 0x14 or 0x17: battery in and switched on?")


def resolve(setting="auto", **kwargs):
    """The board to use: a fixed setting, or what detect() finds. Raises BoardError."""
    setting = (setting or "auto").lower()
    if setting in BOARDS:
        return Detection(setting, "config")
    if setting != "auto":
        raise BoardError("board must be auto, %s, not %r" % (", ".join(BOARDS), setting))
    found = detect(**kwargs)
    if found.board is None:
        raise BoardError(found.describe())
    return found


def digital_pin(name):
    """Pi GPIO number of a digital header pin ("D2" or 27)."""
    if isinstance(name, int):
        return name
    text = str(name).strip().upper()
    if text in DIGITAL_GPIO:
        return DIGITAL_GPIO[text]
    if text.isdigit():
        return int(text)
    raise ValueError("unknown digital pin %r (D0-D3 or a GPIO number)" % (name,))


# --- servo drivers: raw angle in, nothing else ---

def pulse_us(angle):
    angle = max(-90.0, min(90.0, float(angle)))
    return int(MIN_PW + (angle + 90.0) / 180.0 * (MAX_PW - MIN_PW))


class RobotHatServos:
    """Servos on the Robot HAT through the robot_hat library."""

    def __init__(self, channels):
        from robot_hat import Servo, utils
        utils.reset_mcu()             # an MCU stuck mid-transfer answers again
        time.sleep(0.2)
        self._servos = [Servo(ch) for ch in channels]

    def write(self, index, angle):
        self._servos[index].angle(angle)


class FusionHatServos:
    """Servos on the Fusion HAT+ through its driver's sysfs PWM files."""

    def __init__(self, channels, root=FUSION_SYSFS):
        self._dirs = [os.path.join(root, "pwm", "pwm%d" % ch) for ch in channels]
        for d in self._dirs:
            if not os.path.isdir(d):
                raise BoardError("%s missing: is the Fusion HAT+ driver loaded?" % d)
            self._put(d, "enable", 1)
            self._put(d, "period", PERIOD_US)

    @staticmethod
    def _put(folder, name, value):
        with open(os.path.join(folder, name), "w") as f:
            f.write(str(value))

    def write(self, index, angle):
        self._put(self._dirs[index], "duty_cycle", pulse_us(angle))


def open_driver(board, channels, fusion_root=FUSION_SYSFS):
    if board == ROBOT_HAT:
        return RobotHatServos(channels)
    if board == FUSION_HAT:
        return FusionHatServos(channels, fusion_root)
    raise BoardError("unknown board %r" % (board,))


# --- offsets file (robot_hat fileDB format, kept so calibrations carry over) ---

class OffsetStore:
    """'<name>_servo_offset_list = [a, b, ...]' lines in a text file."""

    def __init__(self, path, name, count):
        self.path, self.key, self.count = path, "%s_servo_offset_list" % name, count

    def load(self):
        try:
            with open(self.path) as f:
                for line in f:
                    if line.startswith("#") or "=" not in line:
                        continue
                    key, value = line.split("=", 1)
                    if key.strip() == self.key:
                        values = [float(v) for v in value.strip().strip("[]").split(",") if v.strip()]
                        if len(values) == self.count:
                            return values
        except (OSError, ValueError):
            pass
        return [0.0] * self.count

    def save(self, offsets):
        try:
            with open(self.path) as f:
                lines = f.readlines()
        except OSError:
            lines = []
        entry = "%s = %s\n" % (self.key, [float(o) for o in offsets])
        for i, line in enumerate(lines):
            if not line.startswith("#") and "=" in line and line.split("=", 1)[0].strip() == self.key:
                lines[i] = entry
                break
        else:
            lines.append(entry)
        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            f.writelines(lines)
        os.replace(tmp, self.path)


# --- the bank: robot_hat.Robot's servo interface on any driver ---

class ServoBank:
    max_dps = 428           # deg/s, about 60 deg / 0.14 s at 4.8 V
    step_ms = 10

    def __init__(self, driver, count, store, init_angles=None, direction=None, init_order=None,
                 sleep=time.sleep, clock=time.time):
        self.driver = driver
        self.pin_num = count
        self.store = store
        self.offset = store.load()
        self.direction = list(direction) if direction else [1] * count
        self.origin_positions = [0] * count
        self.servo_positions = list(init_angles) if init_angles else [0] * count
        if len(self.servo_positions) != count:
            raise ValueError("init angles do not match the number of servos")
        self._sleep, self._clock = sleep, clock
        # one servo at a time: twelve starting at once pull the supply down
        for i in (init_order if init_order is not None else range(count)):
            self.driver.write(i, self._raw(i, self.servo_positions[i]))
            self._sleep(0.15)

    def _raw(self, i, angle):
        return self.direction[i] * (self.origin_positions[i] + angle + self.offset[i])

    def servo_write_all(self, angles):
        for i in range(self.pin_num):
            self.driver.write(i, self._raw(i, angles[i]))

    def servo_move(self, targets, speed=50, bpm=None):
        """Move all servos to targets together, like robot_hat.Robot.servo_move."""
        speed = max(0, min(100, speed))
        delta = [targets[i] - self.servo_positions[i] for i in range(self.pin_num)]
        max_delta = int(max(abs(d) for d in delta))
        if max_delta == 0:
            self._sleep(self.step_ms / 1000)
            return
        total_ms = 60 / bpm * 1000 if bpm else -9.9 * speed + 1000
        if max_delta / total_ms * 1000 > self.max_dps:
            total_ms = max_delta / self.max_dps * 1000
        steps = int(total_ms / self.step_ms)
        if steps < 1:
            steps = 1
        increments = [d / steps for d in delta]
        for _ in range(steps):
            started = self._clock()
            for j in range(self.pin_num):
                self.servo_positions[j] += increments[j]
            self.servo_write_all(self.servo_positions)
            self._sleep(max(0.0, self.step_ms / 1000 - (self._clock() - started)))

    def set_offset(self, offsets):
        offsets = [min(max(o, -20), 20) for o in offsets]
        self.store.save(offsets)
        self.offset = offsets


def open_servos(channels, offsets_file, name="picrawler", init_angles=None, direction=None, board="auto"):
    """A ServoBank on the detected (or configured) board; returns (bank, Detection)."""
    found = resolve(board)
    driver = open_driver(found.board, channels)
    store = OffsetStore(offsets_file, name, len(channels))
    return ServoBank(driver, len(channels), store, init_angles=init_angles, direction=direction), found
