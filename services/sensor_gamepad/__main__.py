"""Gamepad sensor node: publishes stick and button state as facts.

    python -m services.sensor_gamepad --config /etc/picrawler/sensor-gamepad.toml [--fake]

Publishes sensor/gamepad/state {"x", "y", "rx", "ry", "dpad", "buttons", "ts"}
(sticks in -1..1, D-pad in -1/0/1, up is negative; x/y is the left stick or
the D-pad while the stick is centered) at up to rate_hz while a pad is
connected, and a retained
sensor/gamepad/status with "connected" and the device name. Pairing is done
in the web UI; this service only picks up whatever pad the kernel exposes.
Never publishes commands, the arbiter decides (see [manual] there).
"""
import contextlib
import os
import select
import signal
import threading
import time

from services.common import config
from services.common.mqtt import make_bus

from .gamepad import BUTTON_NAMES, RAW_DPAD, FakePad, PadState, dpad_from_report, inverted_axes

STATE_TOPIC = "sensor/gamepad/state"
STATUS_TOPIC = "sensor/gamepad/status"
RESCAN_S = 2.0
IDLE_REPEAT_S = 0.5


def is_pad(caps, ecodes):
    """Any device with two stick axes and joystick/gamepad buttons.

    Deliberately loose: generic Bluetooth pads often report BTN_TRIGGER,
    BTN_THUMB, ... (joystick range) instead of BTN_SOUTH.
    """
    axes = {code for code, _ in caps.get(ecodes.EV_ABS, [])}
    keys = set(caps.get(ecodes.EV_KEY, []))
    has_buttons = any(ecodes.BTN_JOYSTICK <= k < ecodes.BTN_DIGI for k in keys)
    return {ecodes.ABS_X, ecodes.ABS_Y} <= axes and has_buttons


def find_device(name_filter):
    import evdev
    for path in evdev.list_devices():
        dev = evdev.InputDevice(path)
        matches = is_pad(dev.capabilities(), evdev.ecodes)
        if matches and name_filter:
            matches = name_filter.lower() in dev.name.lower()
        if matches:
            return dev
        dev.close()
    return None


def open_raw_dpad(dev):
    """(fd, layout) of the hidraw node for pads in RAW_DPAD, else (None, None).

    Needs read access to /dev/hidrawN (udev rule from the Ansible role).
    """
    layout = RAW_DPAD.get((dev.info.vendor, dev.info.product))
    if layout is None:
        return None, None
    base = "/sys/class/input/%s/device/device/hidraw" % os.path.basename(dev.path)
    try:
        node = "/dev/" + sorted(os.listdir(base))[0]
        return os.open(node, os.O_RDONLY | os.O_NONBLOCK), layout
    except (OSError, IndexError) as e:
        print("gamepad: no raw D-pad access (%s), D-pad ignored" % e)
        return None, None


def button_name(code):
    import evdev
    names = evdev.ecodes.BTN.get(code) or evdev.ecodes.KEY.get(code)
    if isinstance(names, (list, tuple)):
        # several aliases (e.g. BTN_A/BTN_GAMEPAD/BTN_SOUTH): prefer BTN_SOUTH style
        for preferred in ("BTN_SOUTH", "BTN_EAST", "BTN_NORTH", "BTN_WEST"):
            if preferred in names:
                return preferred
        return names[0]
    return names or "BTN_%d" % code


class Publisher:
    def __init__(self, bus, rate_hz):
        self.bus = bus
        self.period = 1.0 / rate_hz
        self.last = 0.0
        self.last_payload = None
        self.connected = (False, None)

    def status(self, connected, name=None):
        self.connected = (connected, name)
        self.republish()

    def republish(self):
        connected, name = self.connected
        self.bus.publish_status("online", connected=connected, name=name)

    def state(self, payload, force=False):
        now = time.monotonic()
        changed = payload != self.last_payload
        if (changed or force) and now - self.last >= self.period:
            self.bus.publish(STATE_TOPIC, dict(payload, ts=time.time()))
            self.last, self.last_payload = now, payload


def run_real(bus, pub, cfg, stopping):
    import evdev
    ecodes = evdev.ecodes
    axis_x = getattr(ecodes, cfg.get("axis_x", "ABS_X"))
    axis_y = getattr(ecodes, cfg.get("axis_y", "ABS_Y"))
    axis_rx = getattr(ecodes, cfg.get("axis_rx", "ABS_RX"))
    axis_ry = getattr(ecodes, cfg.get("axis_ry", "ABS_RY"))
    while not stopping.is_set():
        dev = find_device(cfg.get("device_name", ""))
        if dev is None:
            pub.status(False)
            stopping.wait(RESCAN_S)
            continue
        print("gamepad: using %s (%s)" % (dev.name, dev.path))
        pub.status(True, dev.name)
        axes = {code for code, _ in dev.capabilities().get(ecodes.EV_ABS, [])}
        # right stick: ABS_RX/RY on most pads, ABS_Z/RZ on others (Nimbus)
        rx, ry = axis_rx, axis_ry
        if not {rx, ry} <= axes and {ecodes.ABS_Z, ecodes.ABS_RZ} <= axes and "axis_rx" not in cfg:
            rx, ry = ecodes.ABS_Z, ecodes.ABS_RZ
        raw_fd, layout = open_raw_dpad(dev)
        hats = (None, None) if raw_fd is not None else (ecodes.ABS_HAT0X, ecodes.ABS_HAT0Y)
        invert = inverted_axes(dev.info.vendor, dev.info.product, cfg)
        pad = PadState(axis_x, axis_y, cfg.get("deadzone", 0.15),
                       axis_rx=rx if rx in axes else None, axis_ry=ry if ry in axes else None,
                       hat_x=hats[0], hat_y=hats[1], invert=invert)
        if invert:
            print("gamepad: inverting %s" % ", ".join(sorted(invert)))
        for code in (axis_x, axis_y, pad.axis_rx, pad.axis_ry):
            if code is not None:
                info = dev.absinfo(code)
                pad.set_range(code, info.min, info.max)
        names = BUTTON_NAMES.get((dev.info.vendor, dev.info.product), {})
        watched = [dev.fd] + ([raw_fd] if raw_fd is not None else [])
        try:
            while not stopping.is_set():
                readable, _, _ = select.select(watched, [], [], 0.05)
                if raw_fd is not None and raw_fd in readable:
                    try:
                        report = os.read(raw_fd, 64)
                    except BlockingIOError:
                        report = b""
                    dpad = dpad_from_report(report, layout)
                    if dpad is not None:
                        pad.set_dpad(*dpad)
                if dev.fd in readable:
                    for event in dev.read():
                        if event.type == ecodes.EV_ABS:
                            pad.on_axis(event.code, event.value)
                        elif event.type == ecodes.EV_KEY:
                            pad.on_button(names.get(event.code) or button_name(event.code), event.value != 0)
                # repeat now and then, so the arbiter's view stays fresh while a stick is held
                pub.state({k: v for k, v in pad.payload().items() if k != "ts"},
                          force=time.monotonic() - pub.last >= IDLE_REPEAT_S)
        except OSError:
            print("gamepad: disconnected")
        finally:
            with contextlib.suppress(OSError):
                dev.close()
            if raw_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(raw_fd)
        pub.status(False)


def run_fake(pub, stopping):
    pad = FakePad()
    pub.status(True, pad.name)
    while not stopping.wait(0.05):
        pub.state(pad.read(), force=time.monotonic() - pub.last >= IDLE_REPEAT_S)


def main():
    args = config.arg_parser("PiCrawler gamepad sensor").parse_args()
    cfg = config.load(args.config)
    sensor_cfg = cfg.get("sensor", {})

    bus = make_bus(cfg, "picrawler-sensor-gamepad", STATUS_TOPIC, fake=args.fake)
    pub = Publisher(bus, sensor_cfg.get("rate_hz", 10))
    bus.on_connect = pub.republish

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    bus.start()
    print("sensor-gamepad: running%s" % (" (fake)" if args.fake else ""))
    if args.fake:
        run_fake(pub, stopping)
    else:
        run_real(bus, pub, sensor_cfg, stopping)
    bus.stop()


if __name__ == "__main__":
    main()
