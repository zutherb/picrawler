"""OLED status display (128x64, I2C): Wi-Fi quality and usage bars.

    python -m services.display --config /etc/picrawler/display.toml [--fake]

Works without any other service. With an [mqtt] section it also shows
the battery from the body service (state/battery); the body measures it so
the HAT's I2C microcontroller is never read from two processes. While the
agent listens after a bare wake word or works on a request (agent/status),
the robot with a microphone replaces the status screen. A short press
of the HAT's mode button (sensor/hat/event) switches between the modes in
services/display/screens.py; while the power button is held
(power/state) a countdown covers everything. --fake writes the picture
to a PNG (default /tmp/picrawler-display.png).
"""
import signal
import threading
import time

from services.common import config
from services.common.mqtt import Bus

from .modes import Display
from .render import DEFAULT_THRESHOLDS, frame_payload
from .screens import MODES
from .splash import draw_splash
from .sysinfo import SysInfo

SHIFT_EVERY_S = 60
PAGE_EVERY_S = 3       # header alternates between IP and temperature
SHIFTS = ((0, 0), (1, 0), (1, 1), (0, 1))   # against burn-in
CHECK_PANEL_S = 3      # is the panel still switched on?
VOICE_FRAME_S = 0.4    # animation of the voice screen
# The servos share the I2C bus. A whole picture in one go blocks it for 95 ms, and the legs of a
# walking robot stood still that long, three times a second.
CHUNK_BYTES = 32       # 3 ms on the bus
CHUNK_PAUSE_S = 0.004
# battery, voice screen, speech log, mode button, power countdown
SUBSCRIPTIONS = ("state/battery", "agent/status", "agent/reply", "sensor/speech/text", "sensor/hat/event",
                 "power/state", "sensor/vision/status")


def send_in_chunks(write, data, pause=time.sleep):
    for i in range(0, len(data), CHUNK_BYTES):
        write(list(data[i:i + CHUNK_BYTES]))
        pause(CHUNK_PAUSE_S)


def open_device(cfg):
    from luma.core.interface.serial import i2c
    from luma.oled.device import sh1106, ssd1306

    drivers = {"ssd1306": ssd1306, "sh1106": sh1106}
    driver = cfg.get("driver", "ssd1306")
    if driver not in drivers:
        raise SystemExit("display: driver must be one of %s" % ", ".join(drivers))
    serial = i2c(port=cfg.get("bus", 1), address=int(str(cfg.get("address", "0x3C")), 0))
    serial.data = lambda data: send_in_chunks(serial._write_block, data)
    device = drivers[driver](serial, width=128, height=64, rotate=cfg.get("rotate", 0))
    device.contrast(cfg.get("contrast", 128))
    # keep the last picture on exit (luma would clear and switch off)
    device.persist = True
    return device


def panel_is_off(device):
    """True when the controller reports "display off" (status bit 6, SSD1306
    and SH1106). A brief loss of supply or a bus fault resets it to that: it
    still acknowledges every picture but stays dark until initialized again."""
    serial = getattr(device, "_serial_interface", None)
    if serial is None:              # --fake
        return False
    return bool(serial._bus.read_byte(serial._addr) & 0x40)


def revive(device, reopen):
    """The device, initialized again when its panel went dark."""
    if not panel_is_off(device):
        return device
    print("display: panel was off (supply or I2C fault?), initializing it again", flush=True)
    device.cleanup()                # persist: closes the bus, sends nothing
    return reopen()


class PngDevice:
    def __init__(self, path):
        self.path = path

    def display(self, image):
        image.save(self.path)



def main():
    args = config.arg_parser("PiCrawler OLED display").parse_args()
    full_cfg = config.load(args.config)
    cfg = full_cfg.get("display", {})
    device = PngDevice(cfg.get("png", "/tmp/picrawler-display.png")) if args.fake else open_device(cfg)
    info = SysInfo(cfg.get("wifi_interface") or None, cfg.get("nvme_path", "/mnt/picrawler-data"),
                   cfg.get("network_status", "/run/picrawler/network.json"))
    interval = cfg.get("interval_s", 1.0)
    thresholds = dict(DEFAULT_THRESHOLDS, **{k: tuple(v) for k, v in cfg.get("thresholds", {}).items()})
    hotspot = cfg.get("hotspot") or {}
    display = Display(cfg.get("mode_button", "rst"), tuple(cfg.get("modes", MODES)), cfg.get("web_url"), thresholds,
                      (hotspot["ssid"], hotspot["psk"]) if hotspot.get("ssid") and hotspot.get("psk") else None)
    lock = threading.Lock()         # paho delivers on its own thread, frames are drawn here
    refresh = threading.Event()     # set when the picture should change at once
    last_pixels = None
    bus = None
    if "mqtt" in full_cfg:
        bus = Bus(full_cfg, client_id="picrawler-display", status_topic="display/status")

        def on_message(suffix, payload, retain):
            with lock:
                if display.on_message(suffix, payload, time.monotonic()):
                    refresh.set()

        for topic in SUBSCRIPTIONS:
            bus.subscribe(topic)
        bus.on_message = on_message
        bus.on_connect = lambda: bus.publish_status("online")
        bus.start()

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: (stopping.set(), refresh.set()))
    signal.signal(signal.SIGINT, lambda *_: (stopping.set(), refresh.set()))
    print("display: running, modes %s%s" % (", ".join(display.modes), " (fake, %s)" % device.path if args.fake else ""))
    started = checked = time.monotonic()
    while not stopping.is_set():
        now = time.monotonic()
        elapsed = now - started
        shift = SHIFTS[int(elapsed // SHIFT_EVERY_S) % len(SHIFTS)]
        with lock:
            image = display.frame(now, info.read, shift, elapsed, VOICE_FRAME_S, PAGE_EVERY_S)
            wait = display.wait_s(now, interval)
        if now - checked >= CHECK_PANEL_S:
            checked = now
            revived = revive(device, lambda: open_device(cfg))
            if revived is not device:
                device, last_pixels = revived, None
        pixels = image.tobytes()
        if pixels != last_pixels:
            last_pixels = pixels
            device.display(image)
            if bus:             # mirror for the web UI
                bus.publish("display/frame", dict(frame_payload(image), ts=time.time()), 0, True)
        refresh.wait(wait)
        refresh.clear()
    # Leave the logo on: the OLED keeps it while powered. At system shutdown
    # picrawler-splash-shutdown.service takes over: the icon blinks, then goes dark (power-off).
    device.display(draw_splash("shutdown"))
    if bus:
        bus.stop()


if __name__ == "__main__":
    main()
