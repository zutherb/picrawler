"""Hardware check for the admin page.

Two sources, combined per component by assess():
- local, passive probes on the Pi (probe_local): device nodes, sysfs, ALSA
  and the camera list. Nothing touches I2C or GPIO: the web user has no
  access to them on purpose (it could drive the servos past the arbiter).
- live MQTT facts the web service sees anyway (LiveState.facts): the
  battery voltage comes through the servo board (Robot HAT ADC or Fusion
  HAT+ driver), distance readings from the ultrasonic sensor, frames from
  the OLED and the camera services.
  Fresh data there is the proof that the part works.
"""
import glob
import os
import re

CORAL_PCI_VENDOR = "0x1ac1"
HAILO_PCI_VENDOR = "0x1e60"
FRESH_S = {"state/battery": 120, "sensor/ultrasonic/distance": 10, "display/frame": 60, "sensor/current/reading": 10}
CAMERA_LINE = re.compile(r"^\s*(\d+)\s*:\s*(\S+)")
PCM_LINE = re.compile(r"^(\d+)-(\d+):\s*([^:]*?)\s*:\s*([^:]*?)\s*:(.*)$")


def parse_cameras(text):
    """rpicam-hello --list-cameras -> ["ov5647", ...]."""
    return [m.group(2) for m in map(CAMERA_LINE.match, text.splitlines()) if m]


def parse_pcm(text):
    """/proc/asound/pcm -> {"playback": [names], "capture": [names]}."""
    found = {"playback": [], "capture": []}
    for line in text.splitlines():
        m = PCM_LINE.match(line)
        if not m:
            continue
        name = m.group(3) or m.group(4)
        for kind in found:
            if kind in m.group(5) and name not in found[kind]:
                found[kind].append(name)
    return found


async def probe_local(run, root="/"):
    """Facts from this machine. run(*args, timeout) -> (code, output) like system._run."""
    def path(p):
        return os.path.join(root, p.lstrip("/"))

    def read(full):
        try:
            with open(full) as f:
                return f.read()
        except OSError:
            return None

    vendors = [(read(os.path.join(d, "vendor")) or "").strip() for d in glob.glob(path("/sys/bus/pci/devices/*"))]
    cameras = None
    for tool in ("rpicam-hello", "libcamera-hello"):
        try:
            code, out = await run(tool, "--list-cameras", timeout=8)
        except Exception:                       # tool missing or timed out
            continue
        cameras = parse_cameras(out)
        break
    pcm = read(path("/proc/asound/pcm"))
    return {
        "i2c_bus": os.path.exists(path("/dev/i2c-1")),
        "tpu_pci": vendors.count(CORAL_PCI_VENDOR),
        "tpu_devices": sorted(os.path.basename(p) for p in glob.glob(path("/dev/apex_*"))),
        "hailo_pci": vendors.count(HAILO_PCI_VENDOR),
        "hailo_devices": sorted(os.path.basename(p) for p in glob.glob(path("/dev/h1x-*"))),
        "cameras": cameras,
        "bluetooth": sorted(os.path.basename(p) for p in glob.glob(path("/sys/class/bluetooth/hci*"))),
        "audio": parse_pcm(pcm) if pcm is not None else None,
    }


def _fact(facts, suffix, now):
    """(payload, age_s) or (None, None). Age from the payload's ts, else from receipt."""
    entry = facts.get(suffix)
    if entry is None:
        return None, None
    payload, received = entry
    ts = payload.get("ts") if isinstance(payload.get("ts"), (int, float)) else received
    return payload, max(0.0, now - ts)


def _online(facts, suffix, now):
    payload, _ = _fact(facts, suffix, now)
    return payload is not None and payload.get("status") == "online", payload


def _fresh(facts, suffix, now):
    payload, age = _fact(facts, suffix, now)
    return payload if age is not None and age <= FRESH_S[suffix] else None


def component(name, status, detail):
    return {"name": name, "status": status, "detail": detail}


BOARD_NAMES = {"robot_hat": "Robot HAT", "fusion_hat": "Fusion HAT+"}


def assess(local, facts, now):
    """[{name, status: ok|warn|bad|unknown, detail}] for the System page: what this robot has. A part whose
    service was never seen is left out; one that was, and is gone, is a fault and stays."""
    duck = ((_fact(facts, "state/battery", now)[0]) or {}).get("board") == "microduck"
    out = []

    body_on, _ = _online(facts, "status", now)
    battery = _fresh(facts, "state/battery", now)
    name = BOARD_NAMES.get((battery or {}).get("board"), "servo board")
    if duck:                                  # its motors hang on its own daemon, not on a board of ours
        out.append(component("Motors", "ok" if body_on else "bad", "robotd, %s" % (
            "body online" if body_on else "body service offline")))
    elif not local.get("i2c_bus", True):
        out.append(component("Servo board", "bad", "no I2C bus (/dev/i2c-1): enable I2C"))
    elif not body_on:
        out.append(component("Servo board", "bad", "body service offline: no board found, or servos not driven"))
    elif battery is None or not battery.get("present"):
        out.append(component("Servo board", "warn", "%s: body online, but no battery reading" % name))
    else:
        out.append(component("Servo board", "ok", "%s: body online, battery read" % name))

    if battery is None:
        out.append(component("Battery", "unknown", "no reading"))
    elif not battery.get("present"):
        out.append(component("Battery", "bad", "not detected"))
    else:
        level = battery.get("level", "ok")
        text = "%.2f V" % battery["voltage"] if isinstance(battery.get("voltage"), (int, float)) else "?"
        if battery.get("percent") is not None:
            text += " · %s %%" % battery["percent"]
        out.append(component("Battery", {"ok": "ok", "low": "warn"}.get(level, "bad"),
                             text if level == "ok" else "%s (%s)" % (text, level)))

    sonar_on, _ = _online(facts, "sensor/ultrasonic/status", now)
    reading = _fresh(facts, "sensor/ultrasonic/distance", now)
    sonar = "Distance sensor (ToF)" if duck else "Ultrasonic"
    if not sonar_on:
        out.append(component(sonar, "bad", "sensor service offline"))
    elif reading is None:
        out.append(component(sonar, "ok" if duck else "warn", "online; measures ahead only while the duck stands" if duck
                             else "online, but no readings"))
    elif reading.get("cm") is None:
        out.append(component(sonar, "warn", "no echo: unplugged, or nothing within range"))
    else:
        out.append(component(sonar, "ok", "%.0f cm" % reading["cm"]))

    vision_on, vision = _online(facts, "sensor/vision/status", now)
    cameras = local.get("cameras")
    if cameras == []:
        out.append(component("Camera", "bad", "no camera detected (ribbon cable, 22-to-15-pin adapter)"))
    elif not vision_on:
        name = ", ".join(cameras) if cameras else "camera"
        out.append(component("Camera", "warn", "%s found, vision service offline" % name))
    else:
        fps = vision.get("fps")
        if fps == 0 and not duck:               # the sensor answers on I2C, the pictures come over other wires
            out.append(component("Camera", "bad", "%s found, but no pictures (ribbon cable, both ends)"
                                 % ", ".join(cameras or ["camera"])))
        else:
            out.append(component("Camera", "ok", "%s · streaming%s" % (", ".join(cameras or ["camera"]),
                                                                        " %.0f fps" % fps if fps else "")))

    pci, nodes = local.get("tpu_pci"), local.get("tpu_devices") or []
    tpu_used = bool(vision and vision.get("tpu"))
    if duck:
        out.append(component("NPU", "ok" if tpu_used else "warn", "%s · %s" % (
            (vision or {}).get("accelerator") or "Rockchip NPU", "detector running" if tpu_used else "not used by the vision service")))
    elif local.get("hailo_pci"):               # replaces the Coral (docs/hailo-10h.md)
        if not local.get("hailo_devices"):
            out.append(component("Hailo-10H", "bad", "on PCIe, but no /dev/h1x-* (driver hailo1x_pci, reboot)"))
        elif tpu_used:
            out.append(component("Hailo-10H", "ok", "detector running"))
        else:
            out.append(component("Hailo-10H", "warn", "not used by the vision service"))
    elif pci == 0 and not nodes:
        out.append(component("Coral Edge TPU", "bad", "not on PCIe (check dtparam=pciex1 and the M.2 card)"))
    elif pci and not nodes:
        out.append(component("Coral Edge TPU", "bad", "on PCIe, but no /dev/apex_* (gasket driver, 4K page kernel)"))
    else:
        count = "%d TPU%s" % (len(nodes), "" if len(nodes) == 1 else "s") if nodes else "TPU"
        if tpu_used:
            out.append(component("Coral Edge TPU", "ok", "%s · detector running" % count))
        else:
            out.append(component("Coral Edge TPU", "warn", "%s · not used by the vision service" % count))

    display_on, _ = _online(facts, "display/status", now)
    frame = _fresh(facts, "display/frame", now)
    if frame is not None:
        out.append(component("OLED display", "ok", "drawing"))
    elif display_on:
        out.append(component("OLED display", "warn", "service online, no recent picture"))
    elif "display/status" in facts:
        out.append(component("OLED display", "bad", "display service offline"))

    adapters = local.get("bluetooth")
    pad_on, pad = _online(facts, "sensor/gamepad/status", now)
    pad_known = "sensor/gamepad/status" in facts
    if adapters == []:
        if pad_known:
            out.append(component("Bluetooth", "bad", "no adapter"))
    else:
        out.append(component("Bluetooth", "ok", ", ".join(adapters) if adapters else "adapter"))
    if pad_on and pad.get("connected"):
        out.append(component("Gamepad", "ok", pad.get("name") or "connected"))
    elif pad_on:
        out.append(component("Gamepad", "warn", "not connected (switch it on or pair it)"))
    elif pad_known:
        out.append(component("Gamepad", "unknown", "gamepad service offline"))

    imu = _fact(facts, "sensor/imu/status", now)[0]
    if imu is not None:                 # no status at all: the IMU service is not deployed
        attitude = _fact(facts, "sensor/imu/attitude", now)
        if imu.get("status") == "online" and attitude[0] is not None and attitude[1] is not None \
                and attitude[1] <= 5.0:
            out.append(component("IMU (BNO085)", "ok", "tilt %s°" % attitude[0].get("tilt", "?")))
        elif imu.get("status") == "online":
            out.append(component("IMU (BNO085)", "warn", "service online, no recent readings"))
        elif imu.get("status") == "absent":
            out.append(component("IMU (BNO085)", "unknown", "not connected (looked at I2C 0x4A/0x4B)"))
        elif imu.get("status") == "error":
            out.append(component("IMU (BNO085)", "warn", "found, but reads fail: %s" % imu.get("reason", "?")))
        else:
            out.append(component("IMU (BNO085)", "unknown", "IMU service offline"))

    sensor = _fact(facts, "sensor/current/status", now)[0]
    if sensor is not None:              # no status at all: the service is not deployed
        name, state = "Battery current (INA226)", sensor.get("status")
        reading = _fresh(facts, "sensor/current/reading", now)
        if state == "online" and reading is not None:
            if reading.get("over"):
                out.append(component(name, "bad", "more than the module can measure"))
            elif reading.get("v") is None:
                out.append(component(name, "warn", "%.2f A, but no voltage (V+ or VBS pin not connected)" % reading["a"]))
            else:
                out.append(component(name, "ok", "%.2f A · %.1f W" % (reading["a"], reading["w"])))
        elif state == "online":
            out.append(component(name, "warn", "service online, no recent readings"))
        elif state == "absent":
            out.append(component(name, "unknown", "not connected (looked at I2C 0x40/0x41/0x44/0x45)"))
        elif state == "error":
            out.append(component(name, "warn", "found, but reads fail: %s" % sensor.get("reason", "?")))
        else:
            out.append(component(name, "unknown", "current sensor service offline"))

    audio = local.get("audio")
    for kind, name, service, label in (("capture", "Microphone", "sensor/speech/status", "speech"),
                                       ("playback", "Speaker", "voice/status", "voice")):
        devices = (audio or {}).get(kind)
        running, _ = _online(facts, service, now)
        if service not in facts and not devices:
            continue
        if audio is not None and not devices:
            out.append(component(name, "bad", "no %s device" % kind))
        elif running:
            out.append(component(name, "ok", "%s · %s service online" % (", ".join(devices or [kind]), label)))
        else:
            out.append(component(name, "warn" if devices else "unknown",
                                 "%s · %s service offline" % (", ".join(devices), label) if devices
                                 else "%s service offline" % label))
    return out
