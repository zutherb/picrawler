"""IMU node: publishes the body's attitude as facts.

    python -m services.sensor_imu --config /etc/picrawler/sensor-imu.toml [--fake]

Publishes sensor/imu/attitude

    {"roll": 1.2, "pitch": -0.4, "yaw": 37.0, "tilt": 1.3,
     "gyro": [x, y, z], "accel": [x, y, z], "bump_ms2": 0.0,
     "mag": {"heading_deg", "north_deg", "field_ut", "dip_deg", "trusted", "accuracy"}, "ts": ...}

(degrees, deg/s and m/s^2 in body axes: x forward, y left, z up) and a
retained sensor/imu/status (LWT offline). Never publishes commands.
bump_ms2 is a jolt against the forward direction beyond the gait's own
shaking (attitude.BumpDetector): running into something the ultrasonic
missed. The mapper marks an obstacle; an arbiter rule can stop on it.

The chip's game rotation vector is used: gyro + accelerometer, no
magnetometer, because the servo motors next to it would bend a compass
heading. Roll and pitch are absolute (gravity), yaw is relative to the
start of the service and drifts slowly.

With [sensor] compass = true (the default) the magnetometer is read as
well: "mag" says where magnetic north lies
in the gyro frame (north_deg, constant while undisturbed), the field
strength and the dip angle, and the chip's calibration accuracy (0-3).
The robot's own magnets are taken out with mag_offset_ut (services/README.md, IMU);
"trusted" = what is left looks like the earth's field. Only the map uses it, standing
(services/mapper/compass.py); the gait never does.

Hardware detection: the service runs whether or not a module is wired.
It looks for a BNO08x on the configured I2C bus(es) at 0x4A and 0x4B
(address = "auto", the default) and, while none answers, publishes the
status "absent" and looks again every PROBE_EVERY_S, so plugging one in
needs no deploy, only a few seconds. When none answers it also checks whether
a device blocks the bus and frees it (recovery.py): on the shared bus 1 a hanging
IMU cuts off the servo controller, too.

The hardware is chosen by `board` in the config: the BNO08x (bno08x.py), or with
"microduck" one of the duck's two IMUs (microduck.py, [sensor] source).

A robot with two IMUs runs this service twice, each with its own config: [sensor] name
(default "imu") is the topic sensor/<name>/# and part of the broker account. "imu" is always
the body's attitude, which body, arbiter, agent and mapper use.
"""
import signal
import threading
import time

from services.common import config, microduck
from services.common.mqtt import Bus, now
from services.common.presence import Absent, Presence

from .attitude import Attitude

REINIT_AFTER = 5            # consecutive read errors before resetting the chip
REINIT_WAIT_S = 1.0


def topics(name):
    """(attitude, status) of this instance."""
    return "sensor/%s/attitude" % name, "sensor/%s/status" % name


def make_hardware(cfg, fake, name="imu"):
    """open() -> an IMU with read() and close(), or raises Absent; retry_s = pause until the next try."""
    if fake:
        from .bno08x import FakeImu
        return FakeImu()
    if cfg.get("board") == microduck.BOARD:
        from .microduck import DuckImu
        return DuckImu.connect(cfg.get("duck", {}), cfg.get("sensor", {}).get("source", "trunk"), name)
    from .bno08x import Bno08x
    return Bno08x(cfg.get("sensor", {}))


def main():
    args = config.arg_parser("PiCrawler IMU sensor").parse_args()
    cfg = config.load(args.config)
    sensor_cfg = cfg.get("sensor", {})
    rate_hz = sensor_cfg.get("rate_hz", 20)
    name = sensor_cfg.get("name", "imu")
    topic, status_topic = topics(name)
    attitude = Attitude(
        mount_yaw_deg=sensor_cfg.get("mount_yaw_deg", 0),
        upside_down=sensor_cfg.get("upside_down", False),
        roll_offset_deg=sensor_cfg.get("roll_offset_deg", 0),
        pitch_offset_deg=sensor_cfg.get("pitch_offset_deg", 0),
        mag_offset_ut=sensor_cfg.get("mag_offset_ut"),
    )
    hardware = make_hardware(cfg, args.fake, name)
    bus = Bus(cfg, client_id="picrawler-sensor-" + name, status_topic=status_topic)
    presence = Presence(bus)

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    bus.start()
    imu, errors = None, 0
    print("sensor-%s: publishing at %s Hz%s" % (name, rate_hz, " (fake)" if args.fake else ""))
    period = 1.0 / rate_hz
    while not stopping.is_set():
        started = time.monotonic()
        try:
            if imu is None:
                imu = hardware.open()
            msg = attitude.message(*imu.read())
        except Absent as e:
            if presence.set("absent", reason=str(e)):
                print("sensor-%s: %s, looking again every %g s" % (name, e, hardware.retry_s), flush=True)
            if imu is not None:
                imu.close()
            imu, errors = None, 0
            stopping.wait(hardware.retry_s)
            continue
        except Exception as e:
            # The BNO08x stretches the I2C clock, which the Pi's controller
            # handles badly: expect the odd failed read, reset when it sticks.
            errors += 1
            print("read failed (%d): %s" % (errors, e))
            if errors >= REINIT_AFTER or imu is None:
                if imu is not None:
                    imu.close()
                imu, errors = None, 0
                presence.set("error", reason=str(e)[:80])
                stopping.wait(REINIT_WAIT_S)
            else:
                stopping.wait(period)
            continue
        errors = 0
        presence.set("online")               # once a reading is in
        msg["ts"] = now()
        bus.publish(topic, msg)
        stopping.wait(max(0.0, period - (time.monotonic() - started)))
    if imu is not None:
        imu.close()
    bus.stop()


if __name__ == "__main__":
    main()
