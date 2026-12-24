"""Body service: the only process that drives the servos.

    python -m services.body --config /etc/picrawler/body.toml [--fake]

The servo board (Robot HAT or Fusion HAT+) comes from `board` in the
config: "auto" (default) detects it, see picrawler/board.py. Without a
board the service exits with the reason; systemd starts it again, so it
comes up once the battery is in.
"""
import signal
import threading
import time

from services.common import config
from services.common.mqtt import Bus

from . import pose
from .adapter import BodyAdapter

TICK_S = 0.1
BATTERY_EVERY_S = 5.0
POWER_EVERY_S = 2.0               # vcgencmd get_throttled, a few ms


def make_crawler(fake, board="auto", last_pose=None):
    if fake:
        from tests import fake_board
        fake_board.install()
    from picrawler import Picrawler
    angles, stand_position = last_pose or (Picrawler.sitting_angles(), 0)
    crawler = Picrawler(board=board, init_angles=angles)
    crawler.stand_position = stand_position
    return crawler


def make_walker(gait_cfg, ultrasonic_cm):
    """PolicyWalker for config/gait, or None where numpy or learned_locomotion is missing."""
    try:
        from .walker import DEFAULT_MODEL, PolicyWalker, Sensors
    except ImportError as e:
        print("body: policy gait unavailable (%s), classic only" % e, flush=True)
        return None
    return PolicyWalker(Sensors(ultrasonic_cm), gait_cfg.get("policy_model") or DEFAULT_MODEL)


def main():
    args = config.arg_parser("PiCrawler body service").parse_args()
    cfg = config.load(args.config)
    executor_cfg = cfg.get("executor", {})

    from picrawler.executor import MotionExecutor

    from picrawler.board import BoardError

    from .battery import FakeBattery, make_battery
    from .power import FakeSupply, Vcgencmd

    bus = Bus(cfg, client_id="picrawler-body")
    adapter = None
    pose_cfg = cfg.get("pose", {})
    last_pose = pose.load(pose_cfg.get("path"))
    io_lock = threading.Lock()   # servo frames and ADC reads share the HAT's MCU
    try:
        crawler = make_crawler(args.fake, cfg.get("board", "auto"), last_pose)
    except BoardError as e:
        print("body: %s" % e, flush=True)
        raise SystemExit(1)
    print("body: servo board %s" % crawler.board.describe(), flush=True)
    walker = make_walker(cfg.get("gait", {}), lambda: adapter.interlock.distance() if adapter else None)
    executor = MotionExecutor(
        crawler,
        on_state=lambda state: adapter and adapter.on_state(state),
        queue_max=executor_cfg.get("queue_max", 8),
        lockout_s=executor_cfg.get("lockout_s", 1.0),
        io_lock=io_lock,
        walker=walker,
    )
    adapter = BodyAdapter(executor, bus.publish, cfg, walker=walker)
    adapter.board = crawler.board.board

    for topic in adapter.topics:
        bus.subscribe(topic, qos=1 if topic.startswith("cmd/") and topic != "cmd/heartbeat" else 0)
    bus.on_connect = adapter.on_connect
    bus.on_disconnect = adapter.on_disconnect
    bus.on_message = adapter.on_message

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    battery = FakeBattery(time.monotonic) if args.fake else make_battery(
        crawler.board.board, cfg.get("battery", {}).get("channel", "A4"))

    def watch_battery():
        while not stopping.wait(BATTERY_EVERY_S):
            try:
                with io_lock:
                    volts = battery.read()
            except Exception as e:      # an I2C hiccup must not end the thread
                print("body: battery read failed: %s" % e)
                continue
            adapter.on_battery(volts)

    threading.Thread(target=watch_battery, name="battery", daemon=True).start()

    supply = FakeSupply() if args.fake else Vcgencmd()

    def watch_power():
        while True:
            adapter.on_power(supply.read())
            if stopping.wait(POWER_EVERY_S):
                return

    threading.Thread(target=watch_power, name="power", daemon=True).start()
    executor.start()
    bus.start()
    print("body: running, waiting for commands (started in the %s pose)"
          % ("last" if last_pose else "sitting"))
    while not stopping.wait(TICK_S):
        adapter.tick()

    print("body: shutting down, sitting down")
    executor.shutdown(sit=True)
    pose.save(pose_cfg.get("path"), crawler.servo_positions, crawler.stand_position, pose_cfg.get("require_mount"))
    bus.stop()


if __name__ == "__main__":
    main()
