"""Body service: the only process that moves the robot.

    python -m services.body --config /etc/picrawler/body.toml [--fake]

The robot comes from `board` in the config. "auto" (default) detects the
crawler's servo board (Robot HAT or Fusion HAT+), see picrawler/board.py.
Without a board the service exits with the reason; systemd starts it again, so
it comes up once the battery is in. "microduck" moves a Microduck through its
own robotd. Topics and rules (adapter.py) are the same for every robot.
"""
import signal
import threading
import time

from services.common import config, microduck
from services.common.mqtt import Bus

from .adapter import BodyAdapter

TICK_S = 0.1
BATTERY_EVERY_S = 5.0
SAG_EVERY_S = 1.0                # the voltage under load
POWER_EVERY_S = 2.0               # vcgencmd get_throttled, a few ms


def open_robot(cfg, fake, on_state, ultrasonic_cm):
    """The robot of this config. What the service uses of it:

    executor        MotionExecutor (or a subclass) that moves it
    walker          what BodyAdapter and executor take as walker, or None
    not_ready       fn() -> why it cannot move now, or None; None: always ready
    board, gait     its name in state/battery, its [gait] config
    supply          read() for the power supply's state, or None
    read_volts()    battery voltage, None without a battery; may raise
    sags            True if its 2S pack has to be watched under load (battery.SagGuard); optional
    start(), stop() stop() leaves it in a safe pose
    """
    if cfg.get("board") == microduck.BOARD:
        if fake:
            raise SystemExit("body: no --fake with a Microduck, use its simulator (docs/microduck.md)")
        from .microduck.robot import DuckRobot
        return DuckRobot(cfg, on_state)
    from .crawler import CrawlerRobot
    return CrawlerRobot(cfg, fake, on_state, ultrasonic_cm)


def main():
    args = config.arg_parser("PiCrawler body service").parse_args()
    cfg = config.load(args.config)

    bus = Bus(cfg, client_id="picrawler-body")
    adapter = None
    robot = open_robot(cfg, args.fake, on_state=lambda state: adapter and adapter.on_state(state),
                       ultrasonic_cm=lambda: adapter.interlock.distance() if adapter else None)
    adapter = BodyAdapter(robot.executor, bus.publish, dict(cfg, gait=robot.gait), walker=robot.walker,
                          not_ready=robot.not_ready)
    adapter.board = robot.board

    for topic in adapter.topics:
        bus.subscribe(topic, qos=1 if topic.startswith("cmd/") and topic != "cmd/heartbeat" else 0)
    bus.on_connect = adapter.on_connect
    bus.on_disconnect = adapter.on_disconnect
    bus.on_message = adapter.on_message

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    def watch_battery():
        reported, at = None, time.monotonic()
        sags = getattr(robot, "sags", False)
        while not stopping.wait(SAG_EVERY_S if sags else BATTERY_EVERY_S):
            try:
                volts = robot.read_volts()
            except Exception as e:      # an I2C hiccup or a restart of robotd must not end the thread
                if str(e) != reported:
                    reported = str(e)
                    print("body: battery read failed: %s" % e, flush=True)
                continue
            reported = None
            if sags:
                adapter.on_sag(volts)
            if not sags or time.monotonic() - at >= BATTERY_EVERY_S - 0.1:
                at = time.monotonic()
                adapter.on_battery(volts, robot.charging() if hasattr(robot, "charging") else False)

    threading.Thread(target=watch_battery, name="battery", daemon=True).start()

    def watch_power():
        while True:
            adapter.on_power(robot.supply.read())
            if stopping.wait(POWER_EVERY_S):
                return

    if robot.supply is not None:
        threading.Thread(target=watch_power, name="power", daemon=True).start()
    robot.start()
    bus.start()
    print("body: running, waiting for commands (%s)" % robot.about, flush=True)
    while not stopping.wait(TICK_S):
        adapter.tick()

    robot.stop()
    bus.stop()


if __name__ == "__main__":
    main()
