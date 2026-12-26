"""Body service for a Microduck (Pollen Robotics): our cmd/# to the duck's own robotd.

    python -m services.body_microduck --config /var/lib/robot/picrawler/etc/body.toml

Runs in place of services.body, same topics and rules (services/body/adapter.py):
validation, heartbeat watchdog, obstacle interlock, battery. It drives no servo;
robotd walks and balances (motion.py). Config on top of the body's:

    [duck]
    socket = "/run/robotd.sock"
    [duck.speeds]                # optional, see motion.Speeds

The duck's own gamepad, autonomy and games drive robotd as well, last writer
wins there. While one of them does, commands of ours are refused; a cmd/stop
always goes through and switches the duck's autonomy off.
"""
import signal
import threading

from services.body.adapter import BodyAdapter
from services.common import config
from services.common.mqtt import Bus

from .motion import STATE_HZ, Duck, DuckExecutor, Speeds
from .rpc import DuckError, DuckLink, Latest

TICK_S = 0.1
BATTERY_EVERY_S = 5.0
DEFAULT_SOCKET = "/run/robotd.sock"


def connect(cfg, client="picrawler"):
    """(link to robotd, newest robot.state); the link still has to be started."""
    state = Latest()
    link = DuckLink(
        cfg.get("socket", DEFAULT_SOCKET), client,
        on_connect=lambda link: link.request("robot.subscribe", {"hz": STATE_HZ}),
        on_notify=lambda method, params: state.set(params) if method == "robot.state" else None,
        log=lambda text: print("body: " + text, flush=True))
    return link, state


def read_volts(link):
    battery = (link.request("robot.health") or {}).get("battery")
    return battery["volts"] if battery else None


def main():
    args = config.arg_parser("PiCrawler body service for a Microduck").parse_args()
    cfg = config.load(args.config)
    duck_cfg = cfg.get("duck", {})
    executor_cfg = cfg.get("executor", {})

    bus = Bus(cfg, client_id="picrawler-body")
    link, state = connect(duck_cfg)
    duck = Duck(link, state, Speeds(**duck_cfg.get("speeds", {})))
    adapter = None
    executor = DuckExecutor(
        duck,
        on_state=lambda s: adapter and adapter.on_state(s),
        queue_max=executor_cfg.get("queue_max", 8),
        lockout_s=executor_cfg.get("lockout_s", 1.0),
    )
    adapter = BodyAdapter(executor, bus.publish, dict(cfg, gait={"default": duck.gait}), walker=duck,
                          not_ready=duck.not_ready)
    adapter.board = "microduck"

    for topic in adapter.topics:
        bus.subscribe(topic, qos=1 if topic.startswith("cmd/") and topic != "cmd/heartbeat" else 0)
    bus.on_connect = adapter.on_connect
    bus.on_disconnect = adapter.on_disconnect
    bus.on_message = adapter.on_message

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    def watch_battery():
        while not stopping.wait(BATTERY_EVERY_S):
            try:
                adapter.on_battery(read_volts(link))
            except DuckError:             # robotd restarts with an update; the link reports it
                continue

    threading.Thread(target=watch_battery, name="battery", daemon=True).start()
    link.start()
    executor.start()
    bus.start()
    print("body: running for a Microduck, waiting for commands", flush=True)
    while not stopping.wait(TICK_S):
        adapter.tick()

    print("body: shutting down, the duck stays as it is", flush=True)
    executor.shutdown(sit=False)
    bus.stop()
    link.stop()


if __name__ == "__main__":
    main()
