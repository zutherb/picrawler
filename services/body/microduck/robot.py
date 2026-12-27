"""A Microduck (Pollen Robotics) for the body service: our cmd/# to the duck's own robotd.

It drives no servo; robotd walks and balances (motion.py). Optional config on top
of the body's, with `board = "microduck"`:

    [duck]
    socket = "/run/robotd.sock"
    [duck.speeds]                # see motion.Speeds

The duck's own gamepad, autonomy and games drive robotd as well, last writer
wins there. While one of them does, commands of ours are refused; a cmd/stop
always goes through and switches the duck's autonomy off.
"""
from services.common.microduck import BOARD, robot_link

from .motion import Duck, DuckExecutor, Speeds


def read_volts(link):
    battery = (link.request("robot.health") or {}).get("battery")
    return battery["volts"] if battery else None


class DuckRobot:
    """See services/body/__main__.py open_robot() for what a robot offers."""

    board = BOARD
    supply = None                         # the duck looks after its own power supply
    about = "for a Microduck"

    def __init__(self, cfg, on_state):
        duck_cfg, executor_cfg = cfg.get("duck", {}), cfg.get("executor", {})
        self._link, state = robot_link(duck_cfg, "picrawler", log=lambda text: print("body: " + text, flush=True))
        self.walker = Duck(self._link, state, Speeds(**duck_cfg.get("speeds", {})))
        self.gait = {"default": self.walker.gait}
        self.not_ready = self.walker.refuses
        self.executor = DuckExecutor(
            self.walker,
            on_state=on_state,
            queue_max=executor_cfg.get("queue_max", 8),
            lockout_s=executor_cfg.get("lockout_s", 1.0),
        )

    def read_volts(self):
        return read_volts(self._link)

    def start(self):
        self._link.start()
        self.executor.start()

    def stop(self):
        print("body: shutting down, the duck stays as it is", flush=True)
        self.executor.shutdown(sit=False)
        self._link.stop()
