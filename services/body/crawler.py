"""The PiCrawler for the body service: servos on a Robot HAT or Fusion HAT+."""
import threading
import time

from . import pose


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


class CrawlerRobot:
    """See services/body/__main__.py open_robot() for what a robot offers."""

    sags = True

    def __init__(self, cfg, fake, on_state, ultrasonic_cm):
        from picrawler.board import BoardError
        from picrawler.executor import MotionExecutor

        from .battery import FakeBattery, make_battery
        from .power import FakeSupply, Vcgencmd

        self._pose_cfg = cfg.get("pose", {})
        last_pose = pose.load(self._pose_cfg.get("path"))
        self._io_lock = threading.Lock()   # servo frames and ADC reads share the HAT's MCU
        try:
            self._crawler = make_crawler(fake, cfg.get("board", "auto"), last_pose)
        except BoardError as e:
            print("body: %s" % e, flush=True)
            raise SystemExit(1)
        print("body: servo board %s" % self._crawler.board.describe(), flush=True)
        self.board = self._crawler.board.board
        self.gait = cfg.get("gait", {})
        self.not_ready = None
        self.walker = make_walker(self.gait, ultrasonic_cm)
        executor_cfg = cfg.get("executor", {})
        self.executor = MotionExecutor(
            self._crawler,
            on_state=on_state,
            queue_max=executor_cfg.get("queue_max", 8),
            lockout_s=executor_cfg.get("lockout_s", 1.0),
            io_lock=self._io_lock,
            walker=self.walker,
        )
        self._battery = FakeBattery(time.monotonic) if fake else make_battery(
            self.board, cfg.get("battery", {}).get("channel", "A4"))
        self.supply = FakeSupply() if fake else Vcgencmd()
        self.about = "started in the %s pose" % ("last" if last_pose else "sitting")

    def read_volts(self):
        with self._io_lock:
            return self._battery.read()

    def charging(self):
        ask = getattr(self._battery, "charging", None)          # the Robot HAT does not tell
        return ask() if ask else False

    def start(self):
        self.executor.start()

    def stop(self):
        print("body: shutting down, sitting down and drawing the legs in")
        self.executor.shutdown(sit=True, fold=True)
        pose.save(self._pose_cfg.get("path"), self._crawler.servo_positions, self._crawler.stand_position,
                  self._pose_cfg.get("require_mount"))
