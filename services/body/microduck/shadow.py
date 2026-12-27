"""Shadow mode: a (simulated) Microduck copies what the PiCrawler is told to do.

    ssh picrawler@picrawler.local "picrawler mqtt --width 5000 'cmd/#' 'event/#' state/motion" \\
        | python -m services.body.microduck.shadow --socket <robotd.sock>

spikes/microduck/sim.sh shadow does this and starts the simulator. The input is
text from the crawler's own command line tool, one way only: nothing here can
reach the crawler or its broker. The commands go through the same BodyAdapter
and motion code as on a duck.

The two robots are in different places, so the duck does not use the crawler's
distance readings. It stops when the crawler was stopped, by a cmd/stop, by the
crawler's own body or because the crawler refused the command.
"""
import argparse
import json
import math
import re
import sys
import threading
import time

from services.body.adapter import BodyAdapter
from services.common.microduck import ROBOT_SOCKET, robot_link

from .motion import ACTIONS, STATE_STALE_S, Duck, DuckExecutor, wrap

TICK_S = 0.1
CONNECT_S = 10.0
LINE = re.compile(r"^\d\d:\d\d:\d\d (\S+)( \(retained\))? (\{.*\})$")       # services/cli cmd_mqtt


def parse(line):
    """(topic, payload, retained) of a line of `picrawler mqtt`, or None."""
    match = LINE.match(line.strip())
    if match is None:
        return None
    try:
        return match.group(1), json.loads(match.group(3)), bool(match.group(2))
    except ValueError:                    # cut off by --width
        return None


class Shadow:
    """Feeds the crawler's messages to the duck's body and reports both side by side."""

    def __init__(self, duck, state, out=print, wall=time.time, mono=time.monotonic):
        self.state = state
        self.out = out
        self._wall, self._mono = wall, mono
        self._crawler = None              # (command id, started at)
        self._duck = None                 # (command id, started at, x, y, yaw)
        self.executor = DuckExecutor(duck, on_state=lambda s: self.body.on_state(s))
        self.body = BodyAdapter(self.executor, self._publish,
                                {"gait": {"default": duck.gait}, "interlock": {"enabled": False},
                                 "limits": {"actions": list(ACTIONS)}},
                                walker=duck, not_ready=duck.refuses)

    # --- from the crawler ---

    def on_message(self, topic, payload, retained=False):
        if not isinstance(payload, dict):
            return
        if topic.startswith("cmd/"):
            if "ts" in payload and not retained:
                payload = dict(payload, ts=self._wall())     # live, but by the crawler's clock
            self.body.on_message(topic, payload, retained)
        elif retained:
            return
        elif topic == "state/motion":
            self._crawler = self._motion("crawler", self._crawler, payload)
        elif topic == "event/stop":
            self._stop("the crawler stopped: %s" % payload.get("reason"))
        elif topic == "event/watchdog":
            self._stop("the crawler stopped: %s" % payload.get("message"))
        elif topic == "event/rejected":
            self.out("crawler  refused %s: %s" % (payload.get("topic"), payload.get("reason")))
            state = self.executor.state
            if payload.get("id") is not None and payload["id"] == state.command_id and state.status == "running":
                self._stop("the crawler does not do it")

    def _stop(self, why):
        if self.executor.state.status == "running":
            self.out("duck     stops, %s" % why)
            self.body.on_message("cmd/stop", {"reason": "shadow", "ts": self._wall()})

    def lost(self):
        """The input ended: no more commands, and no more stops."""
        self.body.on_disconnect()

    # --- from the duck ---

    def _publish(self, suffix, payload, qos=0, retain=False):
        if suffix == "state/motion":
            self._duck = self._motion("duck", self._duck, payload)
        elif suffix == "event/rejected":
            self.out("duck     refused %s: %s" % (payload["topic"], payload["reason"]))

    def _pose(self):
        state = self.state.get(STATE_STALE_S)
        if state is None:
            return None
        odom = state["odom"]
        return odom["position"][0], odom["position"][1], odom["yaw"]

    def _motion(self, who, running, payload):
        """One line when a command starts and one when it ends; returns what runs now."""
        now, command_id = self._mono(), payload.get("command_id")
        if payload.get("status") == "running":
            if running is not None and running[0] == command_id:
                return running
            self.out("%-8s %s" % (who, payload.get("name")))
            return command_id, now, self._pose() if who == "duck" else None
        if running is not None:
            text = "%-8s done after %.1f s" % (who, now - running[1])
            here = self._pose()
            if running[2] is not None and here is not None:
                (x0, y0, yaw0), (x, y, yaw) = running[2], here
                text += ", moved %.0f cm, turned %.0f degrees" % (
                    100 * math.hypot(x - x0, y - y0), math.degrees(wrap(yaw - yaw0)))
            if payload.get("error"):
                text += " (%s)" % payload["error"]
            self.out(text)
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--socket", default=ROBOT_SOCKET, help="robotd's socket (of the simulated duck)")
    args = parser.parse_args()

    link, state = robot_link({"socket": args.socket}, "picrawler")
    shadow = Shadow(Duck(link, state), state, out=lambda text: print(text, flush=True))
    link.start()
    until = time.monotonic() + CONNECT_S
    while state.get(1.0) is None:
        if time.monotonic() > until:
            raise SystemExit("shadow: no duck at %s" % args.socket)
        time.sleep(0.1)
    shadow.executor.start()
    shadow.body.on_connect()
    stopping = threading.Event()

    def tick():
        while not stopping.wait(TICK_S):
            shadow.body.tick()

    threading.Thread(target=tick, name="watchdog", daemon=True).start()
    print("shadow: the duck copies the crawler, Ctrl-C ends it", flush=True)
    try:
        for line in sys.stdin:
            message = parse(line)
            if message is not None:
                shadow.on_message(*message)
        print("shadow: the connection to the crawler ended", flush=True)
    except KeyboardInterrupt:
        pass
    shadow.lost()
    stopping.set()
    shadow.executor.shutdown(sit=False)
    link.stop()


if __name__ == "__main__":
    main()
