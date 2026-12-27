"""JSON-RPC over a unix socket to the Microduck's own daemons (robotd, tofd), for the
duck side of every service (services/body/microduck, services/sensor_*/microduck.py).

One JSON object per line, both ways (duck-ipc-proto in pollen-robotics/microduck).
Requests carry an id and are answered; notifications carry none. The link
reconnects by itself: a daemon restarts with every update of the duck.
"""
import json
import socket
import threading
import time

API_VERSION = 79            # duck-ipc-proto this was written against; robotd does not refuse others
ANSWER_S = 1.0
RETRY_S = (0.5, 5.0)        # pause between connection attempts, first and longest
BOARD = "microduck"         # `board` in a service's config
ROBOT_SOCKET = "/run/robotd.sock"
TOF_SOCKET = "/run/tofd/tof.sock"
STATE_HZ = 20
UP_POLICIES = ("walk", "stand")          # robot.state "policy" while it is on its feet and free


class DuckError(Exception):
    """The daemon is not reachable, did not answer, or refused."""


def unix_connect(path):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.settimeout(ANSWER_S)
        sock.connect(path)
        sock.settimeout(None)
    except OSError:
        sock.close()
        raise
    return sock


class DuckLink:
    """Connection to one daemon. client: the name to greet with, shown as robot.state's
    move.source; None for tofd, which refuses a greeting. on_connect(link) runs after every (re)connect and may send
    requests; on_notify(method, params) gets what the daemon pushes, on the reader thread."""

    def __init__(self, path, client, on_connect=None, on_notify=None, connect=unix_connect, log=print):
        self.path = path
        self.client = client
        self.on_connect = on_connect
        self.on_notify = on_notify
        self.log = log
        self._connect = connect
        self._sock = None
        self._write = threading.Lock()
        self._lock = threading.Lock()
        self._waiting = {}                 # id -> [Event, reply]
        self._next_id = 0
        self._closing = threading.Event()
        self._thread = None
        self.connected = False             # set once on_connect went through

    def start(self):
        self._thread = threading.Thread(target=self._run, name="duck-link", daemon=True)
        self._thread.start()

    def stop(self):
        self._closing.set()
        self._drop(self._sock)
        if self._thread is not None:
            self._thread.join(2.0)

    def notify(self, method, params=None):
        self._send({"method": method, "params": params or {}})

    def cast(self, method, params=None):
        """A request whose answer nobody waits for (a stop must not block its caller)."""
        with self._lock:
            self._next_id += 1
            call_id = self._next_id
        self._send({"id": call_id, "method": method, "params": params or {}})

    def request(self, method, params=None, timeout=ANSWER_S):
        """The call's result; raises DuckError."""
        waiter = [threading.Event(), None]
        with self._lock:
            self._next_id += 1
            call_id = self._next_id
            self._waiting[call_id] = waiter
        message = {"id": call_id, "method": method}
        if params is not None:
            message["params"] = params
        try:
            self._send(message)
            if not waiter[0].wait(timeout):
                raise DuckError("%s: no answer" % method)
        finally:
            with self._lock:
                self._waiting.pop(call_id, None)
        reply = waiter[1]
        if reply is None:
            raise DuckError("%s: connection lost" % method)
        if "error" in reply:
            error = reply["error"]
            raise DuckError("%s: %s" % (method, error.get("message", error) if isinstance(error, dict) else error))
        return reply.get("result")

    def intent(self, method, params=None):
        """A request that the robot may refuse ({"accepted": false, "reason": ...})."""
        result = self.request(method, params)
        if isinstance(result, dict) and result.get("accepted") is False:
            raise DuckError(result.get("reason") or "%s refused" % method)
        return result

    # --- internals ---

    def _send(self, message):
        line = json.dumps(dict(jsonrpc="2.0", **message), separators=(",", ":")).encode() + b"\n"
        sock = self._sock
        if sock is None:
            raise DuckError("not connected to %s" % self.path)
        try:
            with self._write:
                sock.sendall(line)
        except OSError as e:
            self._drop(sock)
            raise DuckError("connection to %s lost: %s" % (self.path, e))

    def _drop(self, sock):
        if sock is None:
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)     # wakes the reader, which cleans up
        except OSError:
            pass

    def _run(self):
        pause, reported = RETRY_S[0], None
        while not self._closing.is_set():
            error = self._session()
            if error is None:                   # it worked for a while: try again soon
                pause, reported = RETRY_S[0], None
            elif error != reported:             # once, not every few seconds
                reported = error
                self.log("duck: %s: %s" % (self.path, error))
            self._closing.wait(pause)
            pause = min(pause * 2, RETRY_S[1])

    def _session(self):
        """One connection until it ends. Returns why it never worked, else None."""
        try:
            sock = self._connect(self.path)
        except OSError as e:
            return str(e)
        self._sock = sock
        reader = threading.Thread(target=self._read, args=(sock,), name="duck-reader", daemon=True)
        reader.start()
        error = None
        try:
            if self.client is not None:
                self.request("hello", {"api_version": API_VERSION, "client": self.client})
            if self.on_connect is not None:
                self.on_connect(self)
            self.connected = reader.is_alive()
            self.log("duck: connected to %s" % self.path)
        except DuckError as e:
            error = str(e)
            self._drop(sock)
        reader.join()
        self.connected = False
        if error is None and not self._closing.is_set():
            self.log("duck: connection to %s lost" % self.path)
        return error

    def _read(self, sock):
        try:
            with sock.makefile("rb") as lines:
                for line in lines:
                    self._handle(line)
        except (OSError, ValueError):
            pass
        finally:
            self.connected = False
            self._sock = None
            sock.close()
            with self._lock:
                waiting, self._waiting = list(self._waiting.values()), {}
            for waiter in waiting:
                waiter[0].set()

    def _handle(self, line):
        try:
            message = json.loads(line)
        except ValueError:
            return
        if not isinstance(message, dict):
            return
        if "method" in message:
            if self.on_notify is not None:
                self.on_notify(message["method"], message.get("params") or {})
            return
        with self._lock:
            waiter = self._waiting.get(message.get("id"))
        if waiter is not None:
            waiter[1] = message
            waiter[0].set()


class Latest:
    """The newest pushed message of one kind, with its age."""

    def __init__(self, mono=time.monotonic):
        self._mono = mono
        self._value = None                 # (payload, received at)

    def set(self, payload):
        self._value = (payload, self._mono())

    def get(self, max_age_s):
        value = self._value
        return value[0] if value is not None and self._mono() - value[1] <= max_age_s else None


def robot_link(duck_cfg, client, log=print):
    """(link to robotd, newest robot.state) from a config's [duck]; the link still has to be started."""
    state = Latest()
    link = DuckLink(
        duck_cfg.get("socket", ROBOT_SOCKET), client,
        on_connect=lambda link: link.request("robot.subscribe", {"hz": STATE_HZ}),
        on_notify=lambda method, params: state.set(params) if method == "robot.state" else None, log=log)
    return link, state


def head_imu_link(duck_cfg, client, log=print):
    """(link, newest sample of the IMU in the head); the link still has to be started. A connection
    of its own: robotd sends nothing else on it. As on the RK3566 board; on the Zero 3W prototype
    tofd reads this IMU, and robotd's answer says so."""
    samples = Latest()

    def subscribe(link):
        answer = link.request("head_imu.stream") or {}
        if answer.get("unavailable"):
            log("duck: head IMU: %s" % answer["unavailable"])
    link = DuckLink(
        duck_cfg.get("socket", ROBOT_SOCKET), client, on_connect=subscribe,
        on_notify=lambda method, params: samples.set(params) if method == "head_imu.frame" else None, log=log)
    return link, samples


def tof_link(duck_cfg, log=print):
    """(link to tofd, newest depth frame); the link still has to be started."""
    depth = Latest()
    link = DuckLink(
        duck_cfg.get("tof_socket", TOF_SOCKET), None,       # tofd takes no greeting
        on_connect=lambda link: link.request("tof.stream"),
        on_notify=lambda method, params: depth.set(params) if "distance_mm" in params else None, log=log)
    return link, depth
