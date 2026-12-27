"""Stands in for a Microduck's robotd and tofd: the JSON-RPC our services use, and a
duck that moves exactly as told (no gait, no balance). Also runs by itself:

    python -m tests.fake_duck <directory for robotd.sock and tof.sock>
"""
import json
import math
import os
import socket
import sys
import threading
import time

STATE_S = 0.02
DEADMAN_S = 0.5
CLEAR = 255


class FakeDuck:

    def __init__(self, rise_s=0.1, wall_m=None):
        self.rise_s = rise_s
        self.wall_m = wall_m                 # x of a wall; None: open floor
        self.lock = threading.RLock()
        self.calls = []                      # (method, params) as received
        self.enabled = self.up = self.sitting = False
        self.stuck = False                   # the legs do nothing
        self.falls = 0                       # got up again
        self.picks = 0                       # ground_pick: beak to the floor and up
        self.move, self.source, self.moved_at = (0.0, 0.0), None, 0.0
        self.x = self.y = self.yaw = 0.0
        self.extra = {}                      # merged into robot.state: autonomous, soccer
        self.safety = {}                     # merged into its safety
        self.closing = threading.Event()
        self.sockets = []
        self.rising = None                   # when it stands
        self.updated_at = time.monotonic()

    # --- what it does ---

    def call(self, client, method, params):
        with self.lock:
            self.calls.append((method, params))
            if method == "hello":
                client["name"] = params["client"]
                return {}
            if method == "robot.subscribe":
                client["subscribed"] = True
                return {"accepted": True}
            if method == "head_imu.stream":
                return {"accepted": True, "sensor": "LSM6DSV16X", "hz": 60}
            if method == "robot.move":
                self.move, self.source, self.moved_at = (params["vx"], params["vyaw"]), client.get("name"), time.monotonic()
                return {"accepted": True}
            if method == "robot.stop":
                self.move = (0.0, 0.0)
                return {"accepted": True}
            if method == "robot.enable":
                self.enabled = params["on"]
                if not self.enabled:
                    self.up = False
                elif self.safety.pop("fallen", False):          # the walking policy gets up
                    self.falls += 1
                if self.enabled and not self.up and not self.sitting:
                    self.rising = time.monotonic() + self.rise_s
                return {"accepted": True}
            if method == "robot.autonomous":
                self.extra["autonomous"] = params["active"]
                return {"accepted": True}
            if method == "robot.policies":
                return {"homed": self.enabled, "sitting": self.sitting}
            if method == "robot.health":
                return {"battery": {"volts": 7.6, "percent": 60.0}}
            if method == "robot.look":
                return {"accepted": True}
            if method == "robot.do":
                if not self.enabled:
                    return {"accepted": False, "reason": "not enabled"}
                if params["skill"] == "sit_toggle":
                    if self.sitting:
                        self.sitting, self.rising = False, time.monotonic() + self.rise_s
                    else:
                        self.sitting, self.up = True, False
                elif params["skill"] == "ground_pick":
                    self.picks += 1
                    self.up, self.rising = False, time.monotonic() + 0.5
                return {"accepted": True}
        raise KeyError(method)

    def state(self):
        with self.lock:
            now = time.monotonic()
            dt, self.updated_at = now - self.updated_at, now
            if self.rising is not None and now >= self.rising:
                self.up, self.rising = True, None
            stale = now - self.moved_at > DEADMAN_S
            vx, wz = (0.0, 0.0) if stale or not self.up or self.stuck else self.move
            self.yaw = math.remainder(self.yaw + wz * dt, 2 * math.pi)
            self.x += vx * math.cos(self.yaw) * dt
            self.y += vx * math.sin(self.yaw) * dt
            return dict({
                "move": {"requested": [*self.move, 0.0], "source": self.source, "limited_by": ["deadman"] if stale else []},
                "policy": "walk" if self.up else "sit" if self.sitting else "held",
                "safety": dict({"fallen": False, "picked_up": False, "gravity": [0.0, 0.0, -1.0]}, **self.safety),
                "odom": {"position": [self.x, self.y, 0.12], "yaw": self.yaw},
                "imu": {"gyro": [0.0, 0.0, wz], "quat": [math.cos(self.yaw / 2), 0.0, 0.0, math.sin(self.yaw / 2)]},
                "frames": {"tof": {"pos": [0.08, 0.0, 0.11], "quat": [1.0, 0.0, 0.0, 0.0]}},
            }, **self.extra)

    @staticmethod
    def head_imu():
        """The head looks 20 degrees down."""
        half = math.radians(10)
        return {"quat": [math.cos(half), 0.0, math.sin(half), 0.0], "gyro": [0.0, 0.0, 0.0], "accel": [0.0, 0.0, 9.81]}

    def depth(self):
        """A wall across the way, seen by the level rows; nothing elsewhere."""
        with self.lock:
            gap = None if self.wall_m is None else self.wall_m - self.x - 0.08
            seen = gap is not None and gap < 2.0 and abs(self.yaw) < 0.5
        rows = [[int(gap * 1000)] * 8 if seen and row in (3, 4) else [0] * 8 for row in range(8)]
        status = [[5] * 8 if seen and row in (3, 4) else [CLEAR] * 8 for row in range(8)]
        return {"distance_mm": sum(rows, []), "status": sum(status, [])}

    # --- its sockets ---

    def listen(self, path, serve):
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(path)
        server.listen(8)
        self.sockets.append(server)

        def accept():
            while not self.closing.is_set():
                try:
                    sock, _ = server.accept()
                except OSError:
                    return
                self.sockets.append(sock)
                threading.Thread(target=serve, args=(sock,), daemon=True).start()
        threading.Thread(target=accept, daemon=True).start()

    def start(self, directory):
        self.robotd, self.tofd = os.path.join(directory, "robotd.sock"), os.path.join(directory, "tof.sock")
        self.listen(self.robotd, self.serve_robotd)
        self.listen(self.tofd, self.serve_tofd)
        return self

    def drop(self):
        """Every connection ends, as when robotd restarts."""
        for sock in self.sockets[2:]:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def stop(self):
        self.closing.set()
        self.drop()
        for sock in self.sockets:
            sock.close()

    def serve_robotd(self, sock):
        client = {}
        write = threading.Lock()

        def send(message):
            with write:
                sock.sendall(json.dumps(message).encode() + b"\n")

        def push(method, params):
            while not self.closing.wait(STATE_S):
                try:
                    send({"jsonrpc": "2.0", "method": method, "params": params()})
                except OSError:
                    return

        for line in sock.makefile("rb"):
            message = json.loads(line)
            try:
                answer = {"result": self.call(client, message["method"], message.get("params") or {})}
            except KeyError as e:
                answer = {"error": {"code": -32601, "message": "unknown method %s" % e}}
            if "id" in message:
                try:
                    send(dict(answer, id=message["id"]))
                except OSError:
                    return
            if message["method"] == "head_imu.stream":
                threading.Thread(target=push, args=("head_imu.frame", self.head_imu), daemon=True).start()
            if message["method"] == "robot.subscribe" and client.pop("subscribed", False):
                threading.Thread(target=push, args=("robot.state", self.state), daemon=True).start()

    def serve_tofd(self, sock):
        for line in sock.makefile("rb"):
            message = json.loads(line)
            if message["method"] != "tof.stream":       # as tofd, a hello included
                sock.sendall(json.dumps({"id": message["id"], "error": {"message": "tofd serves tof.stream"}}).encode() + b"\n")
                continue
            sock.sendall(json.dumps({"id": message["id"], "result": {"accepted": True}}).encode() + b"\n")

            def push():
                while not self.closing.wait(1 / 15):
                    try:
                        sock.sendall(json.dumps({"method": "tof.frame", "params": self.depth()}).encode() + b"\n")
                    except OSError:
                        return
            threading.Thread(target=push, daemon=True).start()


if __name__ == "__main__":
    duck = FakeDuck(rise_s=2.0, wall_m=1.0).start(sys.argv[1])
    for path in (duck.robotd, duck.tofd):
        os.chmod(path, 0o660)
    threading.Event().wait()
