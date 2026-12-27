"""The simulator's window on another computer than the simulator (away.sh).

    python window.py --serve 7915 --port 7811 ...     body_server, headless, and its state on 127.0.0.1:7915

cockpit.py takes the state and draws. Only the window: robotd asks the body for its sensors and sends targets 50 times a second, and an
exchange over Wi-Fi took 11 ms in the median and over 100 ms at times, so the physics stay next to
robotd. Both sides load the same scene; what is sent is qpos, 30 times a second, always the newest.
"""
import array
import socket
import socketserver
import struct
import sys
import threading
import time

FPS = 30


class State:
    """The newest qpos, for any number of windows."""

    def __init__(self):
        self.changed, self.data, self.number = threading.Condition(), b"", 0

    def put(self, qpos):
        with self.changed:
            self.data, self.number = array.array("d", qpos).tobytes(), self.number + 1
            self.changed.notify_all()

    def after(self, number, timeout=5.0):
        with self.changed:
            self.changed.wait_for(lambda: self.number > number, timeout)
            return self.number, self.data


class Handler(socketserver.BaseRequestHandler):

    def handle(self):
        self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.request.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8192)      # a slow network: skip, do not queue
        number = 0
        try:
            while True:
                number, data = self.server.state.after(number)
                self.request.sendall(struct.pack("<I", len(data)) + data)
                time.sleep(1 / FPS)
        except OSError:
            pass


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def states(port):
    """qpos of a --serve, until the connection ends."""
    with socket.create_connection(("127.0.0.1", port), 5) as sock, sock.makefile("rb") as stream:
        while True:
            head = stream.read(4)
            if len(head) < 4:
                return
            data = stream.read(struct.unpack("<I", head)[0])
            if len(data) % 8:
                return
            yield array.array("d", data)


def serve(port, args):
    from mjlab_microduck.sim import body_server
    state, step = State(), body_server.World.step

    def step_and_tell(world, times=1):
        step(world, times)
        state.put(world.data.qpos)

    body_server.World.step = step_and_tell
    server = Server(("127.0.0.1", port), Handler)
    server.state = state
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sys.argv = ["body_server", "--headless", *args]
    body_server.main()


def main(argv):
    if len(argv) > 2 and argv[0] == "--serve":
        serve(int(argv[1]), argv[2:])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
