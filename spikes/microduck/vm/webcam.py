"""This computer's camera as the eyes of the simulated duck (vm.sh start --webcam).

    python webcam.py [--camera "FaceTime HD Camera"] [--port 7911] [--depth MODEL.onnx --depth-port 7912]

Camera: mediad's --sim-camera reads frames over TCP, four bytes of length and
then UYVY, 640x360, lying on its side as the duck's sensor sits in the head. So
the middle of the picture is cut out in portrait format and turned.

Depth sensor: tofd's --sim asks for 8x8 distances ({"op": "tof"}, as the MuJoCo
body answers). A depth network (Depth Anything V2, metric, indoor) estimates them
from the middle square of the same picture, about the sensor's 45 degrees. An
estimate, not a measurement: it shows that something is near, not how many cm.

The network may run on another computer (vm.sh start --remote): there
`webcam.py --depth MODEL.onnx --depth-server PORT` answers pictures with
distances, and here `--depth-at HOST:PORT` asks it.

The camera may be at another computer as well (away.sh): there `--send PORT` gives
its picture as JPEGs to whoever connects, here `--camera tcp://HOST:PORT` takes it.

With --also HOST:PORT the simulator's own sensor counts as well, zone by zone what is nearer:
walls in the simulation, which no camera sees.

Nothing is stored, the ports are on 127.0.0.1, and the camera is on only while
the duck's software reads from it.
"""
import argparse
import json
import os
import socket
import socketserver
import struct
import subprocess
import threading
import time

import numpy as np

WIDTH, HEIGHT, FPS = 640, 360, 15
BYTES = WIDTH * HEIGHT * 2
SIDE, DEPTH_FPS = 518, 2                  # what the network takes
ZONES, FOV_DEG, MAX_MM = 8, 45.0, 4000    # VL53L5CX
MEASURED, NOTHING, NOT_READY = 5, 255, 0  # its status codes
STALE_S = 3.0
MEAN, STD = np.float32([0.485, 0.456, 0.406]), np.float32([0.229, 0.224, 0.225])


def camera_input(camera):
    return ["-f", "avfoundation", "-framerate", "30", "-pixel_format", "nv12", "-video_size", "1280x720", "-i", camera + ":none"]


def send_command(camera):
    return ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", *camera_input(camera),
            "-vf", "fps=%d" % FPS, "-pix_fmt", "yuvj420p", "-c:v", "mjpeg", "-q:v", "5", "-f", "mjpeg", "pipe:1"]


def command(camera, depth_fd=None):
    portrait = "fps=%d,crop=404:720,scale=%d:%d,transpose=2" % (FPS, HEIGHT, WIDTH)
    source = camera_input(camera)
    if camera.startswith(("tcp://", "http://")):       # the clock on arrival: after a gap in the network the pictures are not late for good
        source = ["-fflags", "nobuffer", "-use_wallclock_as_timestamps", "1", "-f", "mjpeg", "-i", camera]
    start = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", *source]
    frames = ["-pix_fmt", "uyvy422", "-f", "rawvideo", "pipe:1"]
    if depth_fd is None:
        return start + ["-vf", portrait] + frames
    square = "fps=%d,crop=720:720,scale=%d:%d" % (DEPTH_FPS, SIDE, SIDE)
    return start + ["-filter_complex", "[0:v]split[a][b];[a]%s[eye];[b]%s[depth]" % (portrait, square),
                    "-map", "[eye]"] + frames + [
                    "-map", "[depth]", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:%d" % depth_fd]


def grid(depth):
    """Depth picture in metres (square, 45 degrees) -> the sensor's (distance_mm, status), row 0 on top,
    column 0 on the left. The sensor reports the length of the beam and the near thing in a zone."""
    n = depth.shape[0] // ZONES * ZONES
    zones = depth[:n, :n].reshape(ZONES, n // ZONES, ZONES, n // ZONES).swapaxes(1, 2).reshape(ZONES, ZONES, -1)
    near = np.percentile(zones, 20, axis=2)
    angles = np.radians((np.arange(ZONES) + 0.5) * FOV_DEG / ZONES - FOV_DEG / 2)
    mm = 1000 * near / (np.cos(angles)[:, None] * np.cos(angles)[None, :])
    seen = np.isfinite(mm) & (mm > 0) & (mm <= MAX_MM)
    return np.where(seen, mm, 0).astype(int).ravel().tolist(), np.where(seen, MEASURED, NOTHING).ravel().tolist()


class Network:
    """Square RGB picture (bytes) -> the sensor's (distance_mm, status)."""

    def __init__(self, model, threads=0):
        import onnxruntime
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        providers = ["CPUExecutionProvider"]
        # on the GPU: the cores are for the VM, and 4 of them took 0.5 s per picture
        if "CoreMLExecutionProvider" in onnxruntime.get_available_providers():
            providers.insert(0, ("CoreMLExecutionProvider", {
                "ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU", "ModelCacheDirectory": os.path.dirname(model)}))
        self.session = onnxruntime.InferenceSession(model, options, providers=providers)

    def look(self, data):
        image = np.frombuffer(data, np.uint8).reshape(SIDE, SIDE, 3).astype(np.float32) / 255
        pixels = np.ascontiguousarray(((image - MEAN) / STD).transpose(2, 0, 1)[None], np.float32)
        return grid(self.session.run(None, {"pixel_values": pixels})[0][0])


class RemoteNetwork:
    """The same, asked of a --depth-server; connects again after an error."""

    def __init__(self, address, timeout=3.0):
        host, port = address.rsplit(":", 1)
        self.address, self.timeout, self.connection = (host, int(port)), timeout, None

    def look(self, data):
        try:
            if self.connection is None:
                sock = socket.create_connection(self.address, self.timeout)
                self.connection = sock, sock.makefile("rb")
            sock, answers = self.connection
            sock.sendall(data)
            line = answers.readline()
            if not line:
                raise OSError("the depth server closed the connection")
            return json.loads(line)
        except (OSError, ValueError) as e:
            if self.connection is not None:
                self.connection[0].close()
                self.connection = None
            raise OSError("depth server: %s" % e) from e


class DepthServer(socketserver.StreamRequestHandler):
    disable_nagle_algorithm = True

    def handle(self):
        size = SIDE * SIDE * 3
        for data in iter(lambda: self.rfile.read(size), b""):
            if len(data) < size:
                return
            self.wfile.write(json.dumps(self.server.network.look(data)).encode() + b"\n")


class Body:
    """The simulator's own depth sensor."""

    def __init__(self, address):
        host, port = address.rsplit(":", 1)
        self.address, self.connection, self.lock = (host, int(port)), None, threading.Lock()

    def frame(self):
        """(distance_mm, status), or None while the simulator does not answer."""
        with self.lock:
            try:
                if self.connection is None:
                    sock = socket.create_connection(self.address, 1.0)
                    self.connection = sock, sock.makefile("rb")
                sock, answers = self.connection
                sock.sendall(b'{"op": "tof"}\n')
                answer = json.loads(answers.readline())
                return answer["distance_mm"], answer["status"]
            except (OSError, ValueError, KeyError):
                if self.connection is not None:
                    self.connection[0].close()
                self.connection = None
                return None


def nearer(one, other):
    """Two frames as one: in every zone what is nearer."""
    zones = []
    for a, b in zip(zip(*one), zip(*other)):
        measured = [z for z in (a, b) if z[1] == MEASURED]
        zones.append(min(measured) if measured else a)
    return [z[0] for z in zones], [z[1] for z in zones]


class Depth:
    def __init__(self, network, body=None):
        self.network, self.body = network, body
        self.answer, self.at = None, 0.0

    def watch(self, pipe):
        """Newest picture first: what arrives while the network runs is skipped."""
        newest, arrived = [None], threading.Condition()

        def read():
            size = SIDE * SIDE * 3
            for data in iter(lambda: pipe.read(size), b""):
                if len(data) < size:
                    break
                with arrived:
                    newest[0] = data
                    arrived.notify()
            with arrived:
                newest.append(b"")
                arrived.notify()

        threading.Thread(target=read, daemon=True).start()
        failing = False
        while True:
            with arrived:
                arrived.wait_for(lambda: newest[0] is not None or len(newest) > 1)
                data, newest[0] = newest[0], None
            if data is None:
                return
            started = time.monotonic()
            first = self.answer is None
            try:
                self.answer = self.network.look(data)
            except OSError as e:          # no distances for STALE_S: the sensor reports "not ready"
                if not failing:
                    print("webcam: %s" % e, flush=True)
                failing = True
                continue
            failing, self.at = False, time.monotonic()
            if first:
                print("webcam: depth works, %.0f ms per picture" % (1000 * (self.at - started)), flush=True)

    def frame(self):
        if self.answer is None or time.monotonic() - self.at > STALE_S:
            distances, status = [0] * ZONES ** 2, [NOT_READY] * ZONES ** 2
        else:
            distances, status = self.answer
        simulated = self.body.frame() if self.body else None
        if simulated:
            distances, status = nearer((distances, status), simulated)
        return {"rows": ZONES, "cols": ZONES, "distance_mm": distances, "status": status}


class Camera(socketserver.BaseRequestHandler):

    def handle(self):
        server = self.server
        if not server.free.acquire(timeout=3):      # one reader: a camera opens once
            return
        read_fd = write_fd = None
        if server.depth:
            read_fd, write_fd = os.pipe()
        process = subprocess.Popen(command(server.name, write_fd), stdout=subprocess.PIPE,
                                   pass_fds=() if write_fd is None else (write_fd,))
        if server.depth:
            os.close(write_fd)
            threading.Thread(target=server.depth.watch, args=(os.fdopen(read_fd, "rb"),), daemon=True).start()
        print("webcam: on", flush=True)
        try:
            for frame in iter(lambda: process.stdout.read(BYTES), b""):
                if len(frame) < BYTES:
                    break
                self.request.sendall(struct.pack("<I", BYTES) + frame)
            print("webcam: no picture; may this terminal use the camera (System Settings, Privacy)?", flush=True)
        except OSError:
            pass
        finally:
            process.kill()
            process.wait()
            server.free.release()
            print("webcam: off", flush=True)


class Sender(socketserver.BaseRequestHandler):

    def handle(self):
        if not self.server.free.acquire(timeout=3):
            return
        process = subprocess.Popen(send_command(self.server.name), stdout=subprocess.PIPE)
        print("webcam: on", flush=True)
        try:
            for data in iter(lambda: process.stdout.read1(1 << 16), b""):
                self.request.sendall(data)
            print("webcam: no picture; may this terminal use the camera (System Settings, Privacy)?", flush=True)
        except OSError:
            pass
        finally:
            process.kill()
            process.wait()
            self.server.free.release()
            print("webcam: off", flush=True)


class DepthSensor(socketserver.StreamRequestHandler):
    disable_nagle_algorithm = True

    def handle(self):
        for line in self.rfile:
            asked = json.loads(line).get("op")
            answer = self.server.depth.frame() if asked == "tof" else {"ok": asked == "hello"}
            try:
                self.wfile.write(json.dumps(answer).encode() + b"\n")
            except OSError:
                return


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", default="FaceTime HD Camera")
    parser.add_argument("--port", type=int, default=7911)
    parser.add_argument("--depth", metavar="MODEL", help="also be the depth sensor")
    parser.add_argument("--depth-port", type=int, default=7912)
    parser.add_argument("--depth-at", metavar="HOST:PORT", help="ask the depth server there instead of --depth")
    parser.add_argument("--also", metavar="HOST:PORT", help="the simulator, whose own depth sensor counts too")
    parser.add_argument("--depth-server", type=int, metavar="PORT", help="no camera, only answer depth questions")
    parser.add_argument("--send", type=int, metavar="PORT", help="only send the camera's picture to another computer")
    args = parser.parse_args()
    if args.send:
        server = Server(("127.0.0.1", args.send), Sender)
        server.name, server.free = args.camera, threading.Lock()
        server.serve_forever()
    if args.depth_server:
        server = Server(("127.0.0.1", args.depth_server), DepthServer)
        server.network = Network(args.depth, threads=8)
        print("webcam: depth server ready", flush=True)
        server.serve_forever()
    network = RemoteNetwork(args.depth_at) if args.depth_at else Network(args.depth) if args.depth else None
    server = Server(("127.0.0.1", args.port), Camera)
    server.name, server.free, server.depth = args.camera, threading.Lock(), Depth(network, Body(args.also) if args.also else None) if network else None
    if server.depth:
        sensor = Server(("127.0.0.1", args.depth_port), DepthSensor)
        sensor.depth = server.depth
        threading.Thread(target=sensor.serve_forever, daemon=True).start()
    server.serve_forever()


if __name__ == "__main__":
    main()
