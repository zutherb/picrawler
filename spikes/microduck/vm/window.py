"""The simulator's window on another computer than the simulator (away.sh).

    python window.py --serve 7915 --port 7811 ...     body_server, headless, and its state on 127.0.0.1:7915

cockpit.py takes the state and draws. Only the window: robotd asks the body for its sensors and sends targets 50 times a second, and an
exchange over Wi-Fi took 11 ms in the median and over 100 ms at times, so the physics stay next to
robotd. Both sides load the same scene; what is sent is qpos, 30 times a second, always the newest.

With --stage the scene is a room with a second duck (stage.py), seen by the duck's own camera; the
connection then takes JSON lines for that duck, see tell().

The scene gets a wall and a box to run into (OBSTACLES): the duck's depth sensor measures them.
"""
import array
import json
import math
import pathlib
import socket
import socketserver
import struct
import sys
import threading
import time

FPS = 30
# name, middle and half size in m, colour; the duck starts at 0, 0 and looks along x
OBSTACLES = (("wall", (1.5, 0.0, 0.15), (0.04, 0.9, 0.15), (0.62, 0.40, 0.32, 1.0)),
             ("box", (0.6, 0.9, 0.12), (0.12, 0.12, 0.12), (0.45, 0.50, 0.58, 1.0)))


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
        if self.server.friend:
            threading.Thread(target=self.listen, daemon=True).start()
        number = 0
        try:
            while True:
                number, data = self.server.state.after(number)
                self.request.sendall(struct.pack("<I", len(data)) + data)
                time.sleep(1 / FPS)
        except OSError:
            pass

    def listen(self):
        try:
            for line in self.request.makefile("rb"):
                self.server.friend.told(json.loads(line))
        except (OSError, ValueError, TypeError) as e:
            print("window: %s" % e, flush=True)


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    friend = None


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


def tell(port, message):
    """Something for the second duck (stage.Friend.told)."""
    with socket.create_connection(("127.0.0.1", port), 5) as sock:
        sock.sendall(json.dumps(message).encode() + b"\n")
        sock.recv(4)            # the handler listens by now


def world(scene, staged=False):
    """The scene with the obstacles, the same for the physics there and the picture here."""
    import mujoco
    spec = mujoco.MjSpec.from_file(str(scene))
    if staged:
        import stage
        stage.build(spec, pathlib.Path(scene).with_name("robot_groundcontact_backlash.xml"))
        model = spec.compile()
        for i in range(model.nu):          # nothing drives the second duck, its pose is set
            if model.actuator(i).name.startswith(stage.PREFIX):
                model.actuator_gainprm[i] = model.actuator_biasprm[i] = 0
        return model
    for name, pos, size, rgba in OBSTACLES:
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=rgba)
    return spec.compile()


def upright_camera(camera, to_uyvy):
    """body_server's camera, but with the lens as vm.sh tells it to the vision service (45 x 73 degrees), and
    lying on its side like the real sensor's picture, as webcam.py sends it."""
    import mujoco
    import numpy as np

    class Upright(camera):
        def __init__(self, model, name):
            super().__init__(model, name)
            self.renderer.close()
            model.cam_fovy[self.camera] = 2 * math.degrees(math.atan(math.tan(math.radians(22.5)) * 16 / 9))
            model.vis.global_.offwidth, model.vis.global_.offheight = 640, 640
            self.renderer = mujoco.Renderer(model, height=640, width=360)

        def render(self, world):
            with world.lock:
                self.renderer.update_scene(world.data, camera=self.camera)
            for flag in (mujoco.mjtRndFlag.mjRND_SHADOW, mujoco.mjtRndFlag.mjRND_REFLECTION):
                self.renderer.scene.flags[flag] = 0
            packed = to_uyvy(np.rot90(self.renderer.render()))
            with self.lock:
                self.latest = packed

    return Upright


def serve(port, args, staged=False):
    from mjlab_microduck.sim import body_server
    state, step, friend = State(), body_server.World.step, None

    def step_and_tell(world, times=1):
        step(world, times)
        if friend:
            with world.lock:
                n = len(world.data.qpos) // 2
                world.data.qpos[n:] = friend.step(times * world.model.opt.timestep)
                world.data.qvel[len(world.data.qvel) // 2:] = 0
        state.put(world.data.qpos)

    body_server.World.step = step_and_tell
    body_server.build_world = lambda scene, count: world(scene, staged)
    if staged:
        import mujoco
        import stage
        from mjlab_microduck.sim import camera
        alone = mujoco.MjModel.from_xml_path(args[args.index("--scene") + 1])
        friend = stage.Friend(alone.key("STAND").qpos.tolist())
        body_server.Camera = upright_camera(body_server.Camera, camera.to_uyvy)
    server = Server(("127.0.0.1", port), Handler)
    server.state, server.friend = state, friend
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sys.argv = ["body_server", "--headless", *args]
    body_server.main()


def main(argv):
    if len(argv) > 2 and argv[0] == "--serve":
        serve(int(argv[1]), [a for a in argv[2:] if a != "--stage"], "--stage" in argv)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
