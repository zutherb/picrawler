"""The PiCrawler in MuJoCo, in a window, driven with the keyboard.

    uv venv --python 3.12 VENV && uv pip install --python VENV/bin/python mujoco numpy ai-edge-litert
    VENV/bin/mjpython -m learned_locomotion.mujoco_sim [--gait policy|trot|classic]     (Linux: python)
    VENV/bin/python -m learned_locomotion.mujoco_sim --check                             no window, prints speeds

Same body (picrawler.urdf), servo model and data contract as the PyBullet
environment (sim_env.py), without its randomization:
- policy: the deployed gait (policies/gait_policy_int8.tflite) on top of the trot
- trot: the trot alone
- classic: the robot's own code (picrawler.Picrawler with a simulated servo
  board), which also does the poses and dances

Until a key is pressed it shows a round of everything. The IMU is perfect, the
ultrasonic sensor is a single ray, the camera's motion is missing (the policy
is trained for that). Contacts differ from Bullet's, so do the speeds.
"""
import argparse
import collections
import math
import os
import re
import threading
import time

import mujoco
import numpy as np

from learned_locomotion import common
from picrawler import Picrawler, board

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(HERE, "policies", "gait_policy_int8.tflite")
SUBSTEPS = 20
# nominal values of sim_env.py, which needs PyBullet to import
STIFFNESS_NM_RAD, SERVO_NM, SERVO_RAD_S, JOINT_DAMPING = 0.7, 0.40, 6.2, 0.02
DEADBAND_RAD, SERVO_DELAY = math.radians(0.5), 1
FRICTION = 0.5
ULTRASONIC_M = (0.0, 0.067, 0.002)
LEGS = ("rf", "lf", "lr", "rr")
GAITS = ("policy", "trot", "classic")
CLASSIC_SPEED = 80
START_Z = common.STANCE_MM / 1000 + 0.012
# name, middle, half size (m), colour; the crawler starts at 0, 0 and looks along y
WORLD = (("sill", (0.0, 0.45, 0.003), (0.35, 0.02, 0.003), (0.55, 0.40, 0.25, 1)),
         ("box", (0.0, 1.30, 0.08), (0.18, 0.05, 0.08), (0.80, 0.35, 0.25, 1)))
UP, DOWN, LEFT, RIGHT, ENTER, COMMA, PERIOD, SLASH, SEMICOLON, QUOTE = 265, 264, 263, 262, 257, 44, 46, 47, 59, 39
DRIVE = {UP: (1.0, 0.0), DOWN: (-0.5, 0.0), LEFT: (0.0, 1.0), RIGHT: (0.0, -1.0), ENTER: (0.0, 0.0)}
ACTIONS = {PERIOD: "wave", SLASH: "dance", SEMICOLON: "push up", QUOTE: "sit"}
HELP = "arrows  drive\nEnter  stop\n,  gait\n.  wave\n/ (German -)  dance\n; (German \u00f6)  push up\n' (German \u00e4)  sit"
# seconds, gait, command or action
ROUND = ((2, "policy", (0.0, 0.0)), (9, "policy", (1.0, 0.0)), (6, "policy", (0.0, 1.0)), (6, "policy", (1.0, 0.0)),
         (1, "policy", (0.0, 0.0)), (6, "classic", "wave"), (12, "classic", (1.0, 0.0)), (12, "classic", "dance"))


def build(furnish=None):
    """The crawler on a floor; furnish(spec, solid) puts something else there than WORLD."""
    text = open(os.path.join(HERE, "picrawler.urdf"), encoding="utf-8").read()
    text = re.sub(r'(<robot name="picrawler">)',
                  r'\1<mujoco><compiler discardvisual="false" fusestatic="false"/></mujoco>', text)
    spec = mujoco.MjSpec.from_string(text)
    spec.option.timestep = common.DT / SUBSTEPS
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    for geom in spec.geoms:                   # the robot touches the world, not itself, as in PyBullet
        if geom.contype or geom.conaffinity:
            geom.contype, geom.conaffinity, geom.group, geom.friction[0] = 1, 0, 3, FRICTION
    for joint in spec.joints:
        joint.damping = (JOINT_DAMPING, 0, 0)
    spec.body("torso").add_freejoint()
    world, box, plane = spec.worldbody, mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_PLANE
    spec.add_texture(name="floor", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=(0.80, 0.66, 0.48), rgb2=(0.72, 0.58, 0.41), width=256, height=256)
    floor = spec.add_material(name="floor", texrepeat=(5, 5), texuniform=True)
    floor.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor"
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=(0.93, 0.93, 0.90), rgb2=(0.60, 0.66, 0.74), width=256, height=1536)
    solid = {"contype": 0, "conaffinity": 1, "friction": (FRICTION, 0.005, 0.0001)}
    world.add_geom(name="floor", type=plane, size=(5, 5, 0.1), material="floor", **solid)
    if furnish is not None:
        furnish(spec, solid)
    else:
        for name, pos, size, rgba in WORLD:
            world.add_geom(name=name, type=box, pos=pos, size=size, rgba=rgba, **solid)
    world.add_light(type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=(0.5, -0.5, 2.0), dir=(-0.2, 0.2, -1.0),
                    diffuse=(0.7, 0.7, 0.7))
    return spec.compile()


class Crawler:
    """Body and servos. targets: (4, 3) URDF joint angles the servos are told."""

    def __init__(self, furnish=None):
        self.model = build(furnish)
        self.data = mujoco.MjData(self.model)
        joints = [self.model.joint("%s_%s" % (leg, part)) for leg in LEGS for part in ("hip", "femur", "knee")]
        self.qpos = np.array([j.qposadr[0] for j in joints])
        self.dofs = np.array([j.dofadr[0] for j in joints])
        self.torso = self.model.body("torso").id
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        stance = common.joint_angles(common.servo_angles(common.foot_targets(0.0, 0.0, 0.0, np.zeros(12))))
        self.data.qpos[2] = START_Z
        self.data.qpos[self.qpos] = stance.ravel()
        self.aim = stance.copy()
        self.queue = collections.deque([stance] * (SERVO_DELAY + 1), maxlen=SERVO_DELAY + 1)
        mujoco.mj_forward(self.model, self.data)

    def step(self, targets):
        """One control step (20 ms): the servo model of sim_env._servo and _drive."""
        self.queue.append(np.array(targets))
        late = self.queue[0]
        self.aim = np.where(np.abs(late - self.aim) > DEADBAND_RAD, late, self.aim)
        for _ in range(SUBSTEPS):
            push = np.clip(STIFFNESS_NM_RAD * (self.aim.ravel() - self.data.qpos[self.qpos]), -SERVO_NM, SERVO_NM)
            fading = np.clip(1.0 - np.sign(push) * self.data.qvel[self.dofs] / SERVO_RAD_S, 0.0, 1.0)
            self.data.qfrc_applied[self.dofs] = push * fading
            mujoco.mj_step(self.model, self.data)

    def imu(self):
        """(roll, pitch, gx, gy, gz), signs as in common.py."""
        rot = self.data.xmat[self.torso].reshape(3, 3)
        gyro = self.data.qvel[3:6]                 # a free joint's rotation is in the body's own axes
        return (-math.asin(np.clip(rot[2, 0], -1, 1)), math.asin(np.clip(rot[2, 1], -1, 1)), *gyro)

    def yaw(self):
        rot = self.data.xmat[self.torso].reshape(3, 3)
        return math.atan2(-rot[0, 1], rot[1, 1])

    def distance(self):
        """Free way ahead in units of OBSTACLE_RANGE_M."""
        rot = self.data.xmat[self.torso].reshape(3, 3)
        ahead = np.array([rot[0, 1], rot[1, 1], 0.0])
        ahead /= max(1e-6, np.linalg.norm(ahead))
        hit = mujoco.mj_ray(self.model, self.data, self.data.xpos[self.torso] + rot @ np.array(ULTRASONIC_M), ahead,
                            None, 1, self.torso, np.zeros(1, np.int32))
        return min(1.0, hit / common.OBSTACLE_RANGE_M) if hit >= 0 else 1.0

    def fallen(self):
        return self.data.xmat[self.torso][8] < math.cos(0.7)


class Policy:
    """The trot, with the trained corrections or without; as services/body/walker.py runs it."""

    def __init__(self):
        from ai_edge_litert.interpreter import Interpreter
        self.net = Interpreter(model_path=MODEL, num_threads=1)
        self.net.allocate_tensors()
        self.inp, self.out = self.net.get_input_details()[0], self.net.get_output_details()[0]
        self.reset()

    def reset(self):
        self.count, self.last, self.before, self.filtered = 0, np.zeros(12, np.float32), np.zeros(12, np.float32), np.zeros(12)
        self.used = (0.0, 0.0)

    def targets(self, crawler, command, learned=True):
        phase, distance = common.phase_at(self.count), crawler.distance()
        vx, wz = self.used = common.ramp(self.used, (common.effective_vx(command[0], distance), command[1]))
        action = np.zeros(12, np.float32)
        if learned:
            obs = common.build_observation(phase, vx, wz, crawler.imu(), None, distance, self.last, self.before)
            self.net.set_tensor(self.inp["index"], common.quantize(obs.reshape(1, -1), *self.inp["quantization"]))
            self.net.invoke()
            action = common.dequantize(self.net.get_tensor(self.out["index"]), *self.out["quantization"]).reshape(-1)
        self.filtered = common.smooth(action, self.filtered)
        self.before, self.last = self.last, action
        self.count += 1
        return common.joint_angles(common.servo_angles(common.foot_targets(phase, vx, wz, self.filtered)))


class Memory:
    """No servo offsets, no file, no pins."""

    def load(self):
        return [0.0] * 12

    def save(self, offsets):
        pass

    def write(self, channel, angle):
        pass


class Classic:
    """The robot's own gaits. They block while servos move, so they run in a thread, on the simulation's clock."""

    def __init__(self, clock):
        self.clock, self.wanted, self.busy, self.ended = clock, None, False, False
        nothing = Memory()
        self.bank = board.ServoBank(nothing, 12, nothing, init_angles=Picrawler.sitting_angles(), sleep=lambda s: None)
        self.bank._sleep, self.bank._clock = self.sleep, clock
        self.crawler = Picrawler(servos=self.bank)
        threading.Thread(target=self.run, daemon=True).start()

    def sleep(self, seconds):
        until = self.clock() + seconds
        while self.clock() < until - 1e-9 and not self.ended:
            time.sleep(0.0005)

    def run(self):
        while not self.ended:
            name = self.wanted
            if name is None:
                time.sleep(0.005)
                continue
            self.busy = True
            for frame in self.crawler.iter_action(name):
                self.crawler.do_step(frame, speed=CLASSIC_SPEED)
                if self.wanted != name or self.ended:
                    break
            if self.wanted == name and name in ("stand", *ACTIONS.values()):      # once; a walk goes on
                self.wanted = None
            self.busy = False

    def targets(self):
        return common.joint_angles(np.array(self.bank.servo_positions, np.float64).reshape(4, 3))


def classic_name(command):
    if isinstance(command, str):
        return command
    vx, wz = command
    if wz:
        return "turn left" if wz > 0 else "turn right"
    return "forward" if vx > 0 else "backward" if vx < 0 else "stand"


class Sim:
    def __init__(self, gait="policy"):
        self.crawler, self.policy = Crawler(), Policy()
        self.classic = Classic(lambda: self.crawler.data.time)
        self.gait, self.command = gait, (0.0, 0.0)

    def set(self, gait, command):
        if gait != self.gait:
            self.policy.reset()
        self.gait, self.command = gait, command
        self.classic.wanted = classic_name(command) if gait == "classic" else None

    def key(self, code):
        if code in DRIVE:
            self.set(self.gait, DRIVE[code])
        elif code in ACTIONS:
            self.set("classic", ACTIONS[code])
        elif code == COMMA:
            self.set(GAITS[(GAITS.index(self.gait) + 1) % len(GAITS)], (0.0, 0.0))
        else:
            return False
        return True

    def step(self):
        if self.gait == "classic":
            targets = self.classic.targets()
        else:
            targets = self.policy.targets(self.crawler, self.command, self.gait == "policy")
        self.crawler.step(targets)


def check():
    """Way, turn and falls of every gait on the flat floor, 8 s each."""
    for gait in GAITS:
        for name, command in (("stand", (0.0, 0.0)), ("forward", (1.0, 0.0)), ("backward", (-0.5, 0.0)), ("left", (0.0, 1.0))):
            sim = Sim(gait)
            sim.crawler.model.geom("sill").pos[1] = sim.crawler.model.geom("box").pos[1] = 50.0
            sim.set(gait, (0.0, 0.0))
            for _ in range(50):
                sim.step()
                time.sleep(0.002 if gait == "classic" else 0)
            sim.set(gait, command)
            data, last, turned, lowest = sim.crawler.data, sim.crawler.yaw(), 0.0, 1.0
            start = data.qpos[:2].copy()
            for _ in range(400):
                sim.step()
                time.sleep(0.002 if gait == "classic" else 0)          # its thread needs a turn
                now = sim.crawler.yaw()
                turned, last = turned + common.wrap_pi(now - last), now
                lowest = min(lowest, data.xmat[sim.crawler.torso][8])
            sim.classic.ended = True
            way = data.qpos[:2] - start
            print("%-8s %-9s ahead %6.1f cm/s  aside %5.1f cm/s  turn %6.1f deg/s  tilt at most %4.1f deg  height %.0f mm%s" % (
                gait, name, way[1] / 8 * 100, way[0] / 8 * 100, math.degrees(turned) / 8, math.degrees(math.acos(min(1, lowest))),
                data.qpos[2] * 1000, "  FELL" if sim.crawler.fallen() else ""), flush=True)


def window(gait):
    import mujoco.viewer
    sim = Sim(gait)
    show = {"on": True}

    def key(code):
        if sim.key(code):
            show["on"] = False

    with mujoco.viewer.launch_passive(sim.crawler.model, sim.crawler.data, key_callback=key,
                                      show_left_ui=False, show_right_ui=False) as viewer:
        viewer.cam.type, viewer.cam.trackbodyid = mujoco.mjtCamera.mjCAMERA_TRACKING, sim.crawler.torso
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.75, 125, -24
        part, until, last_text, started = -1, 0.0, None, time.perf_counter() - sim.crawler.data.time
        while viewer.is_running():
            now = sim.crawler.data.time
            if show["on"] and now >= until:
                part = (part + 1) % len(ROUND)
                until = now + ROUND[part][0]
                sim.set(*ROUND[part][1:])
            with viewer.lock():
                sim.step()
            if sim.crawler.fallen():
                time.sleep(1.0)
                with viewer.lock():
                    sim.crawler.reset()
                sim.policy.reset()
                until, started = 0.0, time.perf_counter()
            text = "%s: %s%s" % (sim.gait, classic_name(sim.command), "  (demo, any key below ends it)" if show["on"] else "")
            if text != last_text:
                viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, text + "\n\n" + HELP, ""))
                last_text = text
            viewer.sync()
            wait = started + sim.crawler.data.time - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            elif wait < -0.2:                       # too slow for a moment: do not race afterwards
                started -= wait
    sim.classic.ended = True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gait", choices=GAITS, default="policy")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    else:
        window(args.gait)


if __name__ == "__main__":
    main()
