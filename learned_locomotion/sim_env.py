"""PyBullet environment for the residual gait policy (50 Hz, 40 -> 12).

The action is the same thing the robot loop sends: residual foot offsets
in mm on top of the CPG trot, turned into servo angles by the SunFounder
inverse kinematics (picrawler.kinematics.coord2polar via
learned_locomotion.common.servo_angles, including the robot's servo clamping).

Sim-to-real measures:
- domain randomization: floor/foot friction 0.3..0.8 (hard plastic tips on
  parquet), link masses +-15 %, servo torque and speed (SERVO_NM,
  SERVO_RAD_S), each servo a little different and at times one replaced by
  another model, joints that give way like springs
- servos: command latency of 0..2 control steps and a 0.5 degree deadband
- ground (terrain="mixed", for training): flat, uneven like a carpet (2-6 mm)
  or with door sills (4-12 mm) across the way, grippier and more slippery
  floors and servos as weak and slow as on a low battery
- sensors as on the robot (see Sensors): IMU roll/pitch/gyro at 17-50 Hz
  with mounting bias, camera roll/pitch (high-passed) and flow yaw rate 2
  steps late, ultrasonic distance with misses and spurious echoes
- sensor failures: per episode each sensor is fitted and fine, missing
  all along, or drops out for a while (the observation then shows its ok
  flag at 0), so one policy works with any subset, none included
- first-order low-pass on the action (0.7 new + 0.3 old) for servo inertia

The policy's mean goes through tanh in the env, so the exported network
(Dense ... Dense(12, tanh)) reproduces the deterministic action exactly.
"""
import collections
import math
import os

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data

from learned_locomotion import common, supply

URDF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "picrawler.urdf")
SUBSTEPS = 20                        # 1 ms: at 2 ms the springs of the servos blow up
# A servo holding much of its stall torque (EMAX ES08MA II: 0.157 Nm) heats up and dies: the thighs of the robot
# did, again and again. Gait v9 loads them with 0.1 to 0.12 Nm (rms), v10 with 0.07, the classic gait with 0.06 to 0.07.
LOAD_FREE_NM = 0.05                  # load_cost counts what goes beyond, squared, 1 = twice this torque
PEAK_FREE_A = 1.0                    # current of all servos (supply.py) that costs nothing with peak_cost
# Rough electrical power of one servo: heat of the holding current plus the work done. The
# stall values are assumed, not measured: good for comparing gaits, not for minutes of battery.
STALL_NM, STALL_W = 0.5, 10.0
EPISODE_STEPS = 1000                 # 20 s
COMMAND_STEPS = 200                  # new command every 4 s
TILT_LIMIT = 0.7                     # rad, episode ends beyond this
CAMERA_OFFSET = (0.0, 0.066, 0.026)  # m in the body frame, camera in the head (make_urdf.py)
ULTRASONIC_OFFSET = (0.0, 0.066, 0.002)
DEADBAND_RAD = math.radians(0.5)     # SF006: <= 6 us dead band, <= 0.5 deg backlash
CALIBRATION_DEG = 3.0                # every joint is off by about this much
BAD_LEG_P, BAD_LEG_DEG = 0.15, 12.0  # share of robots with one badly calibrated leg, its largest error
# A hobby servo pushes in proportion to its error, so the legs give way under the robot's weight.
# Measured on parquet (2026-12-24): the gait v4 hardly moved (0.3 cm/s, turning 12 deg/s) while the
# classic gait walked. Position control as stiff as Bullet's gives 6.4 cm/s and 25 deg/s,
# 0.7 Nm/rad gives 1.5 and 12.5, with the classic gait still walking.
TURN_TARGET = 0.48                    # rad/s wanted at |wz_cmd| = 1; more than it reaches, so it keeps trying
# Servo wear, from the angles the servos are told: mean speed (1 = 100 deg/s) + rms acceleration (1 = 5000 deg/s2)
# + what goes beyond WEAR_PEAK deg/s. Forward the classic gait has about 0.2 + 0.1, gait v8 1.6 + 1.2.
WEAR_COST, WEAR_PEAK = 0.5, 250.0
DRAG_COST = 0.2                       # gait v6 had learned to shuffle: feet that should be up or that slide cost
# The body must stay up: gait v7 walked with it 13 mm below the stance. Costs per step, rising from
# SAG_FREE_MM below the stance to 1 at SAG_FULL_MM (at most 1.5); a touch still ends the episode.
SAG_COST = 4.0
SAG_FREE_MM, SAG_FULL_MM = 4.0, 20.0
# Creeping sideways, averaged over DRIFT_TAU_S (the body sways with every step): full cost from DRIFT_FULL_M_S
# on. Without it the first gaits that kept the body up crept up to 5 cm/s sideways, and the missions lost their way.
DRIFT_COST, DRIFT_TAU_S, DRIFT_FULL_M_S = 1.0, 0.5, 0.02
STIFFNESS_NM_RAD = 0.7
STIFFNESS_RANGE = (0.45, 1.4)        # drawn per episode, evenly on a log scale
# The robot's servos are SunFounder SF006FM: at least 0.13 Nm at 4.8 V, 0.18 s/60 deg = 5.8 rad/s. Up to
# gait v7 this was 0.25..0.5 Nm, the datasheet of the stronger SF006PRO. The real ones are not measured,
# but at 0.13 Nm every gait falls in half of the walks and the robot does not (policies/README.md).
SERVO_NM = (0.15, 0.4)               # drawn per episode, evenly on a log scale
SERVO_RAD_S = (4.5, 7.0)
SERVO_SPREAD = 0.1                   # each servo differs from the others by up to this share
# One of another make, like the robot's left front femur: an EMAX ES08MA II (0.157 Nm, 0.12 s/60 deg = 8.7 rad/s at 4.8 V)
OTHER_SERVO_P, OTHER_SERVO_NM, OTHER_SERVO_RAD_S = 0.3, (0.15, 0.2), (8.0, 10.5)
JOINT_DAMPING = 0.02                 # Nm s/rad
MAX_SERVO_DELAY = 2                  # control steps between command and servo
LEG_NAMES = ("rf", "lf", "lr", "rr")
TERRAINS = ("flat", "rough", "sills")
TERRAIN_P = (0.35, 0.35, 0.30)
ROUGH_MM = (2.0, 4.0, 6.0)           # lowest to highest point of the uneven grounds
FIELD_CELLS, FIELD_CELL_M = 256, 0.02
SILL_MM = (4.0, 8.0, 12.0, 14.0, 16.0)
PARKED = [0, 0, -10]


class PiCrawlerVisionEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": int(1 / common.DT)}

    def __init__(self, render_mode=None, randomize=True, obstacles=True, seed=None, terrain="flat", energy_cost=0.0, turning_loss=0.0,
                 peak_cost=0.0, supply_ohm=0.0, load_cost=0.0):
        super().__init__()
        self.render_mode = render_mode
        self.randomize = randomize
        self.obstacles = obstacles
        self.terrain = terrain               # one of TERRAINS, or "mixed": drawn per episode
        self.energy_cost = energy_cost       # reward lost per watt of the servos
        self.turning_loss = turning_loss     # W per rad/s of a servo, friction of its gears: the robot's voltage
                                             # says 0.26 to 0.67 (hardware/compute_board/simulate_power.py)
        self.peak_cost = peak_cost           # reward lost per ampere of a step's highest current above PEAK_FREE_A
        self.supply_ohm = supply_ohm         # largest resistance of the supply, drawn per episode: current makes the servos weaker
        self.load_cost = load_cost           # reward lost per unit of load (LOAD_FREE_NM), mean of the 12 servos
        self.ohm = self.amps = self.peak = self.load = 0.0
        self.watts = self.wear = 0.0
        self.told = None                     # the angles of the last control step, deg
        self.hard = terrain != "flat"        # more than parquet and a full battery
        # Wide bounds plus tanh inside: SB3 clips samples to the box, the
        # tanh keeps the offsets in [-1, 1] and matches the exported model.
        self.action_space = gym.spaces.Box(-3.0, 3.0, (common.ACT_DIM,), np.float32)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (common.OBS_DIM,), np.float32)
        self.sensor_modes = None             # fixed {"imu"|"vision"|"ultrasonic": "ok"|"missing"}, else drawn

        self.client = p.connect(p.GUI if render_mode == "human" else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(common.DT / SUBSTEPS, physicsClientId=self.client)
        self.plane = p.loadURDF("plane.urdf", physicsClientId=self.client)
        self.robot = p.loadURDF(URDF, [0, 0, 0.08], useFixedBase=False, physicsClientId=self.client)
        self._index_joints()
        self.obstacle = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.15, 0.04, 0.08],
                                                           physicsClientId=self.client),
            baseVisualShapeIndex=p.createVisualShape(p.GEOM_BOX, halfExtents=[0.15, 0.04, 0.08],
                                                     rgbaColor=[0.8, 0.35, 0.25, 1], physicsClientId=self.client),
            basePosition=[0, 50, 0.08], physicsClientId=self.client)
        self.fields = self.sills = ()
        if terrain != "flat":
            self._build_grounds()
        self.nominal_mass = {link: p.getDynamicsInfo(self.robot, link, physicsClientId=self.client)[0]
                             for link in [-1] + list(range(p.getNumJoints(self.robot, physicsClientId=self.client)))}
        # PyBullet places the base by its centre of mass, not by the URDF origin (hip plane)
        self.com = np.array(p.getDynamicsInfo(self.robot, -1, physicsClientId=self.client)[3])
        self.joint_list = [int(j) for j in self.joints.ravel()]
        self.torque = self.speed = np.zeros(len(self.joint_list))
        for joint in self.joint_list:               # without Bullet's own motors
            p.setJointMotorControl2(self.robot, joint, p.VELOCITY_CONTROL, force=0, physicsClientId=self.client)
            p.changeDynamics(self.robot, joint, jointDamping=JOINT_DAMPING, physicsClientId=self.client)
        self.leak = common.leak(common.DT)
        if seed is not None:
            self.reset(seed=seed)

    def _index_joints(self):
        names = {}
        for j in range(p.getNumJoints(self.robot, physicsClientId=self.client)):
            info = p.getJointInfo(self.robot, j, physicsClientId=self.client)
            names[info[1].decode()] = j
        self.joints = np.array([[names["%s_%s" % (leg, part)] for part in ("hip", "femur", "knee")]
                                for leg in LEG_NAMES])
        self.feet = [names["%s_foot_fixed" % leg] for leg in LEG_NAMES]
        limits = [p.getJointInfo(self.robot, j, physicsClientId=self.client) for j in self.joints.ravel()]
        self.max_force = [info[10] for info in limits]
        self.max_velocity = [info[11] for info in limits]

    def _build_grounds(self):
        """Uneven grounds and sills, parked out of the way until an episode uses them."""
        rng = np.random.default_rng(7)
        fields = []
        for mm in ROUGH_MM:
            height = rng.normal(size=(FIELD_CELLS, FIELD_CELLS))
            for _ in range(2):               # neighbouring cells alike: bumps of about 5 cm
                height = sum(np.roll(height, s, axis) for s in (-1, 0, 1) for axis in (0, 1)) / 6.0
            low, high = np.percentile(height, [1, 99])
            height = np.clip((height - low) / (high - low), 0.0, 1.0) * mm / 1000
            shape = p.createCollisionShape(p.GEOM_HEIGHTFIELD, meshScale=[FIELD_CELL_M, FIELD_CELL_M, 1.0],
                                           heightfieldData=height.ravel().tolist(), numHeightfieldRows=FIELD_CELLS,
                                           numHeightfieldColumns=FIELD_CELLS, physicsClientId=self.client)
            fields.append((p.createMultiBody(0, shape, basePosition=PARKED, physicsClientId=self.client), mm / 1000))
        sills = []
        for mm in SILL_MM:
            half = [0.6, 0.015 + 0.002 * mm, mm / 2000]
            shape = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=self.client)
            look = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0.55, 0.4, 0.25, 1],
                                       physicsClientId=self.client)
            sills.append((p.createMultiBody(0, shape, look, basePosition=PARKED, physicsClientId=self.client), mm / 1000))
        self.fields, self.sills = tuple(fields), tuple(sills)

    def _lay_ground(self, yaw, friction):
        """Draw the episode's ground; returns how high its surface may reach (m)."""
        rng = self.np_random
        kind = self.terrain if self.terrain != "mixed" else str(rng.choice(TERRAINS, p=TERRAIN_P))
        self.ground = [self.plane]
        for body, _ in self.fields + self.sills:
            p.resetBasePositionAndOrientation(body, PARKED, [0, 0, 0, 1], physicsClientId=self.client)
        top = 0.0
        if kind == "rough":
            body, top = self.fields[int(rng.integers(len(self.fields)))]
            # Bullet centres a height field between its lowest and highest point
            x, y = rng.uniform(-0.8, 0.8, 2)
            p.resetBasePositionAndOrientation(body, [x, y, top / 2], [0, 0, 0, 1], physicsClientId=self.client)
            self.ground.append(body)
        elif kind == "sills":
            dist = 0.0
            for i in rng.permutation(len(self.sills))[:int(rng.integers(1, 4))]:
                body, height = self.sills[int(i)]
                dist += rng.uniform(0.22, 0.45)
                turn = yaw + rng.uniform(-0.5, 0.5)
                pos = [-math.sin(yaw) * dist, math.cos(yaw) * dist, height / 2]
                p.resetBasePositionAndOrientation(body, pos, p.getQuaternionFromEuler([0, 0, turn]),
                                                  physicsClientId=self.client)
                self.ground.append(body)
        for body in self.ground:
            p.changeDynamics(body, -1, lateralFriction=friction, physicsClientId=self.client)
        return top

    # --- gym API ---

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        if self.randomize:
            friction = rng.uniform(0.3, 1.0 if self.hard else 0.8)     # Bullet multiplies foot and floor
            for link, mass in self.nominal_mass.items():
                p.changeDynamics(self.robot, link, mass=mass * rng.uniform(0.85, 1.15), physicsClientId=self.client)
            self.force, self.velocity = self._draw_servos(rng)
            self.stiffness = float(np.exp(rng.uniform(*np.log(STIFFNESS_RANGE))))
            self.servo_delay = int(rng.integers(0, MAX_SERVO_DELAY + 1))
            self.calibration = self._calibration_error(rng)
        else:
            friction = 0.5
            self.calibration = np.zeros((4, 3))
            self.stiffness = STIFFNESS_NM_RAD
            self.force, self.velocity, self.servo_delay = list(self.max_force), list(self.max_velocity), 1
        for foot in self.feet:
            p.changeDynamics(self.robot, foot, lateralFriction=friction, physicsClientId=self.client)

        self.ohm = float(rng.uniform(0.0, self.supply_ohm)) if self.supply_ohm else 0.0
        self.amps = self.peak = 0.0
        self.step_count = 0
        self.cmd_used = (0.0, 0.0)
        self.drift = 0.0
        self.phase = 0.0
        self.last_action = np.zeros(common.ACT_DIM, np.float32)
        self.prev_action = np.zeros(common.ACT_DIM, np.float32)
        self.filtered = np.zeros(common.ACT_DIM, np.float32)
        yaw = rng.uniform(-math.pi, math.pi)
        ground = self._lay_ground(yaw, friction)
        stance = common.joint_angles(common.servo_angles(common.foot_targets(0.0, 0.0, 0.0, self.filtered)))
        self.servo_target = stance.copy()
        self.servo_queue = collections.deque([stance] * (self.servo_delay + 1), maxlen=self.servo_delay + 1)
        p.resetBasePositionAndOrientation(self.robot, [0, 0, 0.008 + common.STANCE_MM / 1000 + ground + self.com[2]], p.getQuaternionFromEuler([0, 0, yaw]),
                                          physicsClientId=self.client)
        p.resetBaseVelocity(self.robot, [0, 0, 0], [0, 0, 0], physicsClientId=self.client)
        for joint, angle in zip(self.joints.ravel(), stance.ravel()):
            p.resetJointState(self.robot, int(joint), float(angle), 0.0, physicsClientId=self.client)
        self._place_obstacle(yaw)
        self._sample_command()
        for _ in range(SUBSTEPS * 25):              # settle on the feet
            self._drive(stance)
            p.stepSimulation(physicsClientId=self.client)

        self.sensors = Sensors(self, rng, self.randomize, self.sensor_modes)
        self.sensors.update(self._state(), 0)
        return self._observe(), {}

    def step(self, action):
        raw = np.tanh(np.asarray(action, np.float32))
        self.filtered = common.smooth(raw, self.filtered)
        vx_used, wz = self.cmd_used
        targets = common.foot_targets(self.phase, vx_used, wz, self.filtered)
        told = common.joint_angles(common.servo_angles(targets))
        self._wear(np.degrees(told).ravel())
        joints = self._servo(told) + self.calibration
        self.watts = self.peak = self.load = 0.0
        for _ in range(SUBSTEPS):
            self._drive(joints)
            p.stepSimulation(physicsClientId=self.client)
            self.watts += self._power() / SUBSTEPS
            self.peak = max(self.peak, self.amps)
            self.load += float(np.mean((np.maximum(np.abs(self.torque) - LOAD_FREE_NM, 0.0) / LOAD_FREE_NM) ** 2)) / SUBSTEPS

        self.prev_action, self.last_action = self.last_action, raw
        self.step_count += 1
        self.phase = common.phase_at(self.step_count)
        if self.step_count % COMMAND_STEPS == 0:
            self._sample_command()

        state = self._state()
        reward, terminated = self._reward(state, raw, vx_used, wz)
        self.drift += (state["v_side"] - self.drift) * common.DT / DRIFT_TAU_S
        self.sag = self._sag(state)
        reward -= DRIFT_COST * min(1.0, abs(self.drift) / DRIFT_FULL_M_S)
        reward -= self.energy_cost * self.watts + DRAG_COST * self._drag()
        reward -= SAG_COST * float(np.clip((self.sag - SAG_FREE_MM) / (SAG_FULL_MM - SAG_FREE_MM), 0.0, 1.5))
        reward -= WEAR_COST * self.wear + self.peak_cost * max(0.0, self.peak - PEAK_FREE_A) + self.load_cost * self.load
        self.sensors.update(state, self.step_count)
        obs = self._observe()
        truncated = self.step_count >= EPISODE_STEPS
        info = {"v_forward": state["v_forward"], "yaw_rate": state["yaw_rate"],
                "vx_target": vx_used * common.MAX_VX, "wz_target": wz * TURN_TARGET}
        return obs, reward, terminated, truncated, info

    def close(self):
        if self.client is not None:
            p.disconnect(self.client)
            self.client = None

    # --- internals ---

    @staticmethod
    def _calibration_error(rng):
        """(4, 3) rad between the angle a servo is told and the joint's real one. On the robot one
        rear leg 10-20 degrees off stopped the gait v4, while the classic gait did not care."""
        error = np.clip(rng.normal(0.0, CALIBRATION_DEG, (4, 3)), -2 * CALIBRATION_DEG, 2 * CALIBRATION_DEG)
        if rng.random() < BAD_LEG_P:
            error[rng.integers(4)] = rng.uniform(-BAD_LEG_DEG, BAD_LEG_DEG, 3) * (0.5, 1.0, 1.0)
        return np.radians(error)

    @staticmethod
    def _draw_servos(rng):
        """Largest torque (Nm) and speed (rad/s) of the 12 servos."""
        force = np.exp(rng.uniform(*np.log(SERVO_NM))) * rng.uniform(1 - SERVO_SPREAD, 1 + SERVO_SPREAD, 12)
        speed = rng.uniform(*SERVO_RAD_S) * rng.uniform(1 - SERVO_SPREAD, 1 + SERVO_SPREAD, 12)
        if rng.random() < OTHER_SERVO_P:
            other = rng.integers(12)
            force[other], speed[other] = rng.uniform(*OTHER_SERVO_NM), rng.uniform(*OTHER_SERVO_RAD_S)
        return force.tolist(), speed.tolist()

    def _servo(self, joints):
        """What the servos aim at: the command from servo_delay steps ago, deadband applied."""
        self.servo_queue.append(joints)
        late = self.servo_queue[0]
        move = np.abs(late - self.servo_target) > DEADBAND_RAD
        self.servo_target = np.where(move, late, self.servo_target)
        return self.servo_target

    def _wear(self, told):
        if self.step_count == 0 or self.told is None:
            self.told, self.told_speed = told, np.zeros(12)
        speed = (told - self.told) / common.DT
        acc = (speed - self.told_speed) / common.DT
        self.told, self.told_speed = told, speed
        self.wear = (np.abs(speed).mean() / 100 + np.sqrt((acc ** 2).mean()) / 5000
                     + np.maximum(np.abs(speed) - WEAR_PEAK, 0).mean() / 100)

    def _power(self):
        return float(np.sum(STALL_W * (self.torque / STALL_NM) ** 2 + np.maximum(self.torque * self.speed, 0.0)
                            + self.turning_loss * np.abs(self.speed)))

    def _drive(self, joints):
        """One physics step's motor torques: a spring toward the target, weaker the faster it turns."""
        states = p.getJointStates(self.robot, self.joint_list, physicsClientId=self.client)
        angle, self.speed = np.array([s[0] for s in states]), np.array([s[1] for s in states])
        left = max(0.5, 1.0 - self.ohm * self.amps / supply.VOLTS)      # share of the voltage at the servos
        force, velocity = left * np.array(self.force), left * np.array(self.velocity)
        push = np.clip(self.stiffness * (np.ravel(joints) - angle), -force, force)
        fading = np.clip(1.0 - np.sign(push) * self.speed / velocity, 0.0, 1.0)
        self.amps = supply.smoothed(self.amps, left * supply.amps(push, force, self.speed, velocity), common.DT / SUBSTEPS)
        self.torque = push * fading
        p.setJointMotorControlArray(self.robot, self.joint_list, p.TORQUE_CONTROL, forces=self.torque.tolist(),
                                    physicsClientId=self.client)

    def _sample_command(self):
        rng = self.np_random
        if rng.random() < 0.15:
            self.cmd = (0.0, 0.0)
        else:
            vx = float(rng.uniform(-0.5, 1.0))
            wz = float(rng.uniform(-1.0, 1.0)) if rng.random() < 0.5 else 0.0
            if rng.random() < 0.2:                        # on the spot
                vx, wz = 0.0, float(rng.choice([-1.0, 1.0]) * rng.uniform(0.4, 1.0))
            self.cmd = (vx, wz)

    def _place_obstacle(self, yaw):
        if self.obstacles and self.np_random.random() < 0.5:
            dist = self.np_random.uniform(0.3, 1.2)
            offset = self.np_random.uniform(-0.1, 0.1)
            # body forward is +y, i.e. world direction yaw + 90 degrees
            fx, fy = -math.sin(yaw), math.cos(yaw)
            pos = [fx * dist + fy * offset, fy * dist - fx * offset, 0.08]
            orn = p.getQuaternionFromEuler([0, 0, yaw])
        else:
            pos, orn = [0, 50, 0.08], [0, 0, 0, 1]
        p.resetBasePositionAndOrientation(self.obstacle, pos, orn, physicsClientId=self.client)

    def _state(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot, physicsClientId=self.client)
        lin, ang = p.getBaseVelocity(self.robot, physicsClientId=self.client)
        rot = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        right, forward = rot[:, 0], rot[:, 1]
        yaw = math.atan2(-forward[0], forward[1])
        heading = forward[:2] / max(1e-6, np.linalg.norm(forward[:2]))
        side = np.array([heading[1], -heading[0]])
        return {
            "pos": np.array(pos), "rot": rot,
            "roll": -math.asin(max(-1.0, min(1.0, right[2]))),         # right side down positive
            "pitch": math.asin(max(-1.0, min(1.0, forward[2]))),       # nose up positive
            "yaw": yaw,                                                # counter-clockwise positive
            "yaw_rate": ang[2],
            "v_forward": float(np.dot(lin[:2], heading)),
            "v_side": float(np.dot(lin[:2], side)),
        }

    def _drag(self):
        """Feet on the floor while the step wants them up, and how fast feet slide on the floor (0.1 m/s = 1)."""
        up = common.cpg_body(self.phase, *self.cmd_used)[:, 2] > 0.4 * common.LIFT_MM
        cost = 0.0
        for leg, foot in enumerate(self.feet):
            if any(p.getContactPoints(self.robot, body, linkIndexA=foot, physicsClientId=self.client) for body in self.ground):
                v = p.getLinkState(self.robot, foot, computeLinkVelocity=1, physicsClientId=self.client)[6]
                cost += float(up[leg]) + min(1.0, math.hypot(v[0], v[1]) / 0.1)
        return cost

    def _sag(self, state):
        """How far the hips are below the stance (mm), over the two lowest feet: right on uneven ground too."""
        hips = state["pos"] - state["rot"] @ self.com
        feet = sorted(p.getLinkState(self.robot, foot, physicsClientId=self.client)[4][2] for foot in self.feet)
        return max(0.0, common.STANCE_MM - (hips[2] - (feet[0] + feet[1]) / 2) * 1000)

    def _obstacle_distance(self, state):
        start = state["pos"] + state["rot"] @ (np.array(ULTRASONIC_OFFSET) - self.com)
        forward = state["rot"][:, 1].copy()
        forward[2] = 0.0
        forward /= max(1e-6, np.linalg.norm(forward))
        end = start + forward * common.OBSTACLE_RANGE_M
        hit = p.rayTest(start.tolist(), end.tolist(), physicsClientId=self.client)[0]
        return float(hit[2]) if hit[0] == self.obstacle else 1.0

    def _observe(self):
        imu, vision, obstacle = self.sensors.read()
        vx, wz = self.cmd
        self.cmd_used = common.ramp(self.cmd_used, (common.effective_vx(vx, obstacle), wz))
        return common.build_observation(self.phase, self.cmd_used[0], self.cmd_used[1], imu, vision, obstacle,
                                        self.last_action, self.prev_action)

    def _reward(self, state, action, vx_used, wz):
        vx_err = (state["v_forward"] - vx_used * common.MAX_VX) / 0.016
        # tight: a 0.06 rad/s drift (35 deg in 10 s) must cost, not only a wrong turn
        wz_err = (state["yaw_rate"] - wz * TURN_TARGET) / 0.1
        reward = (1.0 * math.exp(-vx_err ** 2)
                  + 0.5 * math.exp(-wz_err ** 2)
                  + 0.5 * math.exp(-(wz_err / 3.0) ** 2)      # wide: a slow turn learns to get faster
                  - 2.0 * (state["roll"] ** 2 + state["pitch"] ** 2)
                  - 0.5 * (state["v_side"] / common.MAX_VX) ** 2 * 0.1
                  - 0.02 * float(np.sum((action - self.prev_action) ** 2))
                  - 0.005 * float(np.sum(action ** 2)))
        if p.getContactPoints(self.robot, self.obstacle, physicsClientId=self.client):
            reward -= 1.0
        torso_down = any(p.getContactPoints(self.robot, body, linkIndexA=-1, physicsClientId=self.client)
                         for body in self.ground)
        fallen = abs(state["roll"]) > TILT_LIMIT or abs(state["pitch"]) > TILT_LIMIT or state["pos"][2] < 0.02
        if fallen or torso_down:
            return reward - 5.0, True
        return reward, False


class Sensors:
    """IMU, camera and ultrasonic as the robot loop sees them, faults included.

    Per episode each sensor gets a mode: "ok", "missing" (not fitted or
    dead, None all along) or "dropout" (None for a window of 1-8 s).
    read() returns (imu, vision, obstacle_dist), None for a sensor that is
    out, which is what the robot loop passes for a stale or offline topic.
    """

    MODES = ("ok", "missing", "dropout")
    MODE_P = (0.6, 0.15, 0.25)

    def __init__(self, env, rng, randomize, modes=None):
        self.env, self.rng, self.randomize = env, rng, randomize
        self.mode, self.window = {}, {}
        for name in ("imu", "vision", "ultrasonic"):
            mode = (modes or {}).get(name) or (rng.choice(self.MODES, p=self.MODE_P) if randomize else "ok")
            self.mode[name] = str(mode)
            start = int(rng.integers(0, EPISODE_STEPS))
            self.window[name] = (start, start + int(rng.integers(50, 400)))
        noisy = 1.0 if randomize else 0.0
        # IMU: mounting bias, noise, update every 1-3 control steps (the service runs at 20 Hz)
        self.imu_bias = np.concatenate([rng.normal(0.0, math.radians(2.0), 2), rng.normal(0.0, 0.03, 3)]) * noisy
        self.imu_noise = np.array([0.005, 0.005, 0.02, 0.02, 0.02]) * noisy
        self.imu_every = int(rng.integers(1, 4)) if randomize else 1
        self.yaw_drift = rng.normal(0.0, 0.002) * noisy      # game rotation vector: no compass, slow drift
        self.yaw = None
        # ultrasonic: ~17 Hz, misses (reads free) and spurious echoes
        self.us_every = 3
        self.us_miss = rng.uniform(0.0, 0.1) * noisy
        self.us_spurious = rng.uniform(0.0, 0.03) * noisy
        self.vision_noise = common.VISION_NOISE_STD * noisy
        state = env._state()
        self.roll_hp = self.pitch_hp = 0.0
        self.last_roll, self.last_pitch, self.last_yaw = state["roll"], state["pitch"], state["yaw"]
        self.imu = None
        self.obstacle = 1.0
        self.vision_fifo = collections.deque([np.zeros(3, np.float32)] * (common.VISION_DELAY_STEPS + 1),
                                             maxlen=common.VISION_DELAY_STEPS + 1)
        self.step = 0

    def up(self, name):
        if self.mode[name] == "missing":
            return False
        if self.mode[name] == "dropout":
            start, end = self.window[name]
            return not start <= self.step < end
        return True

    def update(self, state, step):
        self.step = step
        rng = self.rng
        if step % self.imu_every == 0 or self.imu is None:
            gyro = state["rot"].T @ np.array(p.getBaseVelocity(self.env.robot, physicsClientId=self.env.client)[1])
            clean = np.array([state["roll"], state["pitch"], gyro[0], gyro[1], gyro[2]])
            self.imu = (clean + self.imu_bias + rng.normal(0.0, 1.0, 5) * self.imu_noise).astype(np.float32)
            self.yaw = common.wrap_pi(state["yaw"] + self.yaw_drift * step * common.DT)
        # camera: roll/pitch high-passed, heading change between two frames
        self.roll_hp = self.env.leak * self.roll_hp + (state["roll"] - self.last_roll)
        self.pitch_hp = self.env.leak * self.pitch_hp + (state["pitch"] - self.last_pitch)
        self.last_roll, self.last_pitch = state["roll"], state["pitch"]
        flow_yaw = ((state["yaw"] - self.last_yaw + math.pi) % (2 * math.pi) - math.pi) / common.DT
        self.last_yaw = state["yaw"]
        clean = np.array([self.roll_hp, self.pitch_hp, flow_yaw], np.float32)
        self.vision_fifo.append(clean + rng.normal(0.0, 1.0, 3).astype(np.float32) * self.vision_noise)
        if step % self.us_every == 0:
            dist = self.env._obstacle_distance(state)
            if rng.random() < self.us_miss:
                dist = 1.0
            elif rng.random() < self.us_spurious:
                dist = rng.uniform(0.05, 1.0)
            elif self.randomize:
                dist += rng.normal(0.0, 0.01)
            self.obstacle = float(min(1.0, max(0.0, dist)))

    def imu_yaw(self):
        """IMU yaw for the heading loop (rad), None while the IMU is out."""
        return self.yaw if self.up("imu") else None

    def read(self):
        return (self.imu if self.up("imu") else None,
                self.vision_fifo[0] if self.up("vision") else None,
                self.obstacle if self.up("ultrasonic") else None)
