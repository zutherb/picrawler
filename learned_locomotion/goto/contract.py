"""What the go-to policy sees and does: shared by training, evaluation and (later) the robot.

The policy stands between "which object" (agent) and "how to walk" (gait):
every 0.2 s it turns what the vision service, the ultrasonic sensor and the
IMU report into a forward speed and a turn rate, the two commands the gait
policy takes. It never sees pixels.

Everything is batched: arrays of n robots, one row each. Metres, radians,
seconds; bearings positive to the left; robot frame x ahead, y left.
"""
import numpy as np

DT = 0.2                    # decision period
OBS_DIM = 43
OLD_OBS_DIM = 31            # policies trained before the trail was added read only these
ACT_DIM = 2
SECTORS = 12                # free distance, 20 degrees each, -120 .. 120, right to left
SECTOR_RAD = np.radians(20.0)
RANGE_M = 1.5               # floor edge / depth columns are reported up to here
FLOOR_EVERY = 2             # the floor columns come at half the decision rate
MEMORY_S = 8.0              # obstacles out of view are remembered this long
FORGET_S = 10.0             # age of the last sighting, observation 1.0
TRAIL, TRAIL_EVERY = 60, 5  # own past positions: one a second, the last minute
TRAIL_AGE_S = 5.0           # younger ones are where the robot just stands
STOP_CM = 45.0              # arrived: the same distance as FollowMission.stop_cm
CENTER_RAD = np.radians(15.0)
ECHO_TRUST_M = 0.7          # floor distance up to which a near echo can be the target
VX_MIN = -0.5               # backward at most half speed, as the gait policy was trained

# How the walking robot answers a command (mean over the PyBullet runs of calibrate.py)
VX_GAIN = 0.05              # m/s at vx = 1: gait v9 in MuJoCo; PyBullet 0.06-0.07. With 0.069 go_to_room lost its position
WZ_LIN, WZ_QUAD = 0.39, 0.0     # rad/s: wz * (WZ_LIN + WZ_QUAD |wz|)


def yaw_rate(wz):
    return wz * (WZ_LIN + WZ_QUAD * np.abs(wz))


class Tracker:
    """Short memory between the sensor messages and the observation: where the
    target was last seen, which obstacles were near and where the robot itself
    was in the last minute, all moved along with the robot (IMU yaw, else the commanded turn; commanded speed)."""

    def __init__(self, n, points):
        self.n, self.slots = n, int(MEMORY_S / DT / FLOOR_EVERY)
        self.points = points + 1                        # floor columns and the ultrasonic echo
        self.reset(np.ones(n, bool), create=True)

    def reset(self, mask, create=False):
        if create:
            self.target = np.zeros((self.n, 2))         # last seen position, robot frame
            self.known = np.zeros(self.n, bool)         # its distance was measured, not guessed
            self.age = np.full(self.n, FORGET_S)
            self.height = np.zeros(self.n)
            self.cloud = np.full((self.n, self.slots, self.points, 2), np.nan)
            self.last = np.zeros((self.n, ACT_DIM))
            self.slot = 0
            self.trail = np.full((self.n, TRAIL, 2), np.nan)
            self.trail_age = np.zeros((self.n, TRAIL))
            self.beat = 0
            return
        self.target[mask] = 0.0
        self.known[mask] = False
        self.age[mask] = FORGET_S
        self.height[mask] = 0.0
        self.cloud[mask] = np.nan
        self.trail[mask] = np.nan
        self.last[mask] = 0.0

    def moved(self, action, gyro_z, imu_ok):
        """Carry the memory over one period in which `action` was walked."""
        turn = np.where(imu_ok, gyro_z, yaw_rate(action[:, 1])) * DT
        ahead = action[:, 0] * VX_GAIN * DT
        c, s = np.cos(turn), np.sin(turn)
        if self.beat % TRAIL_EVERY == 0:
            crumb = self.beat // TRAIL_EVERY % TRAIL
            self.trail[:, crumb], self.trail_age[:, crumb] = 0.0, 0.0
        self.beat += 1
        self.trail_age += DT
        for xy, a, cc, ss in ((self.target, ahead, c, s),
                              (self.trail, ahead[:, None], c[:, None], s[:, None]),
                              (self.cloud, ahead[:, None, None], c[:, None, None], s[:, None, None])):
            x, y = xy[..., 0] - a, xy[..., 1].copy()
            xy[..., 0], xy[..., 1] = cc * x + ss * y, -ss * x + cc * y
        self.age = np.minimum(self.age + DT, FORGET_S)
        self.last = action.copy()

    def saw(self, seen, bearing, dist, dist_ok, height):
        """Detections of the target; dist only counts where dist_ok."""
        guess = np.where(self.age < FORGET_S, np.hypot(self.target[:, 0], self.target[:, 1]), RANGE_M)
        d = np.where(dist_ok, dist, np.maximum(guess, 0.1))
        xy = np.stack([d * np.cos(bearing), d * np.sin(bearing)], axis=1)
        self.target = np.where(seen[:, None], xy, self.target)
        self.known = np.where(seen, dist_ok, self.known)
        self.age = np.where(seen, 0.0, self.age)
        self.height = np.where(seen, height, 0.0)

    def saw_floor(self, bearings, dist, new=True):
        """Obstacle distances per image column, nan where free or not measured."""
        self.slot = (self.slot + bool(new)) % self.slots
        self.cloud[:, self.slot, :-1, 0] = dist * np.cos(bearings)
        self.cloud[:, self.slot, :-1, 1] = dist * np.sin(bearings)
        self.cloud[:, self.slot, -1] = np.nan

    def heard(self, sonar, sonar_ok):
        """An ultrasonic echo is an obstacle straight ahead, remembered like the floor's."""
        near = sonar_ok & (sonar < RANGE_M)
        self.cloud[:, self.slot, -1, 0] = np.where(near, sonar, np.nan)
        self.cloud[:, self.slot, -1, 1] = np.where(near, 0.0, np.nan)

    def sectors(self):
        return self._nearest(self.cloud)

    def been(self):
        """Per sector the nearest place the robot was at more than TRAIL_AGE_S ago."""
        return self._nearest(np.where(self.trail_age[..., None] > TRAIL_AGE_S, self.trail, np.nan))

    def _nearest(self, points):
        x, y = points[..., 0].reshape(self.n, -1), points[..., 1].reshape(self.n, -1)
        d = np.nan_to_num(np.hypot(x, y), nan=RANGE_M)
        k = np.floor(np.nan_to_num(np.arctan2(y, x)) / SECTOR_RAD + SECTORS / 2).astype(int)
        d = np.where((k >= 0) & (k < SECTORS), d, RANGE_M)
        out = np.full((self.n, SECTORS), RANGE_M)
        np.minimum.at(out, (np.arange(self.n)[:, None], np.clip(k, 0, SECTORS - 1)), d)
        return out

    def observe(self, sonar, sonar_ok, gyro_z, imu_ok, floor_ok):
        """(n, OBS_DIM) float32 in [-1, 1]; sonar in m."""
        bearing = np.arctan2(self.target[:, 1], self.target[:, 0])
        dist = np.hypot(self.target[:, 0], self.target[:, 1])
        ever = self.age < FORGET_S
        o = np.zeros((self.n, OBS_DIM), np.float32)
        o[:, 0] = self.age == 0.0
        o[:, 1] = np.where(ever, np.sin(bearing), 0.0)
        o[:, 2] = np.where(ever, np.cos(bearing), 0.0)
        o[:, 3] = np.where(ever, np.clip(bearing / 0.5, -1, 1), 0.0)       # fine steering
        o[:, 4] = np.where(ever, np.minimum(dist / RANGE_M, 1.0), 1.0)
        o[:, 5] = ever & self.known
        o[:, 6] = self.age / FORGET_S
        o[:, 7] = self.height
        o[:, 8:8 + SECTORS] = self.sectors() / RANGE_M
        o[:, 20] = np.where(sonar_ok, np.clip(sonar, 0.0, 1.0), 0.0)
        o[:, 21] = sonar_ok
        o[:, 22] = np.where(imu_ok, np.clip(gyro_z, -1.0, 1.0), 0.0)
        o[:, 23] = imu_ok
        o[:, 24:26] = self.last
        # clearance along the straight line to the target, the question a detour starts with
        o[:, 26] = self._corridor(np.where(ever, bearing, 0.0))
        o[:, 27] = self._corridor(np.where(ever, bearing, 0.0) + 0.5)
        o[:, 28] = self._corridor(np.where(ever, bearing, 0.0) - 0.5)
        o[:, 29] = self._corridor(np.zeros(self.n))
        o[:, 30] = floor_ok                 # without it "free" only means "nobody looked"
        o[:, 31:31 + SECTORS] = np.minimum(self.been() / RANGE_M, 1.0)
        return o

    def _corridor(self, heading, half_width=0.16):
        """How far a robot-wide strip in this direction is free (0 .. 1 of RANGE_M)."""
        x, y = self.cloud[..., 0].reshape(self.n, -1), self.cloud[..., 1].reshape(self.n, -1)
        c, s = np.cos(heading)[:, None], np.sin(heading)[:, None]
        along, across = c * x + s * y, -s * x + c * y
        inside = (np.abs(across) < half_width) & (along > 0)                # nan compares False
        return np.min(np.where(inside, along, RANGE_M), axis=1) / RANGE_M


def arrived(seen, bearing, dist, dist_ok, sonar, sonar_ok):
    """Close enough to stop: FollowMission.is_close, but always facing the target, and an
    echo only counts while the camera does not see the target clearly farther away
    (else it is an obstacle next to the line of sight)."""
    echo = sonar_ok & (sonar * 100 <= STOP_CM) & (~dist_ok | (dist <= ECHO_TRUST_M))
    near = (dist_ok & (dist * 100 <= STOP_CM)) | echo
    return seen & (np.abs(bearing) <= CENTER_RAD) & near


def command(action):
    """Network output -> (vx, wz) the gait takes."""
    a = np.clip(action, -1.0, 1.0)
    return np.stack([np.clip(a[:, 0], VX_MIN, 1.0), a[:, 1]], axis=1)


class Policy:
    """The trained network in plain numpy (npz of the actor's layers, tanh between them)."""

    def __init__(self, path):
        with np.load(path) as f:
            self.layers = [(f["w%d" % i], f["b%d" % i]) for i in range(len(f.files) // 2)]
        self.inputs = self.layers[0][0].shape[1]
        if self.inputs not in (OLD_OBS_DIM, OBS_DIM) or self.layers[-1][0].shape[0] != ACT_DIM:
            raise ValueError("%s does not fit the contract (%d -> %d)" % (path, OBS_DIM, ACT_DIM))

    def __call__(self, obs):
        x = obs[:, :self.inputs]
        for i, (w, b) in enumerate(self.layers):
            x = x @ w.T + b
            if i < len(self.layers) - 1:
                x = np.tanh(x)
        return command(x)
