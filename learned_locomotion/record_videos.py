"""Videos of the gait in simulation: the trained policy next to the plain CPG trot.

    python -m learned_locomotion.record_videos --out videos/        # one MP4 per scenario + metrics.json

Each scenario gives both robots the same fixed command, seed and obstacle;
the left half is CPG + policy offsets, the right half the CPG alone (zero
offsets). A chase camera follows each robot. Printed per run: distance
walked, speed against the command, heading drift and the worst tilt.
Needs pybullet, stable-baselines3, Pillow and ffmpeg (requirements-train.txt).
"""
import argparse
import json
import math
import os
import subprocess

import numpy as np
import pybullet as p
from PIL import Image, ImageDraw

from . import common, sim_env

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 640, 400
FPS = 25                     # every second control step (50 Hz)

ALL_OK = {"imu": "ok", "vision": "ok", "ultrasonic": "ok"}
NO_SENSORS = {"imu": "missing", "vision": "missing", "ultrasonic": "missing"}
# name, vx, wz in [-1, 1], seconds, obstacle ahead (m) or None, sensor modes
SCENARIOS = [
    ("forward", 1.0, 0.0, 10.0, None, ALL_OK),
    ("turn_left", 0.0, 1.0, 8.0, None, ALL_OK),
    ("curve", 0.6, 0.5, 10.0, None, ALL_OK),
    ("backward", -0.5, 0.0, 8.0, None, ALL_OK),
    ("obstacle", 1.0, 0.0, 10.0, 0.5, ALL_OK),
    ("no_sensors", 1.0, 0.0, 10.0, None, NO_SENSORS),
    ("imu_only", 0.6, 0.5, 10.0, None, {"imu": "ok", "vision": "missing", "ultrasonic": "missing"}),
]


def make_env(seed, obstacle, sensors=None):
    env = sim_env.PiCrawlerVisionEnv(randomize=False, obstacles=False, seed=None)
    env.sensor_modes = sensors
    env.reset(seed=seed)
    # face along +y (body forward), so both robots and their cameras line up
    pos = [0, 0, 0.058 + env.com[2]]
    p.resetBasePositionAndOrientation(env.robot, pos, p.getQuaternionFromEuler([0, 0, 0]), physicsClientId=env.client)
    if obstacle is not None:
        p.resetBasePositionAndOrientation(env.obstacle, [0, obstacle, 0.08], [0, 0, 0, 1], physicsClientId=env.client)
    env.sensors = sim_env.Sensors(env, env.np_random, env.randomize, sensors)   # readings after the move
    env.sensors.update(env._state(), 0)
    return env


def chase_frame(env, state):
    x, y, z = state["pos"]
    view = p.computeViewMatrixFromYawPitchRoll([x, y, 0.03], 0.75, math.degrees(state["yaw"]) - 30, -30, 0, 2,
                                               physicsClientId=env.client)
    proj = p.computeProjectionMatrixFOV(60, W / 2 / H, 0.01, 5.0, physicsClientId=env.client)
    img = p.getCameraImage(W // 2, H, view, proj, renderer=p.ER_TINY_RENDERER, physicsClientId=env.client)[2]
    return np.reshape(img, (H, W // 2, 4))[:, :, :3].astype(np.uint8)


def label(frame, lines):
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    for i, text in enumerate(lines):
        d.text((8, 6 + 14 * i), text, fill=(20, 22, 29))
    return np.asarray(im)


def run(model, name, vx, wz, seconds, obstacle, sensors, out_dir, seed=3, heading=True):
    envs = {"policy": make_env(seed, obstacle, sensors), "cpg only": make_env(seed, obstacle, sensors)}
    for env in envs.values():
        env.cmd = (vx, wz)
        env._sample_command = lambda: None           # keep the scenario's command
    obs = {k: e._observe() for k, e in envs.items()}
    # the robot loop's outer heading hold (common.heading_hold), on the policy only
    target = envs["policy"].sensors.imu_yaw() if heading else None
    start = {k: e._state() for k, e in envs.items()}
    stats = {k: {"tilt": 0.0, "fell": False, "turned": 0.0, "yaw": start[k]["yaw"]} for k in envs}
    path = os.path.join(out_dir, "%s.mp4" % name)
    ffmpeg = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                               "-s", "%dx%d" % (W, H), "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                               "-pix_fmt", "yuv420p", "-crf", "22", path], stdin=subprocess.PIPE)
    steps = int(seconds / common.DT)
    for step in range(steps):
        halves = []
        for key, env in envs.items():
            if key == "policy":
                if target is not None:
                    env.cmd = (vx, common.heading_hold(wz, target, env.sensors.imu_yaw()))
                    obs[key] = env._observe()
                action, _ = model.predict(obs[key], deterministic=True)
            else:
                action = np.zeros(common.ACT_DIM, np.float32)
            if not stats[key]["fell"]:
                obs[key], _, terminated, _, _ = env.step(action)
                stats[key]["fell"] = bool(terminated)
            state = env._state()
            stats[key]["tilt"] = max(stats[key]["tilt"], abs(state["roll"]), abs(state["pitch"]))
            # summed, not end minus start: a turn past 180 degrees must not wrap
            stats[key]["turned"] += (state["yaw"] - stats[key]["yaw"] + math.pi) % (2 * math.pi) - math.pi
            stats[key]["yaw"] = state["yaw"]
            turned = math.degrees(stats[key]["turned"])
            if step % 2 == 0:
                moved = np.linalg.norm(state["pos"][:2] - start[key]["pos"][:2])
                halves.append(label(chase_frame(env, state), [
                    "%s   %s   vx %.1f  wz %.1f   sensors: %s" % (key, name, vx, wz, " ".join(
                        k for k, v in sensors.items() if v == "ok") or "none"),
                    "t %4.1f s   walked %5.1f cm   turned %+5.0f deg" % ((step + 1) * common.DT, moved * 100, turned),
                    "tilt max %4.1f deg%s" % (math.degrees(stats[key]["tilt"]), "   FELL" if stats[key]["fell"] else "")]))
        if halves:
            frame = np.concatenate(halves, axis=1)
            frame[:, W // 2 - 1:W // 2 + 1] = 255
            ffmpeg.stdin.write(frame.tobytes())
    ffmpeg.stdin.close()
    ffmpeg.wait()
    result = {"video": os.path.basename(path), "command": [vx, wz], "seconds": seconds, "obstacle_m": obstacle,
              "sensors": sensors}
    for key, env in envs.items():
        state = env._state()
        moved = float(np.linalg.norm(state["pos"][:2] - start[key]["pos"][:2]))
        heading = math.atan2(*(state["pos"][:2] - start[key]["pos"][:2])[::-1]) if moved > 0.01 else 0.0
        turned = math.degrees(stats[key]["turned"])
        result[key] = {"walked_cm": round(moved * 100, 1), "speed_cm_s": round(moved * 100 / seconds, 2),
                       "commanded_cm_s": round(abs(vx) * common.MAX_VX * 100, 2),
                       "turned_deg": round(turned, 1),
                       "commanded_turn_deg": round(math.degrees(wz * common.MAX_WZ * seconds), 1),
                       # sideways drift while walking straight: where it went against +y
                       "path_deg": round(math.degrees(heading) - 90.0, 1) if moved > 0.01 else None,
                       "tilt_max_deg": round(math.degrees(stats[key]["tilt"]), 1), "fell": stats[key]["fell"]}
        env.close()
    print(json.dumps({name: result}), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", default=os.path.join(HERE, "models", "gait_policy_ppo.zip"))
    parser.add_argument("--out", default="videos")
    parser.add_argument("--only", nargs="*", help="scenario names")
    parser.add_argument("--no-heading", action="store_true", help="policy without the outer heading hold")
    args = parser.parse_args(argv)
    from stable_baselines3 import PPO
    model = PPO.load(args.policy, device="cpu")
    if model.observation_space.shape != (common.OBS_DIM,):
        parser.error("%s expects %s inputs, the contract has %d: train a new one"
                     % (args.policy, model.observation_space.shape, common.OBS_DIM))
    os.makedirs(args.out, exist_ok=True)
    results = {s[0]: run(model, *s, args.out, heading=not args.no_heading)
               for s in SCENARIOS if not args.only or s[0] in args.only}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
