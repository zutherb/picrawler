"""How fast the simulated robot really walks and turns for a command (PyBullet, gait policy).

    python -m learned_locomotion.goto.calibrate --gait gait_policy_ppo.zip

Source of VX_GAIN, WZ_LIN and WZ_QUAD in contract.py. Mean over 8 randomized
robots, 3 s of steady walking after 1 s of starting.
"""
import argparse
import multiprocessing

import numpy as np


def job(task):
    gait_path, vx, wz = task
    from learned_locomotion import sim_env
    from learned_locomotion.goto.evaluate import load_gait
    gait = load_gait(gait_path)
    env = sim_env.PiCrawlerVisionEnv(obstacles=False)
    env.sensor_modes = {"imu": "ok", "vision": "missing", "ultrasonic": "ok"}
    env._sample_command = lambda: None
    out = []
    for seed in range(8):
        env.cmd = (vx, wz)
        obs, _ = env.reset(seed=seed)
        rows = []
        for _ in range(200):
            obs, _, done, _, _ = env.step(gait(obs))
            state = env._state()
            rows.append((state["v_forward"], state["yaw_rate"]))
            if done:
                break
        out.append(np.mean(rows[50:], axis=0))
    return vx, wz, np.mean(out, axis=0), np.std(out, axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gait", required=True)
    args = ap.parse_args()
    grid = [(args.gait, vx, wz) for vx in (-0.5, 0.0, 0.3, 0.6, 1.0) for wz in (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)]
    with multiprocessing.get_context("spawn").Pool() as pool:
        for vx, wz, mean, std in pool.imap(job, grid):
            print("vx %+.2f wz %+.2f -> %+.3f +- %.3f m/s, %+.2f +- %.2f rad/s" % (vx, wz, mean[0], std[0], mean[1], std[1]))


if __name__ == "__main__":
    main()
