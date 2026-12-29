"""Compare gait policies on every ground, with and without sensors.

    python -m learned_locomotion.evaluate_gait old=models_v3/gait_policy_ppo.zip new=models/gait_policy_ppo.zip

Each walk: 10 s, forward at a random speed or forward with a turn, floor,
masses, servos and sensor noise drawn per seed, the same for every policy.
Reported per ground: falls (or the belly on the ground), how much of the
commanded way it made, heading error, mean tilt, modelled servo power
(sim_env.STALL_W: for comparison only), how far the body sags below the
stance. A policy only fits the stance and lift in common.py it was trained with.
"""
import argparse
import json
import math
import multiprocessing

import numpy as np

from learned_locomotion import common

STEPS = 500
CASES = [(ground, "ok") for ground in ("flat", "rough", "sills")] + [("flat", "missing"), ("rough", "missing"),
                                                                    ("sills", "missing")]


def walk(env, policy, seed):
    rng = np.random.default_rng(seed)
    vx, wz = float(rng.uniform(0.5, 1.0)), float(rng.choice([0.0, 0.0, -0.6, 0.6]))
    env._sample_command = lambda: setattr(env, "cmd", (vx, wz))
    obs, _ = env.reset(seed=seed)
    yaw, way, turned, tilt, wanted_turn, wanted_way, fell = env._state()["yaw"], 0.0, 0.0, [], 0.0, 0.0, False
    watts, sags = [], []
    for _ in range(STEPS):
        action, _ = policy.predict(obs, deterministic=True)
        obs, _, fell, _, info = env.step(action)
        state = env._state()
        way += info["v_forward"] * common.DT
        wanted_way += info["vx_target"] * common.DT
        wanted_turn += info["wz_target"] * common.DT
        turned += common.wrap_pi(state["yaw"] - yaw)
        yaw = state["yaw"]
        watts.append(env.watts)
        sags.append(env.sag)
        tilt.append(math.hypot(state["roll"], state["pitch"]))
        if fell:
            break
    return {"sag": float(np.mean(sags)), "low": 100 * float(np.mean(np.array(sags) > 15)), "fell": bool(fell), "way": way / max(1e-6, wanted_way), "turn_deg": math.degrees(abs(turned - wanted_turn)),
            "tilt_deg": math.degrees(float(np.mean(tilt))), "watts": float(np.mean(watts)),
            "joule_per_m": float(np.sum(watts)) * common.DT / max(0.05, way)}


def run(job):
    import torch
    from stable_baselines3 import PPO

    from learned_locomotion.sim_env import PiCrawlerVisionEnv
    torch.set_num_threads(1)
    name, path, ground, sensors, seeds = job
    # built for all grounds, then held on one: the same weak servos and floors everywhere
    env = PiCrawlerVisionEnv(terrain="mixed", obstacles=False)
    env.terrain = ground
    env.sensor_modes = {s: sensors for s in ("imu", "vision", "ultrasonic")}
    policy = PPO.load(path, device="cpu")
    walks = [walk(env, policy, seed) for seed in seeds]
    env.close()
    return name, ground, sensors, walks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", nargs="+", help="name=gait_policy_ppo.zip")
    parser.add_argument("--walks", type=int, default=100)
    parser.add_argument("--seed", type=int, default=400000, help="away from the training seeds")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--json", help="write the numbers here")
    args = parser.parse_args()
    seeds = np.array_split(np.arange(args.seed, args.seed + args.walks), 4)
    policies = [p.split("=", 1) for p in args.policies]
    jobs = [(n, path, g, s, [int(i) for i in part]) for g, s in CASES for n, path in policies for part in seeds]
    found = {}
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        for name, ground, sensors, walks in pool.imap_unordered(run, jobs):
            found.setdefault((ground, sensors, name), []).extend(walks)
    rows = []
    print("%-6s %-8s %-8s %5s %6s %8s %8s %6s %6s" % ("ground", "sensors", "policy", "fell", "way", "heading", "tilt", "watts", "J/m"))
    for ground, sensors in CASES:
        for name, _ in policies:
            walks = found[ground, sensors, name]
            row = {"ground": ground, "sensors": sensors, "policy": name, "walks": len(walks),
                   "fell_pct": 100 * float(np.mean([w["fell"] for w in walks])),
                   "way_pct": 100 * float(np.median([w["way"] for w in walks])),
                   "turn_deg": float(np.median([w["turn_deg"] for w in walks])),
                   "tilt_deg": float(np.mean([w["tilt_deg"] for w in walks])),
                   "sag_mm": float(np.mean([w["sag"] for w in walks])), "low_pct": float(np.mean([w["low"] for w in walks])),
                   "watts": float(np.mean([w["watts"] for w in walks])),
                   "joule_per_m": float(np.median([w["joule_per_m"] for w in walks]))}
            rows.append(row)
            print("%-6s %-8s %-8s %4.0f%% %5.0f%% %6.0f deg %4.1f deg %6.2f %6.0f  sag %4.1f mm, >15 mm %3.0f%%" % (
                ground, sensors, name, row["fell_pct"], row["way_pct"], row["turn_deg"], row["tilt_deg"],
                row["watts"], row["joule_per_m"], row["sag_mm"], row["low_pct"]))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
