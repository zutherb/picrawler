"""Train one of the policies above the gait with PPO in the fast environment and write the actor as npz.

    python -m learned_locomotion.goto.train --timesteps 6000000 --out learned_locomotion/models/goto
    python -m learned_locomotion.goto.train --task route --timesteps 10000000 --out runs

Needs requirements-train.txt without tensorflow; the result needs only numpy.
"""
import argparse
import os
import time

import numpy as np

from learned_locomotion.follow.env import FollowSim
from learned_locomotion.goto import contract as C
from learned_locomotion.goto.env import GotoSim
from learned_locomotion.roam.env import RoamSim
from learned_locomotion.route.env import RouteSim
from learned_locomotion.search.env import SearchSim
from learned_locomotion.unstick.env import UnstickSim

HIDDEN = [64, 64]
WARM_UP, LOG_STD_GOING_ON = 500_000, -1.2     # --start: steps for the critic alone, how far to try things out
TASKS = {"goto": GotoSim, "route": RouteSim, "follow": FollowSim, "roam": RoamSim, "search": SearchSim,
         "unstick": UnstickSim}


def in_flats(task, share, sizes=150, careful=False):
    """The task's simulator with this share of its rooms being flats, depth that comes and goes,
    careful: touching things costs more."""
    sim = TASKS[task]
    world = type("Flat" + sim.world.__name__, (sim.world,), {"flat_share": share, "pool_size": sizes})
    care = {} if task == "unstick" or not careful else {"near_m": max(sim.near_m, 0.12), "near_cost": max(sim.near_cost, 0.35),
                                         "touch_cost": max(sim.touch_cost, 2.0)}
    return type("Flat" + sim.__name__, (sim,), dict(care, world=world, floor_lapse_s=30.0))


def vec_env(task, n, seed, flats=0.0, careful=False):
    import gymnasium as gym
    from stable_baselines3.common.vec_env import VecEnv

    class Vec(VecEnv):
        def __init__(self):
            self.sim = (in_flats(task, flats, careful=careful) if flats else TASKS[task])(n, seed)
            super().__init__(n, gym.spaces.Box(-1, 1, (C.OBS_DIM,), np.float32),
                             gym.spaces.Box(-1, 1, (C.ACT_DIM,), np.float32))
            self.stats, self.returns = [], np.zeros(n)

        def reset(self):
            return self.sim.obs

        def step_async(self, actions):
            self.actions = actions

        def step_wait(self):
            obs, reward, done, info = self.sim.step(self.actions)
            self.returns += reward
            infos = [{} for _ in range(n)]
            for i in np.flatnonzero(done):
                infos[i] = {"terminal_observation": info["final_obs"][i], "TimeLimit.truncated": bool(info["timeout"][i])}
                self.stats.append((info["success"][i], info["steps"][i] * C.DT, self.returns[i]))
                self.returns[i] = 0
            return obs, reward, done, infos

        def close(self):
            pass

        def get_attr(self, name, indices=None):
            return [None] * n

        def set_attr(self, *a, **k):
            pass

        def env_method(self, *a, **k):
            return [None] * n

        def env_is_wrapped(self, wrapper, indices=None):
            return [False] * n

    return Vec()


def actor(policy):
    import torch
    return [m for m in list(policy.mlp_extractor.policy_net) + [policy.action_net] if isinstance(m, torch.nn.Linear)]


def load_actor(policy, path):
    """Go on from a trained actor; inputs it did not have yet start without influence."""
    import torch
    with np.load(path) as f, torch.no_grad():
        for i, layer in enumerate(actor(policy)):
            w = f["w%d" % i]
            layer.weight.zero_()
            layer.weight[:, :w.shape[1]] = torch.as_tensor(w)
            layer.bias.copy_(torch.as_tensor(f["b%d" % i]))


def save_actor(policy, path):
    layers = actor(policy)
    np.savez(path, **{"%s%d" % (k, i): getattr(m, a).detach().numpy()
                      for i, m in enumerate(layers) for k, a in (("w", "weight"), ("b", "bias"))})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", choices=sorted(TASKS), default="goto")
    ap.add_argument("--timesteps", type=int, default=6_000_000)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", help="npz to go on from instead of starting anew")
    ap.add_argument("--careful", action="store_true", help="touching things and coming near costs more")
    ap.add_argument("--flats", type=float, default=0.0, help="share of the rooms that are whole flats (goto/flats.py)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "goto"))
    args = ap.parse_args(argv)
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "%s_%d.npz" % (args.task, args.seed))
    env, start = vec_env(args.task, args.envs, args.seed, args.flats, args.careful), time.time()

    class Report(BaseCallback):
        def _on_step(self):
            return True

        def _on_rollout_start(self):
            if args.start and self.num_timesteps < WARM_UP:         # the critic has to learn first what the actor is worth
                load_actor(self.model.policy, args.start)
                with torch.no_grad():
                    self.model.policy.log_std.fill_(LOG_STD_GOING_ON)

        def _on_rollout_end(self):
            if self.num_timesteps // 250_000 != (self.num_timesteps - args.envs * 64) // 250_000 and env.stats:
                s = np.array(env.stats[-2000:], float)
                print("%5.2fM %4.0fs success %.2f, %4.1f s, return %+.2f, std %.2f" % (
                    self.num_timesteps / 1e6, time.time() - start, s[:, 0].mean(), s[:, 1].mean(), s[:, 2].mean(),
                    float(self.model.policy.log_std.exp().mean())), flush=True)
                save_actor(self.model.policy, path)

    model = PPO("MlpPolicy", env, n_steps=64, batch_size=2048, n_epochs=6, gamma=0.99, gae_lambda=0.95,
                learning_rate=lambda left: (2e-4 if args.start else 5e-4) * max(left, 0.1),
                ent_coef=0.0 if args.start else 0.002, seed=args.seed, device="cpu",
                policy_kwargs=dict(net_arch=dict(pi=HIDDEN, vf=[128, 128]), log_std_init=-0.5))
    if args.start:
        load_actor(model.policy, args.start)
    model.learn(args.timesteps, callback=Report())
    save_actor(model.policy, path)
    x = np.random.default_rng(0).uniform(-1, 1, (64, C.OBS_DIM)).astype(np.float32)
    ref, _ = model.predict(x, deterministic=True)
    assert np.abs(C.Policy(path)(x) - C.command(ref)).max() < 1e-4, "numpy copy differs from PyTorch"
    print("saved", path)


if __name__ == "__main__":
    main()
