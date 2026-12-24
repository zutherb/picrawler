"""Videos of the route evaluation: mission rules on the left, policy on the right, the same home.

    python -m learned_locomotion.route.record --policy route.npz --gait gait_policy_ppo.zip --rooms new:100003 --out videos

Blue: the way walked. Amber ring: the goal. Red things are not on the robot's map.
Needs requirements-train.txt plus Pillow and ffmpeg.
"""
import argparse
import multiprocessing
import os

import numpy as np

from learned_locomotion.goto import contract as C
from learned_locomotion.goto.evaluate import load_gait
from learned_locomotion.goto.record import COLORS, Filmer, side_by_side
from learned_locomotion.route.evaluate import run_policy, run_rules
from learned_locomotion.route.world import WALL_SLOTS


class HomeFilmer(Filmer):
    """The whole home from above."""

    ring_m = 0.18
    every = 2

    def colors(self, w):
        r = w.rooms
        used = np.flatnonzero(r.obst[0][:, 0] < 40)
        things = [COLORS["wall"] if j < WALL_SLOTS else COLORS["obstacle"] if r.mapped[0, j] else COLORS["new"] for j in used]
        return things + [COLORS[look] for look in w.looks[len(things):]]


def film(task):
    policy, gait_path, speed, room, out = task
    kind, seed = room.split(":")
    gait, films = load_gait(gait_path), []
    for title, run in (("Rules", lambda f: run_rules(speed, gait, int(seed), kind, f)),
                       ("Learned policy", lambda f: run_policy(C.Policy(policy), gait, int(seed), kind, f))):
        f = HomeFilmer(title)
        result = run(f)
        f.finish(result)
        films.append((f, result))
    path = os.path.join(out, "route_%s_%s.mp4" % (kind, seed))
    side_by_side([f for f, _ in films], path, speedup=4)
    return path, [r for _, r in films]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--policy", required=True)
    ap.add_argument("--gait", required=True)
    ap.add_argument("--rules-speed", type=int, default=60)
    ap.add_argument("--rooms", nargs="+", required=True, help="kind:seed as in evaluate.py --json")
    ap.add_argument("--out", default="videos")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    with multiprocessing.get_context("spawn").Pool(min(6, len(args.rooms))) as pool:
        for path, results in pool.imap(film, [(args.policy, args.gait, args.rules_speed, r, args.out) for r in args.rooms]):
            print(path, results)


if __name__ == "__main__":
    main()
