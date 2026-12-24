"""Videos of the follow, roam, search or unstick evaluation: mission rules on the left, policy on the right.

    python -m learned_locomotion.follow.record --task follow --policy follow.npz --gait gait_policy_ppo.zip --rooms brisk:300003 --out videos
    python -m learned_locomotion.follow.record --task roam --policy roam.npz --gait gait_policy_ppo.zip --rooms home:300003 --out videos

Blue: the way walked. Follow: amber is the person, the ring 1 m around them
counts as "with the person". Unstick: red things are seen by no sensor. Needs requirements-train.txt plus Pillow and ffmpeg.
"""
import argparse
import multiprocessing
import os

from learned_locomotion.follow import evaluate as follow
from learned_locomotion.follow.world import NEAR_M
from learned_locomotion.goto import contract as C
from learned_locomotion.goto.evaluate import load_gait
from learned_locomotion.goto.record import COLORS, Filmer, side_by_side
from learned_locomotion.roam import evaluate as roam
from learned_locomotion.route.record import HomeFilmer
from learned_locomotion.search import evaluate as search
from learned_locomotion.unstick import evaluate as unstick
from learned_locomotion.unstick.world import AWAY_M


class FollowFilmer(Filmer):

    ring_m = NEAR_M
    every = 2

    def summary(self, result):
        share = 100 * result["with_person"]
        text = "with person %.0f %%" % share if result["gave_up_s"] is None else "gave up after %.0f s, %.0f %%" % (result["gave_up_s"], share)
        return text, share >= 50 and result["gave_up_s"] is None


class RoamFilmer(HomeFilmer):

    ring_m = 0.0

    def summary(self, result):
        return "%.1f m2 visited" % result["floor_m2"], result["floor_m2"] >= 1.0 and result["touched_s"] == 0


class SearchFilmer(HomeFilmer):

    ring_m = 0.1

    def summary(self, result):
        return "%s, %.0f s" % ("found" if result["success"] else "not found", result["seconds"]), result["success"]


class UnstickFilmer(Filmer):

    ring_m = AWAY_M

    def colors(self, w):
        solid = [c[0] < 40 for c in w.rooms.obst[0]]
        hidden = [h for h, s in zip(w.rooms.hidden[0], solid) if s]
        return [COLORS["new"] if i < len(hidden) and hidden[i] else COLORS[look] for i, look in enumerate(w.looks)]

    def summary(self, result):
        return "%s, %.0f s" % ("free" if result["success"] else "still stuck", result["seconds"]), result["success"]


TASKS = {"follow": (follow, FollowFilmer), "roam": (roam, RoamFilmer), "search": (search, SearchFilmer),
         "unstick": (unstick, UnstickFilmer)}


def film(task):
    name, policy, gait_path, speed, room, missing, out = task
    module, filmer = TASKS[name]
    kind, seed = room.split(":")
    gait, films = load_gait(gait_path), []
    for title, run, who in (("Rules", module.run_rules, speed), ("Learned policy", module.run_policy, C.Policy(policy))):
        f = filmer(title)
        result = run(who, gait, int(seed), kind, f, missing)
        f.finish(result)
        films.append((f, result))
    path = os.path.join(out, "%s_%s_%s%s.mp4" % (name, kind, seed, "" if missing == "none" else "_no_" + missing))
    side_by_side([f for f, _ in films], path, speedup=2 if name == "unstick" else 4)
    return path, [r for _, r in films]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--gait", required=True)
    ap.add_argument("--rules-speed", type=int, default=60)
    ap.add_argument("--missing", default="none")
    ap.add_argument("--rooms", nargs="+", required=True, help="kind:seed as in evaluate.py --json")
    ap.add_argument("--out", default="videos")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    jobs = [(args.task, args.policy, args.gait, args.rules_speed, r, args.missing, args.out) for r in args.rooms]
    with multiprocessing.get_context("spawn").Pool(min(6, len(jobs))) as pool:
        for path, results in pool.imap(film, jobs):
            print(path, results)


if __name__ == "__main__":
    main()
