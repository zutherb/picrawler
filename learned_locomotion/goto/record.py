"""Videos of the evaluation: rules on the left, policy on the right, the same room.

    python -m learned_locomotion.goto.record --policy goto.npz --gait gait_policy_ppo.zip --rooms blocked:100003 --out videos

Needs requirements-train.txt plus Pillow and ffmpeg.
"""
import argparse
import math
import multiprocessing
import os
import subprocess

import numpy as np

from learned_locomotion.goto import contract as C
from learned_locomotion.goto.evaluate import load_gait, run_policy, run_rules

W, H, BAR, FPS = 640, 560, 64, 10
AMBER, DARK, LIGHT, GOOD, BAD = (255, 176, 32), (20, 22, 29), (235, 235, 240), (70, 190, 110), (225, 75, 70)
END_S = 2.5
COLORS = {"floor": [0.80, 0.78, 0.74, 1], "obstacle": [0.42, 0.50, 0.62, 1], "target": [1.0, 0.62, 0.05, 1], "wall": [0.9, 0.9, 0.92, 1], "new": [0.85, 0.27, 0.22, 1]}


class Filmer:

    ring_m = C.STOP_CM / 100            # drawn around the target's edge
    every = 1                           # keep one picture of so many (rendering is the slow part)

    def __init__(self, title):
        self.title, self.frames, self.path, self.view, self.calls = title, [], [], None, 0

    def colors(self, w):
        """One per body of the walk."""
        return [COLORS[look] for look in w.looks]

    def frame(self, w):
        """(centre, half size) of what to show: the whole room, detours included."""
        return np.zeros(2), w.rooms.half[0] + 0.15

    def _setup(self, w):
        p, c = w.p, w.env.client
        p.changeVisualShape(w.env.plane, -1, rgbaColor=COLORS["floor"], textureUniqueId=-1, physicsClientId=c)
        for body, color in zip(w.bodies, self.colors(w)):
            p.changeVisualShape(body, -1, rgbaColor=color, physicsClientId=c)
        half = w.rooms.half[0]
        (cx, cy), span = self.frame(w)
        reach = min(max(span[0], span[1] * W / H), max(half[0], half[1] * W / H) + 0.25)
        fov = 40.0
        height = reach / (math.tan(math.radians(fov / 2)) * W / H)
        self.view = np.array(p.computeViewMatrix([cx, cy - 0.45 * height, height], [cx, cy - 0.02 * height, 0], [0, 1, 0]))
        self.proj = np.array(p.computeProjectionMatrixFOV(fov, W / H, 0.1, 30))

    def pixel(self, x, y, z=0.0):
        m = self.proj.reshape(4, 4).T @ self.view.reshape(4, 4).T @ np.array([x, y, z, 1.0])
        return (m[0] / m[3] + 1) / 2 * W, (1 - m[1] / m[3]) / 2 * H + BAR

    def __call__(self, w):
        from PIL import Image, ImageDraw
        self.calls += 1
        if self.calls % self.every:
            return
        if self.view is None:
            self._setup(w)
        p = w.p
        _, _, rgb, _, _ = p.getCameraImage(W, H, self.view.tolist(), self.proj.tolist(), renderer=p.ER_TINY_RENDERER, shadow=0,
                                           lightDirection=[1.5, -2, 4], physicsClientId=w.env.client)
        img = Image.new("RGB", (W, H + BAR), DARK)
        img.paste(Image.fromarray(np.reshape(rgb, (H, W, 4))[:, :, :3].astype(np.uint8)), (0, BAR))
        draw = ImageDraw.Draw(img)
        x, y, yaw = w.rooms.pose[0]
        self.path.append((x, y))
        if len(self.path) > 1:
            draw.line([self.pixel(*q) for q in self.path], fill=(30, 110, 210), width=3)
        eye = w.rooms.eye()[0]                                      # the camera's view, one metre far
        for side in (-0.5, 0.5):
            a = yaw + side * w.rooms.hfov[0]
            draw.line([self.pixel(*eye), self.pixel(eye[0] + math.cos(a), eye[1] + math.sin(a))], fill=(120, 120, 130), width=1)
        tx, ty = w.rooms.target[0]
        ring = w.rooms.target_r[0] + self.ring_m
        draw.line([self.pixel(tx + ring * math.cos(a), ty + ring * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 49)],
                  fill=AMBER, width=2)
        self.touching = w.touched > getattr(self, "before", 0.0)
        self.before = w.touched
        self.t = w.t
        self._bar(draw, "%.1f s" % w.t, LIGHT, "touching" if self.touching else "")
        self.frames.append(img)

    def _bar(self, draw, text, color, note=""):
        from PIL import ImageFont
        big, small = ImageFont.load_default(26), ImageFont.load_default(20)
        draw.rectangle([0, 0, W, BAR], fill=DARK)
        draw.text((16, 16), self.title, font=big, fill=AMBER)
        draw.text((W - 16, 18), text, font=big, fill=color, anchor="ra")
        if note:
            draw.text((W / 2, 22), note, font=small, fill=BAD, anchor="ma")

    def summary(self, result):
        """(text, was it good) for the last picture."""
        text = "arrived" if result["success"] else "wrong place" if result["false_arrival"] else "fell over" if result["fell"] else "gave up"
        return "%s, %.0f s" % (text, result["seconds"]), result["success"]

    def finish(self, result):
        from PIL import ImageDraw
        img = self.frames[-1].copy()
        text, good = self.summary(result)
        touched = "touched something" if result["touched_s"] > 0 else ""
        self._bar(ImageDraw.Draw(img), text, GOOD if good else BAD, touched)
        self.frames.append(img)


def side_by_side(films, path, speedup=2):
    """The films next to each other as an MP4; a shorter one waits on its last picture."""
    from PIL import Image
    rate = speedup * FPS // films[0].every
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (2 * W + 4, H + BAR),
                           "-r", str(rate), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags",
                           "+faststart", path], stdin=subprocess.PIPE)
    for i in range(max(len(f.frames) for f in films) + int(END_S * rate)):
        img = Image.new("RGB", (2 * W + 4, H + BAR), AMBER)
        for k, f in enumerate(films):
            img.paste(f.frames[min(i, len(f.frames) - 1)], (k * (W + 4), 0))
        ff.stdin.write(img.tobytes())
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg failed for %s" % path)


def film(task):
    policy, gait_path, speed, room, out = task
    kind, seed = room.split(":")
    gait = load_gait(gait_path)
    films = []
    for title, run in (("Rules", lambda f: run_rules(speed, gait, int(seed), kind, f)),
                       ("Learned policy", lambda f: run_policy(C.Policy(policy), gait, int(seed), kind, f))):
        f = Filmer(title)
        result = run(f)
        f.finish(result)
        films.append((f, result))
    path = os.path.join(out, "goto_%s_%s.mp4" % (kind, seed))
    side_by_side([f for f, _ in films], path)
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
