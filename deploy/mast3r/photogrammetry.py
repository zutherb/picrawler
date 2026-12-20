"""Photos all around an object -> closed, coloured 3D model.

    python3 photogrammetry.py run <photo set directory>

Steps: COLMAP finds the camera poses; a plane sweep on the GPU gives one depth
map per photo (COLMAP's own dense stereo needs NVIDIA/CUDA, this does not);
the maps are fused, Poisson meshing closes the surface, and the result is put
upright, trimmed, coloured and written as GLB, web viewer and preview.

Every step is its own process: pycolmap and torch each bring an OpenMP
runtime and must not be loaded together. `px` below is the size one depth-map
pixel covers at the object; all distances are multiples of it, because the
model has no real-world scale.
"""
import base64
import collections
import html
import json
import os
import struct
import subprocess
import sys
import time

import numpy as np

from photo_sets import read_json, write_json

THREADS = min(16, os.cpu_count() or 4)
MAX_SIDE, DEPTH_SIDE = 3000, 1100       # photo and depth-map size, long side
PLANES, NEIGHBOURS, BEST, HALF = 160, 6, 3, 3
TRIANGLES = 220000
STEPS = (("align", "finding the camera positions"), ("depth", "computing depth maps"),
         ("fuse", "merging the depth maps"), ("mesh", "closing the surface"), ("finish", "writing the model"))


class Problem(Exception):
    """Something about the photos; the text is shown to the caller."""


def progress(work, **values):
    path = os.path.join(work, "status.json")
    write_json(path, dict(read_json(path), **values))


def colmap():
    sys.path.insert(0, os.environ.get("PYCOLMAP_PATH", "/work/colmap_lib"))
    import pycolmap
    return pycolmap


# --- 1. camera poses -------------------------------------------------------

def prepare(work):
    """One common size, sensor orientation: COLMAP then needs a single camera."""
    from PIL import Image
    source, target = os.path.join(work, "photos"), os.path.join(work, "images")
    os.makedirs(target, exist_ok=True)
    sizes, focal = {}, []
    for name in sorted(os.listdir(source)):
        try:
            with Image.open(os.path.join(source, name)) as im:
                sizes[name] = im.size
                f35 = im.getexif().get_ifd(0x8769).get(0xA405)
                if f35:
                    focal.append(float(f35) / 36)
        except (OSError, ValueError, Image.DecompressionBombError):
            continue
    if not sizes:
        raise Problem("None of the photos can be read.")
    (w, h), _ = collections.Counter(sizes.values()).most_common(1)[0]
    scale = min(1.0, MAX_SIDE / max(w, h))
    size, used = (round(w * scale), round(h * scale)), 0
    for name, (a, b) in sizes.items():
        if (a, b) not in ((w, h), (h, w)):
            continue
        with Image.open(os.path.join(source, name)) as im:
            im = im.convert("RGB")
            if (a, b) != (w, h):
                im = im.transpose(Image.Transpose.ROTATE_90)
            im.resize(size, Image.LANCZOS).save(os.path.join(target, "%04d.jpg" % used), quality=95)
        used += 1
    return size, used, float(np.median(focal)) * max(size) if focal else None


def align(work):
    size, used, focal = prepare(work)
    if used < 8:
        raise Problem("Only %d photos have the same size; use one camera without cropping." % used)
    pc = colmap()
    db, images, sparse = (os.path.join(work, n) for n in ("colmap.db", "images", "sparse"))
    os.makedirs(sparse, exist_ok=True)
    extraction, matching = pc.FeatureExtractionOptions(), pc.FeatureMatchingOptions()
    extraction.use_gpu = matching.use_gpu = False
    extraction.num_threads = matching.num_threads = THREADS
    reader = pc.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    if focal:
        reader.camera_params = "%f,%f,%f,0" % (focal, size[0] / 2, size[1] / 2)
    pc.extract_features(db, images, camera_mode=pc.CameraMode.SINGLE, reader_options=reader,
                        extraction_options=extraction)
    pc.match_exhaustive(db, matching_options=matching)
    mapping = pc.IncrementalPipelineOptions()
    mapping.num_threads = THREADS
    models = list(pc.incremental_mapping(db, images, sparse, mapping).values())
    if not models:
        raise Problem("The photos could not be connected; they need more overlap.")
    rec = max(models, key=lambda m: m.num_reg_images())
    if rec.num_reg_images() < 8:
        raise Problem("Only %d of %d photos could be connected; they need more overlap." % (rec.num_reg_images(), used))
    views = sorted((i for i in rec.images.values() if i.has_pose), key=lambda i: i.name)
    camera = next(iter(rec.cameras.values()))
    ids = sorted(rec.points3D)
    at = {k: n for n, k in enumerate(ids)}
    seen = [np.unique([at[p.point3D_id] for p in v.points2D if p.has_point3D()]) for v in views]
    np.savez(os.path.join(work, "cameras.npz"), names=[v.name for v in views],
             poses=np.array([np.asarray(v.cam_from_world().matrix()) for v in views]),
             camera=np.r_[camera.params, camera.width, camera.height],
             points=np.array([rec.points3D[k].xyz for k in ids]), seen=np.concatenate(seen),
             counts=[len(s) for s in seen])
    progress(work, aligned=len(views), usable=used, error_px=round(float(rec.compute_mean_reprojection_error()), 2))


# --- shared geometry ---------------------------------------------------------

def object_region(poses, points, crop=1.0):
    """Sphere around what all cameras look at: (centre, radius, median camera distance)."""
    eyes, views = -np.einsum("nji,nj->ni", poses[:, :, :3], poses[:, :, 3]), poses[:, 2, :3]
    across = np.eye(3) - views[:, :, None] * views[:, None]
    centre = np.linalg.solve(across.sum(0), (across @ eyes[:, :, None]).sum(0))[:, 0]
    distance = float(np.median(np.linalg.norm(eyes - centre, axis=1)))
    spread = np.linalg.norm(points - centre, axis=1)
    radius = min(1.15 * np.percentile(spread, 90), 0.6 * distance)
    return centre, float(radius * crop), distance


def find_ground(points, eyes, centre, radius, px, rounds=4000, seed=1):
    """The plane the object stands on: (point, unit normal up) or None.

    Only points around the object vote: the object itself has far more of them
    and would drown the ground. All cameras and nearly everything else must be
    above the plane, which rules out walls and the object's own flat sides."""
    spread = np.linalg.norm(points - centre, axis=1)
    everything, near = points[spread < 2.1 * radius], points[(spread > .85 * radius) & (spread < 2.1 * radius)]
    if len(near) < 50:
        return None
    rng, best, found = np.random.default_rng(seed), 0.08 * len(near), None
    for _ in range(rounds):
        a, b, c = near[rng.choice(len(near), 3, False)]
        n = np.cross(b - a, c - a)
        length = np.linalg.norm(n)
        if length < 1e-9:
            continue
        n = n / length
        if (centre - a) @ n < 0:
            n = -n
        on = np.abs((near - a) @ n) < 3.7 * px
        if on.sum() <= best or ((eyes - a) @ n > 0).mean() < 0.97:
            continue
        if ((everything - a) @ n > -3.7 * px).mean() < 0.9:
            continue
        best, found = on.sum(), (near[on], n)
    if found is None:
        return None
    inliers, n = found
    origin = inliers.mean(0)
    normal = np.linalg.svd(inliers - origin, full_matrices=False)[2][2]
    return origin, normal * np.sign(normal @ n)


class Scene:
    """cameras.npz plus the options, scaled to the depth maps."""

    def __init__(self, work):
        z = np.load(os.path.join(work, "cameras.npz"))
        self.names, self.poses, self.points = [str(n) for n in z["names"]], z["poses"], z["points"]
        self.seen = np.split(z["seen"], np.cumsum(z["counts"])[:-1])
        f, cx, cy, self.k, w, h = z["camera"]
        s = min(1.0, DEPTH_SIDE / max(w, h))
        self.width, self.height = round(w * s), round(h * s)
        self.f, self.cx, self.cy = f * s, cx * s, cy * s
        self.eyes = -np.einsum("nji,nj->ni", self.poses[:, :, :3], self.poses[:, :, 3])
        self.options = read_json(os.path.join(work, "options.json"))
        self.centre, self.radius, distance = object_region(self.poses, self.points, self.options.get("crop", 1.0))
        self.px = distance / self.f

    def rays(self):
        v, u = np.mgrid[0:self.height, 0:self.width]
        x, y = (u + .5 - self.cx) / self.f, (v + .5 - self.cy) / self.f
        bend = 1 + self.k * (x * x + y * y)
        return np.stack([x / bend, y / bend, np.ones_like(x)], -1)

    def neighbours(self, i):
        """Photos that share many points with photo i at a useful angle."""
        found = []
        for j in range(len(self.names)):
            common = np.intersect1d(self.seen[i], self.seen[j]) if j != i else ()
            if len(common) < 40:
                continue
            p = self.points[common]
            a, b = self.eyes[i] - p, self.eyes[j] - p
            cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
            angle = np.median(np.degrees(np.arccos(np.clip(cos, -1, 1))))
            found.append((len(common) * np.exp(-((angle - 14) / 10) ** 2), j))
        return [j for _, j in sorted(found, reverse=True)[:NEIGHBOURS]]


# --- 2. depth maps -----------------------------------------------------------

def depth(work):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    s, out = Scene(work), os.path.join(work, "depth")
    os.makedirs(out, exist_ok=True)
    W, H = s.width, s.height

    def tensor(a):
        return torch.tensor(np.asarray(a), dtype=torch.float32, device=device)

    def box(x):
        return F.avg_pool2d(x, 2 * HALF + 1, 1, HALF, count_include_pad=False)

    gray = []
    for name in s.names:
        with Image.open(os.path.join(work, "images", name)) as im:
            gray.append(tensor(im.convert("L").resize((W, H), Image.LANCZOS)) / 255)
    ray, made = tensor(s.rays()).permute(2, 0, 1), 0
    for i, name in enumerate(s.names):
        progress(work, done=i, total=len(s.names))
        near = s.neighbours(i)
        R, t = s.poses[i][:, :3], s.poses[i][:, 3]
        middle = R[2] @ s.centre + t[2]
        if len(near) < BEST or middle + s.radius <= 0:
            continue
        inverse = np.linspace(1 / (middle + s.radius), 1 / max(middle - s.radius, 0.06 * middle, 1e-6), PLANES)
        ref = gray[i][None, None]
        mean = box(ref)
        var = box(ref * ref) - mean * mean
        others = torch.stack([gray[j] for j in near])[:, None]
        turn = [s.poses[j][:, :3] @ R.T for j in near]
        shift = tensor(np.array([s.poses[j][:, 3] - r @ t for j, r in zip(near, turn)]))
        far = (tensor(np.array(turn)) @ ray.reshape(3, -1)).reshape(len(near), 3, H, W)
        scores = []
        with torch.no_grad():
            for w in inverse:
                p = far + shift[:, :, None, None] * float(w)
                z = p[:, 2].clamp(min=1e-6)
                x, y = p[:, 0] / z, p[:, 1] / z
                bend = 1 + s.k * (x * x + y * y)
                gx, gy = 2 * (s.f * x * bend + s.cx) / W - 1, 2 * (s.f * y * bend + s.cy) / H - 1
                inside = ((gx.abs() < 1) & (gy.abs() < 1) & (p[:, 2] > 0))[:, None]
                warped = F.grid_sample(others, torch.stack([gx, gy], -1), padding_mode="border", align_corners=False)
                m = box(warped)
                v = (box(warped * warped) - m * m).clamp(min=0)
                ncc = (box(warped * ref) - m * mean) / torch.sqrt((v + 2e-5) * (var.clamp(min=0) + 2e-5))
                scores.append(torch.where(inside, ncc, -torch.ones_like(ncc)).topk(BEST, 0).values.mean(0)[0])
            volume = torch.stack(scores)
            best, k = volume.max(0)
            c = k.clamp(1, PLANES - 2)
            lo, mid, hi = (volume.gather(0, (c + o)[None])[0] for o in (-1, 0, 1))
            part = (0.5 * (lo - hi) / (lo - 2 * mid + hi).clamp(max=-1e-6)).clamp(-.5, .5)
            d = 1 / (inverse[0] + (inverse[1] - inverse[0]) * (c + part))
            away = ray * d - tensor(R @ s.centre + t)[:, None, None]
            d[(k != c) | (best < .55) | (var[0, 0] < 4e-5) | ((away * away).sum(0) > s.radius ** 2)] = 0
        np.savez(os.path.join(out, name[:-4] + ".npz"), depth=d.cpu().numpy().astype(np.float32), near=near)
        made += 1
    if made < 5:
        raise Problem("Too few photos overlap enough for depth maps.")


# --- 3. fusion -----------------------------------------------------------------

def fuse(work):
    from PIL import Image
    from scipy.ndimage import map_coordinates
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    s, maps = Scene(work), {}
    for i, name in enumerate(s.names):
        path = os.path.join(work, "depth", name[:-4] + ".npz")
        if os.path.exists(path):
            with np.load(path) as z:
                maps[i] = (z["depth"], z["near"])
    ray, points, normals, colours, weights, photo = s.rays(), [], [], [], [], []
    for i, (d, near) in maps.items():
        R, t, X, m = s.poses[i][:, :3], s.poses[i][:, 3], ray * d[..., None], d > 0
        gx, gy, full = np.zeros_like(X), np.zeros_like(X), m.copy()
        gx[:, 2:-2], gy[2:-2] = X[:, 4:] - X[:, :-4], X[4:] - X[:-4]
        full[:, 2:-2] &= m[:, 4:] & m[:, :-4]
        full[2:-2] &= m[4:] & m[:-4]
        N = np.cross(gy, gx)
        N /= np.maximum(np.linalg.norm(N, axis=-1), 1e-12)[..., None]
        N[(N * X).sum(-1) > 0] *= -1
        facing = -(N * X).sum(-1) / np.maximum(np.linalg.norm(X, axis=-1), 1e-9)
        keep = full & (facing > .25)
        world, votes = (X[keep] - t) @ R, 0
        for j in near:
            if j not in maps:
                continue
            p = world @ s.poses[j][:, :3].T + s.poses[j][:, 3]
            z = np.maximum(p[:, 2], 1e-6)
            x, y = p[:, 0] / z, p[:, 1] / z
            bend = 1 + s.k * (x * x + y * y)
            other = map_coordinates(maps[j][0], [s.f * y * bend + s.cy - .5, s.f * x * bend + s.cx - .5], order=0)
            votes = votes + ((np.abs(other - z) < .004 * z) & (other > 0))
        ok = np.broadcast_to(votes, len(world)) >= 2
        with Image.open(os.path.join(work, "images", s.names[i])) as im:
            rgb = np.asarray(im.convert("RGB").resize((s.width, s.height), Image.LANCZOS))
        points.append(world[ok])
        normals.append((N[keep] @ R)[ok])
        colours.append(rgb[keep][ok].astype(np.float32))
        weights.append((votes * facing[keep])[ok] if ok.any() else np.zeros(0))
        photo.append(np.full(int(ok.sum()), len(photo)))
    P, N, C, w, photo = (np.concatenate(a) for a in (points, normals, colours, weights, photo))
    if len(P) < 5000:
        raise Problem("Hardly any surface found; the object may be too smooth, shiny or blurred.")

    def cells(size):
        _, index = np.unique(np.floor(P / size).astype(np.int64), axis=0, return_inverse=True)
        return index.ravel(), int(index.max()) + 1

    # photos differ in brightness and white balance: one gain per photo and channel
    index, n = cells(5.5 * s.px)
    log, gain, count = np.log(C + 6), np.zeros((len(points), 3)), np.bincount(index)
    per_photo = np.maximum(np.bincount(photo, minlength=len(points)), 1)
    for _ in range(25):
        for c in range(3):
            rest = log[:, c] - gain[photo, c]
            rest -= (np.bincount(index, rest, n) / count)[index]
            gain[:, c] += np.bincount(photo, rest, len(points)) / per_photo
        gain -= gain.mean(0)
    C = np.exp(log - gain[photo]) - 6

    index, n = cells(1.5 * s.px)
    total = np.bincount(index, w, n)
    P, N, C = (np.stack([np.bincount(index, w * a[:, c], n) / total for c in range(3)], 1) for a in (P, N, C))
    length = np.linalg.norm(N, axis=1)
    ok = (cKDTree(P).query_ball_point(P, 6 * s.px, return_length=True, workers=THREADS) >= 20) & (length > .5)
    P, N, C = P[ok], N[ok] / length[ok, None], C[ok]
    if len(P) < 3000:
        raise Problem("Hardly any surface found; the object may be too smooth, shiny or blurred.")
    pairs = cKDTree(P).query_pairs(4.6 * s.px, output_type="ndarray")
    graph = coo_matrix((np.ones(len(pairs), bool), (pairs[:, 0], pairs[:, 1])), (len(P), len(P)))
    label = connected_components(graph, False)[1]
    ok = label == np.bincount(label).argmax()
    write_cloud(os.path.join(work, "cloud.ply"), P[ok], N[ok], C[ok])


# --- 4. surface ------------------------------------------------------------------

def mesh(work):
    pc = colmap()
    cloud, full, small = (os.path.join(work, n) for n in ("cloud.ply", "mesh_full.ply", "mesh.ply"))
    for level, trim in ((10, 6), (9, 5), (8, 4)):
        # own process: PoissonRecon aborts the process on an error, and does so more often with several threads
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import pycolmap as pc; o = pc.PoissonMeshingOptions(); "
                "o.depth, o.trim, o.num_threads, o.color = %d, %d, 1, False; "
                "pc.poisson_meshing(sys.argv[2], sys.argv[3], o)" % (level, trim))
        if os.path.exists(full):
            os.remove(full)
        done = subprocess.run([sys.executable, "-c", code, sys.path[0], cloud, full])
        if done.returncode == 0 and os.path.exists(full) and os.path.getsize(full):
            break
    else:
        raise Problem("The surface could not be closed.")
    faces = len(read_ply(full)["face"])
    options = pc.MeshSimplificationOptions()
    options.target_face_ratio = min(1.0, TRIANGLES / max(faces, 1))
    options.num_threads = THREADS
    pc.simplify_mesh(full, small, options)


# --- 5. model files ------------------------------------------------------------------

def finish(work):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    s, cloud, m = Scene(work), read_ply(os.path.join(work, "cloud.ply"))["vertex"], read_ply(os.path.join(work, "mesh.ply"))
    V, F = columns(m["vertex"], "xyz"), m["face"]["list"].astype(np.int64)
    P, C = columns(cloud, "xyz"), columns(cloud, ("red", "green", "blue"))
    ground = find_ground(s.points, s.eyes, s.centre, s.radius, s.px)
    toward = s.eyes - s.centre
    origin, up = ground if ground else (s.centre, toward.mean(0) / np.linalg.norm(toward.mean(0)))
    flat = toward - np.outer(toward @ up, up)
    side = np.linalg.norm(flat, axis=1) / np.linalg.norm(toward, axis=1)
    first = int(np.argmax(side > .3))             # first photo that does not look straight down
    front = flat[first] / np.linalg.norm(flat[first])
    axes = np.stack([np.cross(up, front), up, front])
    V, P = (V - origin) @ axes.T, (P - origin) @ axes.T
    ok = cKDTree(P).query(V, workers=THREADS)[0] < 6.5 * s.px      # Poisson also invents surface where nothing was seen
    if ground and s.options.get("remove_ground", True):
        ok &= V[:, 1] > 9 * s.px
    F = F[ok[F].all(1)]
    if len(F) < 1000:
        raise Problem("Nothing is left of the surface; try remove_ground false or a larger crop.")
    edges = np.vstack([F[:, :2], F[:, 1:]])
    label = connected_components(coo_matrix((np.ones(len(edges), bool), edges.T), (len(V), len(V))), False)[1][F[:, 0]]
    F = F[label == np.bincount(label).argmax()]
    used, F = np.unique(F, return_inverse=True)
    V, F = V[used], F.reshape(-1, 3)
    distance, k = cKDTree(P).query(V, 24, workers=THREADS)
    w = 1 / (distance + .75 * s.px)
    C = ((C[k] * w[..., None]).sum(1) / w.sum(1)[:, None]).clip(0, 255).round().astype(np.uint8)
    centre = (V.max(0) + V.min(0)) / 2
    normal = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if ((V[F].mean(1) - centre) * normal).sum() < 0:
        F, normal = F[:, ::-1], -normal
    N = np.stack([np.bincount(F.ravel(), np.repeat(normal[:, c], 3), len(V)) for c in range(3)], 1)
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]
    V = (V - centre) / np.ptp(V, axis=0).max()
    out, credit = os.path.join(work, "out"), s.options.get("credit", "")
    os.makedirs(out, exist_ok=True)
    write_glb(os.path.join(out, "model.glb"), V, N, C, F, credit)
    write_viewer(os.path.join(out, "viewer.html"), V, N, C, F, credit)
    write_preview(os.path.join(out, "preview.png"), V, N, C, F)
    os.replace(os.path.join(work, "cloud.ply"), os.path.join(out, "cloud.ply"))
    state = read_json(os.path.join(work, "status.json"))
    progress(work, summary="%d triangles from %d of %d photos, camera error %.2f px, %s. No real-world scale."
             % (len(F), state["aligned"], state["photos"], state["error_px"],
                "standing upright" if ground else "no ground plane found, so it may be tilted"))


# --- files ---------------------------------------------------------------------------

PLY = {"float": "<f4", "double": "<f8", "uchar": "u1", "int": "<i4", "uint": "<u4"}


def columns(table, names):
    return np.stack([table[n] for n in names], 1).astype(float)


def read_ply(path):
    """Binary little-endian PLY with triangles, as COLMAP writes it."""
    with open(path, "rb") as f:
        data = f.read()
    at = data.index(b"end_header\n") + 11
    elements, tables = [], {}
    for line in data[:at].decode("ascii").splitlines():
        w = line.split()
        if w[0] == "element":
            elements.append((w[1], int(w[2]), []))
        elif w[:2] == ["property", "list"]:
            elements[-1][2].extend([("n", PLY[w[2]]), ("list", PLY[w[3]], (3,))])
        elif w[0] == "property":
            elements[-1][2].append((w[2], PLY[w[1]]))
    for name, count, fields in elements:
        tables[name] = np.frombuffer(data, np.dtype(fields), count, at)
        at += tables[name].nbytes
    if "face" in tables and not (tables["face"]["n"] == 3).all():
        raise ValueError("not a triangle mesh")
    return tables


def write_cloud(path, P, N, C):
    names = ("x", "y", "z", "nx", "ny", "nz", "red", "green", "blue")
    table = np.zeros(len(P), np.dtype([(n, "<f4" if k < 6 else "u1") for k, n in enumerate(names)]))
    for n, column in zip(names, np.c_[P, N, C.clip(0, 255).round()].T):
        table[n] = column
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(P)
                 + "".join("property %s %s\n" % ("float" if k < 6 else "uchar", n) for k, n in enumerate(names))
                 + "end_header\n").encode("ascii"))
        f.write(table.tobytes())


def write_glb(path, V, N, C, F, credit=""):
    linear = ((C / 255.) ** 2.2 * 255).round().astype(np.uint8)        # glTF vertex colours are linear
    parts = [V.astype("<f4"), N.astype("<f4"), np.c_[linear, np.full(len(V), 255, np.uint8)], F.astype("<u4").ravel()]
    views, at = [], 0
    for part, target in zip(parts, (34962, 34962, 34962, 34963)):
        views.append({"buffer": 0, "byteOffset": at, "byteLength": part.nbytes, "target": target})
        at += part.nbytes
    asset = {"version": "2.0", "generator": "picrawler photogrammetry (COLMAP)"}
    if credit:
        asset["copyright"] = credit
    document = {
        "asset": asset, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2}, "indices": 3, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": .95}, "doubleSided": True}],
        "buffers": [{"byteLength": at}], "bufferViews": views,
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(V), "type": "VEC3",
                       "min": parts[0].min(0).tolist(), "max": parts[0].max(0).tolist()},
                      {"bufferView": 1, "componentType": 5126, "count": len(V), "type": "VEC3"},
                      {"bufferView": 2, "componentType": 5121, "normalized": True, "count": len(V), "type": "VEC4"},
                      {"bufferView": 3, "componentType": 5125, "count": int(F.size), "type": "SCALAR"}]}
    head = json.dumps(document).encode("utf-8")
    head += b" " * (-len(head) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 28 + len(head) + at) + struct.pack("<I4s", len(head), b"JSON") + head
                + struct.pack("<I4s", at, b"BIN\0"))
        for part in parts:
            f.write(part.tobytes())


VIEWER = '''<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>3D model</title>
<style>body{margin:0;background:#14161D;color:#d5d7de;font:13px/1.45 system-ui;overflow:hidden}canvas{width:100vw;height:100vh;display:block;cursor:grab;touch-action:none}p{position:fixed;left:16px;right:16px;margin:0}#h{top:12px;pointer-events:none}#l{bottom:12px;color:#9da1ad}</style></head><body>
<p id="h">Drag to turn, wheel to zoom, double-click to reset</p><canvas id="c" aria-label="3D model that can be turned"></canvas><p id="l">@CREDIT@</p><script>
const d=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer,c=document.getElementById("c"),g=c.getContext("webgl2",{antialias:true});
if(!g)document.getElementById("h").textContent="WebGL 2 is not available";
const V=new Float32Array(d("@V@")),N=new Int8Array(d("@N@")),C=new Uint8Array(d("@C@")),F=new Uint32Array(d("@F@"));let yaw=.35,pit=.12,dist=2.3;
const sh=(t,s)=>{const x=g.createShader(t);g.shaderSource(x,s);g.compileShader(x);return x},p=g.createProgram();
g.attachShader(p,sh(g.VERTEX_SHADER,`#version 300 es
in vec3 a;in vec3 n;in vec3 b;out vec3 v;out vec3 m;uniform vec4 u;vec3 r(vec3 q){float x=q.x*cos(u.x)+q.z*sin(u.x),z=-q.x*sin(u.x)+q.z*cos(u.x);return vec3(x,q.y*cos(u.y)-z*sin(u.y),q.y*sin(u.y)+z*cos(u.y));}
void main(){vec3 q=r(a);float w=u.z-q.z,k=2.6*min(1.,u.w);gl_Position=vec4(k*q.x/u.w,k*q.y,(w-.05)*1.01-.05,w);m=r(n);v=b;}`));
g.attachShader(p,sh(g.FRAGMENT_SHADER,`#version 300 es
precision highp float;in vec3 v;in vec3 m;out vec4 o;void main(){vec3 n=normalize(m);if(!gl_FrontFacing)n=-n;float l=.5+.5*max(dot(n,normalize(vec3(-.5,.6,.65))),0.)+.18*max(dot(n,normalize(vec3(.8,.1,.4))),0.);o=vec4(v*l*1.12,1.);}`));
g.linkProgram(p);g.useProgram(p);
const buf=(s,x,t,no)=>{g.bindBuffer(g.ARRAY_BUFFER,g.createBuffer());g.bufferData(g.ARRAY_BUFFER,x,g.STATIC_DRAW);const l=g.getAttribLocation(p,s);g.enableVertexAttribArray(l);g.vertexAttribPointer(l,3,t,no,0,0)};
buf("a",V,g.FLOAT,false);buf("n",N,g.BYTE,true);buf("b",C,g.UNSIGNED_BYTE,true);g.bindBuffer(g.ELEMENT_ARRAY_BUFFER,g.createBuffer());g.bufferData(g.ELEMENT_ARRAY_BUFFER,F,g.STATIC_DRAW);g.enable(g.DEPTH_TEST);g.clearColor(.078,.086,.114,1);
function draw(){const r=devicePixelRatio;c.width=innerWidth*r;c.height=innerHeight*r;g.viewport(0,0,c.width,c.height);g.clear(g.COLOR_BUFFER_BIT|g.DEPTH_BUFFER_BIT);g.uniform4f(g.getUniformLocation(p,"u"),yaw,pit,dist,c.width/c.height);g.drawElements(g.TRIANGLES,F.length,g.UNSIGNED_INT,0)}
c.onpointerdown=e=>c.setPointerCapture(e.pointerId);c.onpointermove=e=>{if(e.buttons){yaw+=e.movementX*.006;pit=Math.max(-1.5,Math.min(1.5,pit+e.movementY*.006));draw()}};
c.addEventListener("wheel",e=>{e.preventDefault();dist=Math.min(6,Math.max(.9,dist*Math.exp(e.deltaY*.001)));draw()},{passive:false});c.ondblclick=()=>{yaw=.35;pit=.12;dist=2.3;draw()};onresize=draw;draw();
</script></body></html>'''


def write_viewer(path, V, N, C, F, credit=""):
    page = VIEWER
    for mark, a in (("@V@", V.astype("<f4")), ("@N@", (N * 127).round().astype(np.int8)), ("@C@", C),
                    ("@F@", F.astype("<u4"))):
        page = page.replace(mark, base64.b64encode(a.tobytes()).decode("ascii"))
    with open(path, "w", encoding="utf-8") as f:
        f.write(page.replace("@CREDIT@", html.escape(credit)))          # last: the text may contain a mark


def write_preview(path, V, N, C, F, side=480):
    """The model from four sides, drawn as dense points."""
    from PIL import Image
    rng, light = np.random.default_rng(0), np.array([-.5, .6, .65]) / np.linalg.norm([-.5, .6, .65])
    b = rng.random((8 * len(F), 2))
    over = b.sum(1) > 1
    b[over] = 1 - b[over]
    b, T = np.c_[1 - b.sum(1), b], np.tile(F, (8, 1))
    P, M, K = ((a[T] * b[..., None]).sum(1) for a in (V, N, C))
    sheet = np.full((side, 4 * side, 3), (20, 22, 29), np.uint8)
    for q in range(4):
        y, x = .35 + q * np.pi / 2, .12
        R = (np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
             @ np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]))
        A, shade = P @ R.T, (.56 + .56 * np.maximum((M @ R.T) @ light, 0))[:, None]
        w = 2.3 - A[:, 2]
        order = np.argsort(-w)                                             # far to near: the nearest is written last
        u, v = ((side / 2 + a * A[:, c] / w * 1.3 * side).astype(int)[order] for a, c in ((1, 0), (-1, 1)))
        colour = (K * shade).clip(0, 255).astype(np.uint8)[order]
        for dv in (0, 1):
            for du in (0, 1):
                a, e = u + du, v + dv
                ok = (a >= 0) & (a < side) & (e >= 0) & (e < side)
                sheet[e[ok], a[ok] + q * side] = colour[ok]
    Image.fromarray(sheet).save(path)


# --- running -----------------------------------------------------------------------------

def run(work):
    progress(work, state="running", pid=os.getpid())
    for name, text in STEPS:
        started = time.time()
        progress(work, step=text, done=0, total=0)
        code = subprocess.run([sys.executable, os.path.abspath(__file__), name, work]).returncode
        if code:
            state = read_json(os.path.join(work, "status.json"))
            progress(work, state="failed", error=state.get("error") or "Internal error while %s." % text)
            return 1
        print("%s: %.0f s" % (name, time.time() - started), flush=True)
    progress(work, state="done", done=0, total=0)
    return 0


def main(argv):
    if len(argv) != 3 or argv[1] not in ("run", *(n for n, _ in STEPS)):
        print(__doc__)
        return 2
    work = os.path.abspath(argv[2])
    if argv[1] == "run":
        return run(work)
    try:
        globals()[argv[1]](work)
    except Problem as e:
        progress(work, error=str(e))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
