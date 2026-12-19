"""Public test data, the same bytes for everybody: COCO val2017 images with their truth, Intel's sample videos.

    python -m spikes.accel.public DIR      # -> DIR/frames, DIR/truth.json, DIR/videos (about 130 MB, 250 MB more on the way)

Images: the first COUNT of COCO val2017 (by id) with 640x480 pixels, the robot
camera's landscape shape. Annotations CC BY 4.0, the images keep their
photographers' Flickr licences. Videos: CC BY 4.0. None of it goes into git.
Standard library only.
"""
import argparse
import hashlib
import json
import os
import shutil
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

COCO = "https://s3.amazonaws.com/images.cocodataset.org/"
ANNOTATIONS = "annotations/annotations_trainval2017.zip"
ANNOTATIONS_SHA256 = "113a836d90195ee1f884e704da6304dfaaecff1f023f49b6ca93c4aaae470268"
COUNT = 500
TRIES = 5
IMAGES_SHA256 = "a65a11a18cbebcbc25e4bd6bfc7065e5b2cd0fa48ad711766124a3744cc7ded4"  # over all images, see digest()
VIDEOS = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/57978890822836f2b4743852f04f62fc511757e4/"
VIDEO_SHA256 = {
    "person-bicycle-car-detection.mp4": "452b11b7e0efbd019f1d9570d0c790e90416ad4ad29eec6003872d08443140ef",
    "face-demographics-walking.mp4": "91af68da819a9c0caab06c6c21414e6ebdb378ff28fee90e1f937165bc1007c6",
    "classroom.mp4": "a69bd5e39ff0e74286d13bcbfdadddd307b85decd2d9853db7518e0028785e31",
    "bottle-detection.mp4": "d52ba94aedf8a923c342fe9ea1d2bd85f712c4cc0f49a6de1bac43eebe3a48ff",
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(url, path, wanted=None):
    """Download unless it is there; a file with the wrong checksum is an error."""
    if not os.path.exists(path):
        for attempt in range(TRIES):
            try:
                with urllib.request.urlopen(url, timeout=60) as response, open(path + ".part", "wb") as f:
                    shutil.copyfileobj(response, f)
                break
            except OSError:         # the image server resets connections now and then
                if attempt == TRIES - 1:
                    raise
                time.sleep(2 ** attempt)
        os.replace(path + ".part", path)
    if wanted is not None and sha256(path) != wanted:
        raise SystemExit("%s: sha256 %s, expected %s" % (path, sha256(path), wanted))


def digest(folder, names):
    """One checksum for many files."""
    total = hashlib.sha256()
    for name in sorted(names):
        total.update(("%s %s\n" % (name, sha256(os.path.join(folder, name)))).encode())
    return total.hexdigest()


def select(coco, count=COUNT, size=(640, 480)):
    """COCO's instances file -> {file name: [{label, box 0..1, crowd}]}."""
    images = sorted((i for i in coco["images"] if (i["width"], i["height"]) == size), key=lambda i: i["id"])[:count]
    names = {c["id"]: c["name"] for c in coco["categories"]}
    truth = {i["file_name"]: [] for i in images}
    files = {i["id"]: i["file_name"] for i in images}
    for a in coco["annotations"]:
        if a["image_id"] in files:
            x, y, w, h = a["bbox"]
            box = [round(v, 4) for v in (x / size[0], y / size[1], (x + w) / size[0], (y + h) / size[1])]
            truth[files[a["image_id"]]].append({"label": names[a["category_id"]], "box": box,
                                                "crowd": bool(a["iscrowd"])})
    return truth


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    folder = parser.parse_args(argv).folder
    frames, videos = os.path.join(folder, "frames"), os.path.join(folder, "videos")
    os.makedirs(frames, exist_ok=True)
    os.makedirs(videos, exist_ok=True)
    for name, wanted in VIDEO_SHA256.items():
        fetch(VIDEOS + name, os.path.join(videos, name), wanted)
    archive = os.path.join(folder, "annotations.zip")
    fetch(COCO + ANNOTATIONS, archive, ANNOTATIONS_SHA256)
    with zipfile.ZipFile(archive) as z, z.open("annotations/instances_val2017.json") as f:
        truth = select(json.load(f))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda name: fetch(COCO + "val2017/" + name, os.path.join(frames, name)), truth))
    found = digest(frames, truth)
    if found != IMAGES_SHA256:
        raise SystemExit("images: sha256 %s, expected %s" % (found, IMAGES_SHA256))
    with open(os.path.join(folder, "truth.json"), "w", encoding="utf-8") as f:
        json.dump(truth, f)
    os.remove(archive)
    print("%d images with %d objects, %d videos in %s"
          % (len(truth), sum(map(len, truth.values())), len(VIDEO_SHA256), folder))


if __name__ == "__main__":
    main()
