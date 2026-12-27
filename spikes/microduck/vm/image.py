"""Unpacks the duck's OS image and takes out what the VM needs from outside.

    python image.py unpack IMAGE.wic.zst base.img
    python image.py extract base.img FOLDER     kernel, its configuration, the detector networks

The networks come from the same image the VM boots, so the simulated NPU
(npu.py) always has the .onnx for the .rknn the duck's software loads.
"""
import pathlib
import struct
import sys
import zlib

BLOCK = 1 << 20


def unpack(source, target):
    import zstandard
    zeros = bytes(BLOCK)
    with open(source, "rb") as f, open(target, "wb") as out, zstandard.ZstdDecompressor().stream_reader(f) as data:
        for block in iter(lambda: data.read(BLOCK), b""):
            if block == zeros[:len(block)]:
                out.seek(len(block), 1)          # a hole: 9 GB on paper, 1 GB on the disk
            else:
                out.write(block)
        out.truncate()


def partition(image, label):
    """Byte offset of a GPT partition."""
    image.seek(512)
    header = image.read(92)
    if header[:8] != b"EFI PART":
        raise SystemExit("image: no GPT")
    first, count, size = struct.unpack("<QII", header[72:88])
    image.seek(first * 512)
    for _ in range(count):
        entry = image.read(size)
        if entry[56:128].decode("utf-16le").rstrip("\0") == label:
            return struct.unpack("<Q", entry[32:40])[0] * 512
    raise SystemExit("image: no partition %s" % label)


def kernel_config(kernel):
    """CONFIG_IKCONFIG: the kernel carries its own configuration."""
    start = kernel.find(b"IKCFG_ST")
    if start < 0:
        raise SystemExit("image: the kernel does not carry its configuration")
    return zlib.decompressobj(31).decompress(kernel[start + 8:])


def extract(source, folder):
    import ext4
    folder = pathlib.Path(folder)
    (folder / "models").mkdir(parents=True, exist_ok=True)
    with open(source, "rb") as image:
        volume = ext4.Volume(image, offset=partition(image, "rootfs_a"))

        def read(path):
            return volume.inode_at(path).open().read()

        names = [entry[0].name_str for entry in volume.inode_at("/boot").opendir()]
        kernel_name = next(n for n in names if n.startswith("Image-"))
        kernel = read("/boot/" + kernel_name)
        (folder / "Image").write_bytes(kernel)
        (folder / "config").write_bytes(kernel_config(kernel))
        for kind in ("duck", "person"):
            home = "/opt/robot/detector/" + kind
            release = volume.inode_at(home + "/current").readlink().decode()      # inode_at does not follow links
            for suffix in ("rknn", "onnx"):
                name = "%s_detect.%s" % (kind, suffix)
                (folder / "models" / name).write_bytes(read("%s/%s/%s" % (home, release, name)))
    print("image: %s" % kernel_name)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("unpack", "extract"):
        raise SystemExit(__doc__)
    {"unpack": unpack, "extract": extract}[sys.argv[1]](*sys.argv[2:])
