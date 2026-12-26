"""The simulated NPU, host side: runs the network behind a .rknn for npu.c.

    python npu.py MODELS_DIR [--port 7950] [--ms 22]

A .rknn cannot run here (Rockchip's runtime needs the chip), so the .onnx it was
converted from does: MODELS_DIR holds pairs NAME.rknn / NAME.onnx, found by the
.rknn's content. The answer is made to look like the NPU's: boxes as fractions
of the input, one INT8 step for the whole tensor, one network at a time, and no
sooner than --ms (Pollen: 22 to 26 ms for yolo11n at 320 on the RK3566).
Rounding inside the network is not simulated, so scores differ a little.
"""
import argparse
import hashlib
import pathlib
import socketserver
import struct
import threading
import time

import numpy as np
import onnxruntime

BOX_ROWS = 4
OUTPUT_RANGE = 1.4                        # what the shipped heads reach (docs/project/npu-bringup.md)
MAX_MODEL = 64 << 20


def like_npu(raw, side):
    """[rows, n] of the .onnx (boxes in pixels, scores) -> what the INT8 .rknn answers."""
    out = raw.astype(np.float32).copy()
    if out[:BOX_ROWS].max(initial=0) > 4:
        out[:BOX_ROWS] /= side
    step = OUTPUT_RANGE / 255
    return np.clip(np.round(out / step), 0, 255).astype(np.float32) * np.float32(step)


class Npu:
    def __init__(self, folder, ms, units="CPUAndNeuralEngine", threads=2):
        self.units, self.threads = units, threads
        self.seconds = ms / 1000
        self.lock = threading.Lock()      # the RK3566 has one core
        self.pairs = {hashlib.sha256(p.read_bytes()).digest(): p.with_suffix(".onnx")
                      for p in pathlib.Path(folder).glob("*.rknn") if p.with_suffix(".onnx").exists()}

    def open(self, rknn):
        path = self.pairs.get(hashlib.sha256(rknn).digest())
        if path is None:
            return None
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")     # leave the cores to the VM
        # 2 busy cores took 240 ms per picture, the Neural Engine 75; the GPU 30, but depth and window need it
        providers = ["CPUExecutionProvider"]
        if "CoreMLExecutionProvider" in onnxruntime.get_available_providers():
            cache = path.parent / "coreml" / self.units
            cache.mkdir(parents=True, exist_ok=True)
            providers.insert(0, ("CoreMLExecutionProvider", {
                "ModelFormat": "MLProgram", "MLComputeUnits": self.units, "RequireStaticInputShapes": "1",
                "ModelCacheDirectory": str(cache)}))
        return path.stem, onnxruntime.InferenceSession(str(path), options, providers=providers)

    def run(self, session, image):
        with self.lock:
            until = time.perf_counter() + self.seconds
            x = image.transpose(2, 0, 1)[None].astype(np.float32) / 255
            out = like_npu(session.run(None, {session.get_inputs()[0].name: x})[0][0], image.shape[1])
            late = time.perf_counter() - until
            if late < 0:
                time.sleep(-late)
        return out, late


class Handler(socketserver.StreamRequestHandler):
    disable_nagle_algorithm = True

    def handle(self):
        npu = self.server.npu
        header = self.rfile.read(4)
        if len(header) < 4:
            return
        size, = struct.unpack("<I", header)
        opened = npu.open(self.rfile.read(size)) if size <= MAX_MODEL else None
        if opened is None:
            print("npu: a .rknn without its .onnx was refused", flush=True)
            self.wfile.write(struct.pack("<i", -6))        # RKNN_ERR_MODEL_INVALID
            return
        name, session = opened
        _, channels, height, width = session.get_inputs()[0].shape
        _, rows, columns = session.get_outputs()[0].shape
        self.wfile.write(struct.pack("<i5I", 0, height, width, channels, rows, columns))
        print("npu: %s loaded, %dx%d" % (name, width, height), flush=True)
        slow = 0
        while True:
            data = self.rfile.read(height * width * channels)
            if len(data) < height * width * channels:
                break
            out, late = npu.run(session, np.frombuffer(data, np.uint8).reshape(height, width, channels))
            slow += late > 0.005
            if late > 0.005 and slow in (1, 100):
                print("npu: %s took %.0f ms longer than on the chip" % (name, late * 1000), flush=True)
            self.wfile.write(out.tobytes())
        print("npu: %s closed" % name, flush=True)


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", type=pathlib.Path)
    parser.add_argument("--port", type=int, default=7950)
    parser.add_argument("--ms", type=float, default=22.0)
    parser.add_argument("--units", default="CPUAndNeuralEngine", choices=("CPUAndGPU", "CPUAndNeuralEngine"),
                        help="what computes on a Mac")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    server = Server(("127.0.0.1", args.port), Handler)
    server.npu = Npu(args.models, args.ms, args.units, args.threads)
    print("npu: %d networks" % len(server.npu.pairs), flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
