#!/usr/bin/env python3
"""Spike M-V1: time a .tflite model on the CPU or the GPU (LiteRT, Vulkan).

Uses LiteRT's CompiledModel API. On the Pi 5 the GPU path is the WebGPU
accelerator (libLiteRtWebGpuAccelerator.so, shipped in the aarch64 wheel of
ai-edge-litert) on top of Mesa's Vulkan driver for the VideoCore VII.

Besides latency it measures what the question behind the spike is about:
how much CPU time one inference costs this process (does the GPU free the
CPU?), how latency holds up while the CPU is busy (--load), and, on the
Pi 5, the SoC power from the PMIC (--power).

Prints one JSON line per run, so results can be collected with `tee -a`.
"""
import argparse
import importlib.metadata
import json
import multiprocessing
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time

ACCELS = ("cpu", "gpu", "gpu+cpu")
NOISE = re.compile(r"Attempting to load|RegisterAccelerator|DestroyAccelerator")
LOG_KEYWORDS = re.compile(r"gpu|webgpu|vulkan|metal|opencl|adapter|delegate|fallback|unsupported|required", re.I)


# --- power (Pi 5 PMIC) -------------------------------------------------------

def parse_pmic(text):
    """Watts summed over all rails of `vcgencmd pmic_read_adc` output.

    Lines look like `VDD_CORE_A current(7)=2.03200000A` and
    `VDD_CORE_V volt(15)=0.87420000V`; rails are paired by the name without
    the _A/_V suffix. Returns None if no rail has both values. This is the
    SoC side (CPU, GPU, RAM, IO), not what the battery delivers.
    """
    amps, volts = {}, {}
    for m in re.finditer(r"^\s*(\S+)_([AV])\s+\w+\(\d+\)=([\d.]+)[AV]\s*$", text, re.M):
        (amps if m.group(2) == "A" else volts)[m.group(1)] = float(m.group(3))
    rails = set(amps) & set(volts)
    if not rails:
        return None
    return sum(amps[r] * volts[r] for r in rails)


def read_power():
    try:
        out = subprocess.run(["vcgencmd", "pmic_read_adc"], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_pmic(out)


class PowerSampler(threading.Thread):
    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval, self.samples = interval, []
        self._stop = threading.Event()

    def run(self):
        while not self._stop.is_set():
            w = read_power()
            if w is not None:
                self.samples.append(w)
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        self.join()
        return round(statistics.mean(self.samples), 2) if self.samples else None


def idle_power(seconds):
    sampler = PowerSampler()
    sampler.start()
    time.sleep(seconds)
    return sampler.stop()


# --- background CPU load -----------------------------------------------------

def _burn(stop):
    x = 0
    while not stop.is_set():
        for _ in range(10000):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF


def start_load(n):
    stop = multiprocessing.Event()
    procs = [multiprocessing.Process(target=_burn, args=(stop,), daemon=True) for _ in range(n)]
    for p in procs:
        p.start()
    return stop, procs


def stop_load(load):
    stop, procs = load
    stop.set()
    for p in procs:
        p.join(2)
        if p.is_alive():
            p.terminate()


# --- model -------------------------------------------------------------------

def capture_stderr(fn):
    """Run fn() and return (result, native stderr text). LiteRT logs which
    accelerator it loaded on fd 2, which is the only way to see whether the
    GPU really took the graph."""
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            result = fn()
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
        tmp.seek(0)
        return result, tmp.read().decode(errors="replace")


def load_model(path, accel, threads, enforce_f32, wait_hint):
    from ai_edge_litert.compiled_model import CompiledModel
    from ai_edge_litert.cpu_options import CpuOptions
    from ai_edge_litert.gpu_options import GpuOptions
    from ai_edge_litert.hardware_accelerator import HardwareAccelerator as HA
    from ai_edge_litert.options import Options

    flags = {"cpu": HA.CPU, "gpu": HA.GPU, "gpu+cpu": HA.GPU | HA.CPU}[accel]
    options = Options(hardware_accelerators=flags,
                      cpu_options=CpuOptions(num_threads=threads),
                      gpu_options=GpuOptions(enforce_f32=enforce_f32, hint_waiting_for_completion=wait_hint))
    return CompiledModel.from_file(path, options=options)


def random_fill(buffer, detail):
    import numpy as np

    shape, dtype = detail["shape"], np.dtype(detail["dtype"])
    if dtype == np.uint8:
        data = np.random.randint(0, 256, size=shape, dtype=np.uint8)
    elif dtype == np.int8:
        data = np.random.randint(-128, 128, size=shape, dtype=np.int8)
    else:
        data = np.random.random_sample(shape).astype(dtype)
    buffer.write(data)


def bench(model, runs, warmup, duration):
    import numpy as np

    key = list(model.get_signature_list())[0]
    details = list(model.get_input_tensor_details(key).values())
    inputs, outputs = model.create_input_buffers(0), model.create_output_buffers(0)
    for buf, detail in zip(inputs, details):
        random_fill(buf, detail)
    out_details = list(model.get_output_tensor_details(key).values())

    def run():
        # The GPU path returns before the GPU is done; reading the outputs
        # waits for the result, as a real caller would.
        model.run_by_index(0, inputs, outputs)
        for buf, d in zip(outputs, out_details):
            buf.read(int(np.prod(d["shape"])), np.dtype(d["dtype"]))

    # The first run compiles shaders / uploads weights and is much slower.
    start = time.perf_counter()
    run()
    first_ms = (time.perf_counter() - start) * 1000
    for _ in range(warmup):
        run()

    times = []
    cpu0, wall0 = time.process_time(), time.perf_counter()
    while len(times) < runs or (duration and time.perf_counter() - wall0 < duration):
        start = time.perf_counter()
        run()
        times.append((time.perf_counter() - start) * 1000)
    cpu_s, wall_s = time.process_time() - cpu0, time.perf_counter() - wall0
    times.sort()
    return {
        "inputs": [[int(x) for x in d["shape"]] + [str(d["dtype"])] for d in details],
        "first_ms": round(first_ms, 2),
        "median_ms": round(statistics.median(times), 2),
        "p95_ms": round(times[max(0, int(len(times) * 0.95) - 1)], 2),
        "fps": round(len(times) / wall_s, 1),
        # process CPU time per inference (all threads, incl. driver threads)
        "cpu_ms_per_inference": round(cpu_s * 1000 / len(times), 2),
        "cpu_cores_busy": round(cpu_s / wall_s, 2),
        "runs": len(times),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="path to a .tflite model")
    parser.add_argument("--accel", choices=ACCELS, default="gpu+cpu",
                        help="gpu: GPU only (fails on unsupported ops); gpu+cpu: GPU with CPU fallback")
    parser.add_argument("--threads", type=int, default=4, help="CPU threads (XNNPACK); 0 = LiteRT decides")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--duration", type=float, default=0, help="run at least this many seconds (for --power)")
    parser.add_argument("--load", type=int, default=0, help="busy-loop processes on the CPU while measuring")
    parser.add_argument("--power", action="store_true", help="sample SoC power (vcgencmd pmic_read_adc, Pi 5)")
    parser.add_argument("--enforce-f32", action="store_true", help="GPU: compute in fp32 instead of fp16")
    parser.add_argument("--wait-hint", action="store_true",
                        help="GPU: hint_waiting_for_completion (may wait for the GPU without spinning the CPU)")
    parser.add_argument("--log", action="store_true", help="print the full LiteRT log to stderr")
    args = parser.parse_args()

    result = {
        "model": os.path.basename(args.model),
        "accel": args.accel,
        "threads": args.threads,
        "load": args.load,
        "enforce_f32": args.enforce_f32,
        "wait_hint": args.wait_hint,
        "litert": importlib.metadata.version("ai-edge-litert"),
        "python": platform.python_version(),
        "machine": platform.machine(),
    }
    start = time.perf_counter()
    try:
        model, log = capture_stderr(lambda: load_model(args.model, args.accel, args.threads, args.enforce_f32, args.wait_hint))
    except Exception as e:  # report the failure: that is the point of the spike
        result["error"] = "%s: %s" % (type(e).__name__, e)
        print(json.dumps(result))
        return 1
    result["create_ms"] = round((time.perf_counter() - start) * 1000, 1)
    result["fully_accelerated"] = model.is_fully_accelerated()

    power_idle = idle_power(3) if args.power else None
    load = start_load(args.load) if args.load else None
    sampler = PowerSampler() if args.power else None
    try:
        if sampler:
            sampler.start()
        stats, run_log = capture_stderr(lambda: bench(model, args.runs, args.warmup, args.duration))
    finally:
        power = sampler.stop() if sampler else None
        if load:
            stop_load(load)
    log += run_log
    result.update(stats)
    if args.power:
        result.update(power_idle_w=power_idle, power_w=power,
                      power_delta_w=round(power - power_idle, 2) if None not in (power, power_idle) else None)
    # Dawn (WebGPU) silently falls back to Mesa's llvmpipe, a Vulkan driver
    # that runs on the CPU, when it rejects the real GPU. Make that visible.
    m = re.search(r"Selected adapter: ([^,]+).*adapterType=([^\n]+)", log)
    if m and args.accel != "cpu":
        result["gpu_adapter"] = m.group(1).strip()
        result["gpu_is_software"] = "software" in m.group(2).lower() or "llvmpipe" in m.group(1).lower()
    elif args.accel != "cpu" and "Initializing Metal" in log:
        result["gpu_adapter"], result["gpu_is_software"] = "Metal", False
    result["accel_log"] = sorted({line.strip()[:160] for line in log.splitlines() if LOG_KEYWORDS.search(line) and not NOISE.search(line)})
    if args.log:
        sys.stderr.write(log)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
