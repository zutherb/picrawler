"""First check of a Hailo-10H on the robot: does every vision model load, how fast is it?

    sudo systemctl stop picrawler-vision
    cd /opt/picrawler/src && /opt/picrawler/venv/bin/python -m spikes.hailo.check /var/lib/picrawler/vision/models/*.hef

Runs each model alone, then all in turn (as the vision service does), on
noise. It proves driver, runtime and throughput, not detection quality.
"""
import statistics
import sys
import time

import numpy as np

from services.vision.hailo import HefModel

RUNS = 100


def main():
    rng = np.random.default_rng(0)
    models = {path.rsplit("/", 1)[-1]: HefModel(path) for path in sys.argv[1:]}
    if not models:
        raise SystemExit(__doc__)
    frames = {name: rng.integers(0, 256, m.input_shape, dtype=np.uint8) for name, m in models.items()}

    def timed(name):
        started = time.perf_counter()
        models[name].run(frames[name])
        return (time.perf_counter() - started) * 1000

    for name in models:
        timed(name)                  # the first run includes loading
        ms = [timed(name) for _ in range(RUNS)]
        print("%-22s median %6.1f ms  p95 %6.1f ms" % (name, statistics.median(ms), sorted(ms)[int(RUNS * 0.95)]))
    rounds = [sum(timed(name) for name in models) for _ in range(RUNS)]
    print("%-22s median %6.1f ms per round" % ("all in turn", statistics.median(rounds)))


if __name__ == "__main__":
    main()
