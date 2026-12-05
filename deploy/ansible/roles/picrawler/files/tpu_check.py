#!/usr/bin/env python3
"""Run an Edge TPU model once; exit 0 and print the latency when it works.

    tpu_check.py <model_edgetpu.tflite>

Used by Ansible after installing libedgetpu and ai-edge-litert, so that a
version mismatch shows up during provisioning, not as a vision service
without detections.
"""
import sys
import time

import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate


def main(model):
    interpreter = Interpreter(model, experimental_delegates=[load_delegate("libedgetpu.so.1")])
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    interpreter.set_tensor(inp["index"], np.zeros(inp["shape"], dtype=inp["dtype"]))
    interpreter.invoke()                       # first run uploads the model
    start = time.perf_counter()
    interpreter.invoke()
    print("edge tpu ok: %.1f ms" % ((time.perf_counter() - start) * 1000))


if __name__ == "__main__":
    main(sys.argv[1])
