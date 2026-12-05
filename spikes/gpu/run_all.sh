#!/usr/bin/env bash
# Spike M-V1: the benchmark matrix. Appends JSON lines to results/<host>-<date>.jsonl.
#   ./run_all.sh            # needs ai-edge-litert in $PYTHON (default python3)
set -eu
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
OUT="results/$(hostname)-$(date +%Y%m%d-%H%M).jsonl"
mkdir -p models results

base=https://storage.googleapis.com/mediapipe-models
coral=https://github.com/google-coral/test_data/raw/master
fetch() { [ -s "models/$(basename "$1")" ] || curl -fsSL -o "models/$(basename "$1")" "$1"; }
fetch $base/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite
fetch $base/image_segmenter/deeplab_v3/float32/latest/deeplab_v3.tflite
fetch $base/object_detector/efficientdet_lite0/float32/latest/efficientdet_lite0.tflite
fetch $coral/ssd_mobilenet_v2_face_quant_postprocess.tflite

run() { echo "bench $*" >&2; "$PY" bench.py "$@" 2>/dev/null | tee -a "$OUT"; }

./check_env.sh > "${OUT%.jsonl}-env.txt" 2>&1 || true

# 1. latency and CPU cost, idle CPU and with 3 busy cores (stands in for Gemma/whisper)
for m in blaze_face_short_range ssd_mobilenet_v2_face_quant_postprocess deeplab_v3 efficientdet_lite0; do
    for load in 0 3; do
        run --model "models/$m.tflite" --accel cpu --threads 4 --load "$load"
        run --model "models/$m.tflite" --accel gpu+cpu --load "$load"
    done
done

# 2. GPU variants: GPU only (does the whole graph fit?), wait hint, fp32
for m in blaze_face_short_range deeplab_v3; do
    run --model "models/$m.tflite" --accel gpu
    run --model "models/$m.tflite" --accel gpu+cpu --wait-hint
    run --model "models/$m.tflite" --accel gpu+cpu --enforce-f32
done

# 3. sustained load with SoC power (20 s each); CPU with 1 thread is the fair "light" comparison
run --model models/deeplab_v3.tflite --accel cpu --threads 4 --duration 20 --power
run --model models/deeplab_v3.tflite --accel cpu --threads 1 --duration 20 --power
run --model models/deeplab_v3.tflite --accel gpu+cpu --duration 20 --power

echo "results: $OUT" >&2
