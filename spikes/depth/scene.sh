#!/usr/bin/env bash
# On the Pi: measure one scene for the depth spike.
#
#   sudo /opt/picrawler/src/spikes/depth/scene.sh wall-50 50
#
# Put the crawler in front of the scene first and measure the distance to
# what is straight ahead with a tape (second argument, cm; leave it out if
# there is nothing to measure). Takes 3 frames from the running vision
# service, stops it (the Edge TPU serves one process), times the Edge TPU
# model and both CPU models, starts vision again. Results:
# /var/lib/picrawler/depth/results/<scene>/ (results.jsonl + PNGs).
set -euo pipefail
scene=${1:?usage: scene.sh <name> [truth_cm]}
truth=${2:-}
src=$(cd "$(dirname "$0")/../.." && pwd)
base=${PICRAWLER_DEPTH_DIR:-/var/lib/picrawler/depth}
user=${PICRAWLER_USER:-picrawler}
py=${PICRAWLER_PYTHON:-/opt/picrawler/venv/bin/python}
out=$base/results/$scene
[ "$(id -u)" = 0 ] || { echo "run with sudo (stops and starts picrawler-vision)" >&2; exit 1; }

# as the service user, with the TPU group, like picrawler-vision itself
run() {
  systemd-run --quiet --wait --pipe --collect -p User="$user" -p SupplementaryGroups="video apex" \
    -p WorkingDirectory="$src" "$py" -m spikes.depth.bench_depth "$@"
}

install -d -o "$user" -g "$user" "$out"
systemctl is-active --quiet picrawler-vision || { echo "picrawler-vision is not running" >&2; exit 1; }
run --capture 3 --out "$out"

trap 'systemctl start picrawler-vision' EXIT
systemctl stop picrawler-vision
args=(--images "$out"/frame-*.jpg --out "$out")
[ -n "$truth" ] && args+=(--truth-cm "$truth")
: > "$out/results.jsonl"
tpu=$base/midas_v2_1_small_quant_hpc0_edgetpu.tflite
if [ -f "$tpu" ]; then
  run --tpu --model "$tpu" "${args[@]}" | tee -a "$out/results.jsonl"
else
  echo "no $tpu (run spikes/depth/prepare.sh on the Mac, then ansible): TPU skipped" >&2
fi
run --model "$base/midas_v2_1_small_quant.tflite" --model "$base/midas_small_256_fp16.tflite" "${args[@]}" \
  | tee -a "$out/results.jsonl"
echo "done: $out"
