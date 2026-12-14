#!/bin/sh
# Train model variants on the existing features (work/roboter/*_features_*.npy
# from strix_night.sh), one after the other: layer size x steps. Each run
# writes work/roboter.onnx, copied to work/sweep/roboter-<variant>.onnx.
#   ~/picrawler-wake/repo/spikes/wakeword/sweep.sh 64:50000 128:100000
W=$HOME/picrawler-wake
S=/w/repo/spikes/wakeword
LOG=$W/work/night.log
mkdir -p $W/work/sweep
exec >>"$LOG" 2>&1
[ -e "$W/work/roboter/features.ok" ] || { echo "== $(date -Is) FAILED sweep: no features"; exit 1; }
for v in "$@"; do
  size=${v%%:*}; steps=${v##*:}
  sed -e "s/^layer_size: .*/layer_size: $size/" -e "s/^steps: .*/steps: $steps/" \
    "$W/repo/spikes/wakeword/roboter.yaml" > "$W/repo/spikes/wakeword/sweep.yaml"
  echo "== $(date -Is) sweep l$size s$steps"
  rm -f "$W/work/roboter.onnx"
  docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $W:/w -w $S --cpus 20 --shm-size 8g \
    -e OMP_NUM_THREADS=1 picrawler-wake python3 -u -m openwakeword.train --training_config sweep.yaml --train_model
  if [ -f "$W/work/roboter.onnx" ]; then
    cp "$W/work/roboter.onnx" "$W/work/sweep/roboter-l$size-s$steps.onnx"
    echo "== $(date -Is) sweep done l$size s$steps"
  else
    echo "== $(date -Is) FAILED sweep l$size s$steps"
  fi
done
echo "== $(date -Is) sweep finished"
