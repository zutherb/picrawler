#!/bin/sh
# One openWakeWord "Roboter" run on the Strix, CPU only (no GPU devices in
# the container, so the shared GPU stays free), started at 22:00.
#
#   ~/picrawler-wake/repo/spikes/wakeword/strix_night.sh            # waits for 22:00
#   NOW=1 ~/picrawler-wake/repo/spikes/wakeword/strix_night.sh      # start right away
#
# Layout: ~/picrawler-wake/{repo (spikes/wakeword only), data (dl.sh), work}.
# Steps: build image, Piper clips, AudioSet/MLS, features, training.
# Log: ~/picrawler-wake/work/night.log, model: work/roboter.onnx.
set -e
W=$HOME/picrawler-wake
S=/w/repo/spikes/wakeword
mkdir -p "$W/work"
exec >> "$W/work/night.log" 2>&1
if [ -z "$NOW" ]; then
  now=$(date +%s); start=$(date -d "22:00" +%s)
  [ "$now" -lt "$start" ] && { echo "== $(date -Is) waiting until 22:00"; sleep $((start - now)); }
fi
echo "== $(date -Is) build"
docker build -q -t picrawler-wake "$W/repo/spikes/wakeword"
D="docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $W:/w -w $S --cpus 20 --shm-size 8g -e OMP_NUM_THREADS=1 picrawler-wake python3 -u"
grep -q DONE "$W/data/dl.log" || { echo "downloads not finished"; exit 1; }
echo "== $(date -Is) clips"
$D gen_clips.py --voices /w/data/voices --out /w/work/roboter --workers 20
# real takes (real_clips.py on the Mac, rsynced to data/real): only into the train sets
if [ -d "$W/data/real" ]; then
  echo "== $(date -Is) real takes"
  for d in positive_train negative_train; do
    find "$W/data/real/$d" -name "*.wav" -exec cp -n -t "$W/work/roboter/$d" {} +
  done
fi
echo "== $(date -Is) background and MLS"
[ -d "$W/data/bg/audioset" ] || $D prep_data.py --data /w/data --out /w/work/roboter
echo "== $(date -Is) features"
# train.py skips features whose .npy exists: drop the half-written ones of a failed run
if [ ! -e "$W/work/roboter/features.ok" ]; then
  rm -f "$W"/work/roboter/*_features_*.npy
  $D -m openwakeword.train --training_config roboter.yaml --augment_clips || { echo "== $(date -Is) FAILED features"; exit 1; }
  touch "$W/work/roboter/features.ok"
fi
echo "== $(date -Is) train"
# the last step converts to tflite (needs TensorFlow) and fails; the .onnx is written before
$D -m openwakeword.train --training_config roboter.yaml --train_model || true
ls -la "$W/work/roboter.onnx" || { echo "== $(date -Is) FAILED no model"; exit 1; }
echo "== $(date -Is) done"
