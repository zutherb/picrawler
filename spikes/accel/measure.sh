#!/bin/bash
# ./measure.sh coral|hailo TAG [DATA]: measure one card twice -> CARD-TAG-1.json, -2.json.
# DATA = folder with frames/ (default: this one); its videos are played too if it has a
# truth.json, i.e. comes from public.py -> CARD-TAG-video.json.
# Run in the bench folder (README.md). Stops the vision service meanwhile if it runs.
set -u
card=${1:?coral or hailo}; tag=${2:?a name for this setup, e.g. seeed}
here=$(dirname "$(readlink -f "$0")")
data=$(readlink -f "${3:-$here}")
cd "$here/src" || exit 1
if systemctl is-active -q picrawler-vision; then
    trap 'sudo systemctl start picrawler-vision' EXIT
    sudo systemctl stop picrawler-vision
fi
bench() {   # root: /dev/apex_0 belongs to the group apex
    local out=$1; shift
    sudo timeout 900 ../venv/bin/python -B -m spikes.accel.bench "$@" --card "$card" --models ../models --out "$out" </dev/null || exit 1
    sudo chown "$USER": "$out"
}
for i in 1 2; do
    bench "../$card-$tag-$i.json" run --frames "$data/frames"
done
if [ -f "$data/truth.json" ]; then
    bench "../$card-$tag-video.json" video "$data"/videos/*.mp4
fi
sync
