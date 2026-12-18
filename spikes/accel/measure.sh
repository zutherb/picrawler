#!/bin/bash
# ./measure.sh coral|hailo TAG: measure one card twice -> CARD-TAG-1.json, -2.json.
# Run in the bench folder (README.md). Stops the vision service meanwhile if it runs.
set -u
card=${1:?coral or hailo}; tag=${2:?a name for this setup, e.g. seeed}
cd "$(dirname "$(readlink -f "$0")")/src" || exit 1
if systemctl is-active -q picrawler-vision; then
    trap 'sudo systemctl start picrawler-vision' EXIT
    sudo systemctl stop picrawler-vision
fi
for i in 1 2; do
    # root: /dev/apex_0 belongs to the group apex
    sudo timeout 600 ../venv/bin/python -B -m spikes.accel.bench run --card "$card" --models ../models \
        --frames ../frames --out "../$card-$tag-$i.json" </dev/null || exit 1
    sudo chown "$USER": "../$card-$tag-$i.json"
done
sync
