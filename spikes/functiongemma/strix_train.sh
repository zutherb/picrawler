#!/bin/sh
# Train and evaluate one round on an AMD Strix Halo (Radeon 8060S, gfx1151)
# in a throwaway ROCm PyTorch container; no sudo, nothing installed on the
# host. Data, tools.json and the conversion to .litertlm stay on the Mac
# (run_round.sh's steps), only the GPU work runs here.
#
# Layout on the Strix: ~/picrawler-fg/repo is an rsync of the repo
# (spikes/functiongemma, spikes/agent, services, picrawler), with
# spikes/functiongemma/work/{base,<round>/data.jsonl,<tools>.json} and
# transformers 4.57.1 in spikes/functiongemma/pylib (pip install --target).
#
#   ./strix_train.sh de-round6 de tools-info.json --info --max-steps 600 --batch 4 --accum 4 --bf16
#
# Arguments: <round> <lang> <tools.json under work/> "<evaluate.py args>" [train.py args...]
# Runs as the calling user (files stay yours; HOME=/tmp in the container).
# Log: work/<round>/run.log, results: work/<round>/eval.json, model: work/<round>/model.
# IMAGE: any image with a ROCm build of PyTorch for gfx1151 (2.10 + ROCm 7.2 measured:
# 2.05 s per step of 4 x 4 in bf16, 13x the Mac's float32 on MPS; same scores).
set -e
W=$1; L=$2; T=$3; E=$4; shift 4
IMAGE=${IMAGE:-comfyui-rocm:identity}
ROOT=${ROOT:-$HOME/picrawler-fg/repo}
F=/fg/spikes/functiongemma
G="--group-add $(getent group video | cut -d: -f3) --group-add $(getent group render | cut -d: -f3)"
D="docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp --device /dev/kfd --device /dev/dri $G -v $ROOT:/fg -w $F -e PYTHONPATH=$F/pylib -e HF_HUB_OFFLINE=1 --entrypoint python3 $IMAGE"
cd "$ROOT/spikes/functiongemma"
{
  echo "== $(date -Is) train $W tools $T $*"
  $D -u train.py --base work/base --tools "work/$T" --data "work/$W/data.jsonl" --out "work/$W/model" --epochs 1 \
    --eval-every 50 "$@"
  echo "== $(date -Is) evaluate $E"
  $D evaluate.py --model "work/$W/model" --tools "work/$T" --held-out 200 --lang "$L" $E > "work/$W/eval.json"
  # number words as digits first, as the robot's agent does with the information tools
  case " $E " in *" --info "*)
    echo "== $(date -Is) evaluate $E --digits"
    $D evaluate.py --model "work/$W/model" --tools "work/$T" --held-out 0 --lang "$L" $E --digits \
      > "work/$W/eval-digits.json";;
  esac
  echo "== $(date -Is) done"
} > "work/$W/run.log" 2>&1
