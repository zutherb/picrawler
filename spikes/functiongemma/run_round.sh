#!/usr/bin/env bash
# One training round of the FunctionGemma command model, start to finish:
# venvs, base model, data, training, evaluation, conversion to .litertlm.
# Written for a Linux box (AMD Strix Halo, 128 GB) but works on a Mac too.
# See HANDOVER.md for what to expect and what to report.
#
#   ./run_round.sh round3            # outputs in work/round3/
#   STEPS=400 BATCH=16 ACCUM=1 ./run_round.sh round3
#   LANGUAGE=en N=9000 ./run_round.sh en1   # English model (gen_data_en.py, fresh_cases_en.py)
#   INFO=0 ...                               # without calculate/current_time/weather (de-round5c, en-round1)
set -euo pipefail
cd "$(dirname "$0")"

ROUND=${1:?usage: run_round.sh <name>}
OUT=work/$ROUND
STEPS=${STEPS:-300}
BATCH=${BATCH:-16}
ACCUM=${ACCUM:-1}
N=${N:-7000}
LANGUAGE=${LANGUAGE:-de}
# information tools (calculate, current_time, weather): 1 from de-round6 / en-round2 on
INFO=${INFO:-1}
if [ "$INFO" = 1 ]; then TOOLS_ARGS=--info; GEN_ARGS=; EVAL_ARGS=--info; else TOOLS_ARGS=; GEN_ARGS=--no-info; EVAL_ARGS=; fi
# speech transcripts mixed in (asr_noise.py): whisper and Vosk
ASR=${ASR:-data/asr_heard.jsonl}
# convert.py options; round 5 (mission tools, ~850-token prompt) needs
# CONVERT_ARGS="--prefill 32 128 1024 --kv 1536"
CONVERT_ARGS=${CONVERT_ARGS:-}
# PyTorch wheel index: ROCm for AMD GPUs; set TORCH_INDEX=cpu to train on the CPU
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/rocm6.4}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== $(date +%Y-%m-%dT%H:%M:%S%z) round $ROUND, steps $STEPS, batch $BATCH x $ACCUM"

command -v uv >/dev/null || { echo "install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }

if [ ! -x .venv-train/bin/python ]; then
  uv venv --python 3.12 --python-preference only-managed .venv-train
  if [ "$(uname)" = Darwin ] || [ "$TORCH_INDEX" = cpu ]; then
    VIRTUAL_ENV=.venv-train uv pip install torch
  else
    VIRTUAL_ENV=.venv-train uv pip install torch --index-url "$TORCH_INDEX"
  fi
  VIRTUAL_ENV=.venv-train uv pip install "transformers==4.57.1" accelerate sentencepiece protobuf huggingface_hub
fi
.venv-train/bin/python -c "import torch; print('torch', torch.__version__, 'gpu:', torch.cuda.is_available() and torch.cuda.get_device_name(0))"

if [ ! -x .venv-convert/bin/python ]; then
  uv venv --python 3.12 --python-preference only-managed .venv-convert
  VIRTUAL_ENV=.venv-convert uv pip install litert-torch "jax==0.11.2" "jaxlib==0.11.2" "litert-lm-builder==0.18.1" \
    "transformers==4.57.1" sentencepiece protobuf
  # litert-torch imports tensorflow only for the TFLite schema; a stub avoids
  # installing tensorflow (two LLVMs crash on macOS, see README)
  SP=$(.venv-convert/bin/python -c "import site; print(site.getsitepackages()[0])")
  if ! .venv-convert/bin/python -c "import tensorflow.lite.python.schema_py_generated" 2>/dev/null; then
    mkdir -p "$SP/tensorflow/lite/python"
    touch "$SP/tensorflow/__init__.py" "$SP/tensorflow/lite/__init__.py" "$SP/tensorflow/lite/python/__init__.py"
    echo 'from ai_edge_litert.schema_py_generated import *' > "$SP/tensorflow/lite/python/schema_py_generated.py"
  fi
fi

[ -f work/base/model.safetensors ] || .venv-train/bin/python -c \
  "from huggingface_hub import snapshot_download; snapshot_download('unsloth/functiongemma-270m-it', local_dir='work/base')"

.venv-train/bin/python make_tools.py $TOOLS_ARGS
if [ "$LANGUAGE" = en ]; then
  .venv-train/bin/python gen_data_en.py --n "$N" --out "$OUT/data.jsonl" $GEN_ARGS
  .venv-train/bin/python fresh_cases_en.py "$OUT/data.jsonl"
else
  .venv-train/bin/python gen_data.py --n "$N" --llm data/llm_phrases.jsonl --asr $ASR --out "$OUT/data.jsonl" $GEN_ARGS
  .venv-train/bin/python fresh_cases.py "$OUT/data.jsonl"
fi

.venv-train/bin/python -u train.py --data "$OUT/data.jsonl" --out "$OUT/model" --epochs 1 --max-steps "$STEPS" \
  --batch "$BATCH" --accum "$ACCUM" --eval-every 50
.venv-train/bin/python evaluate.py --model "$OUT/model" --held-out 200 --lang "$LANGUAGE" $EVAL_ARGS > "$OUT/eval.json"

.venv-convert/bin/python convert.py --model "$OUT/model" --out "$OUT/litertlm" $CONVERT_ARGS
sha256sum "$OUT"/litertlm/*.litertlm 2>/dev/null || shasum -a 256 "$OUT"/litertlm/*.litertlm

mkdir -p "results/$ROUND"
cp "$OUT/eval.json" "results/$ROUND/eval.json"
cp "$OUT/model/log_history.json" "results/$ROUND/train-history.json"
cp "$OUT/run.log" "results/$ROUND/run.log"
echo "== $(date +%Y-%m-%dT%H:%M:%S%z) done. Model: $OUT/litertlm/, results: results/$ROUND/"
