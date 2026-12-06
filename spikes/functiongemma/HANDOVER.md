# Handover: training round 3 on another machine

For whoever runs the next training round (a person or an agent such as
Hermes) on a Linux box, e.g. the AMD Strix Halo with 128 GB. Everything
needed is in this folder; nothing has to be fetched from the Mac or the Pi.

## Goal

Fine-tune FunctionGemma 270M so that it maps freely worded German commands
to the robot's seven tools, convert it to an int8 `.litertlm`, and report
the scores. Round 2 learned the phrasings it saw but barely generalized
(README, "Round 1b"); round 3 adds two new data sources in `data/`:

- `data/llm_phrases.jsonl`: ~1900 commands written by a fresh Claude
  session (`gen_llm.py`), ten speaking styles;
- `data/asr_heard.jsonl`: 495 training commands spoken by the robot's
  Piper voice and transcribed by whisper on the Pi (`asr_noise.py`), so the
  model sees whisper's errors ("kred ich nach rechts").

## Run

```bash
git clone git@github.com:zutherb/picrawler.git && cd picrawler/spikes/functiongemma
./run_round.sh round3                       # defaults: 300 steps, batch 16
# with 128 GB there is room for more:
STEPS=600 BATCH=32 ACCUM=1 ./run_round.sh round3-long
```

`run_round.sh` creates two virtualenvs with `uv` (install it first), downloads
the base model `unsloth/functiongemma-270m-it` (ungated, ~540 MB), generates
the data, trains, evaluates, converts, and copies the small result files to
`results/<round>/`.

- **GPU**: the script installs PyTorch from the ROCm wheel index
  (`TORCH_INDEX`, default rocm6.4). It prints `gpu: <name>` or `gpu: False`.
  Strix Halo (gfx1151) needs a recent ROCm; if PyTorch does not see the GPU,
  `TORCH_INDEX=cpu ./run_round.sh round3` trains on the CPU (slower, works).
  Delete `.venv-train` before switching.
- **Time**: on an M3 one step of 16 examples took ~15 s (300 steps ≈ 75 min).
- **Memory**: the training loop computes logits only for the completion
  tokens; batch 16 needs a few GB. Shapes are padded to multiples of 32.
- **Conversion pins** (do not upgrade): `jax==0.11.2`, `litert-lm-builder==0.18.1`,
  `transformers==4.57.1`. The script adds a `tensorflow` stub; see README
  "Conversion pitfalls" if `convert.py` fails.

## What to check

1. `fresh_cases.py` prints the overlap of the test sets with the data: it
   must be `[]` for FRESH2. If not, stop: the test would be meaningless.
2. The train log (`results/<round>/run.log`) shows `eval_loss` falling
   (round 2: 3.13 -> 0.056 after 240 steps).
3. `results/<round>/eval.json` (also printed to the log): per set
   `tool_cases_hit`. **FRESH2 is the number that counts** (never used to
   shape the data). Reference, round 2 on the Mac in fp32: see
   `results/round2-mac/eval.json`; on the Pi in int8 it was bench 17/17,
   FRESH 44/47, FRESH2 20/31.

## Report back

- Commit `results/<round>/` (small JSON and logs) on a branch and push it,
  or send the files.
- The model `work/<round>/litertlm/picrawler-functiongemma_q8_ekv1024.litertlm`
  (~276 MB) is too big for git. Either leave it on the machine and say
  where it is (with its sha256 from the log), or attach it to a GitHub
  release: `gh release create fg-round3 <file> --prerelease`.
- On the robot it is measured with `bench_brain.py` (README, "Re-run");
  that needs the Pi and is done separately.

## Do not

- Do not edit `fresh_cases.py` or add its sentences to the data.
- Do not change the prompt (`gen_data.PROMPT`) or the tool declarations
  (`fg_tools.py`): the robot's agent (`services/agent/functiongemma.py`)
  sends exactly these, and a model trained on others will not work there.
