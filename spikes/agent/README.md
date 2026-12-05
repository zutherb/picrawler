# Spike M-A1b: voice and agent measured on the real Pi

Goal: replace the borrowed numbers in `docs/target-architecture.md`
(section 8a, milestone M-A1) with measurements on our robot: Gemma 4 E2B
speed and memory, tool-call accuracy with our seven tools, whisper "base"
vs "small" for German, CPU contention with vision, the effect of
`Nice=10` / `CPUQuota=300%`, and the end-to-end latency.

**The robot does not move during these tests.** `bench_agent.py` uses the
real tools, system prompt and model, but a `FakeWorld`: every movement
"succeeds" instantly and is only recorded.

## Setup (2026-12-05)

- Pi 5 8 GB, Debian 13, all robot services running (vision streaming at
  15 fps with the Coral), `gemma-4-E2B-it.litertlm` from the agent's
  directory, `litert-lm-api` 0.20.1, `ai-edge-litert` 2.4.1
- Run as the service user `crawler` in a scope with the unit's limits:
  `sudo systemd-run --scope -p CPUQuota=300% --nice=10 --uid=crawler --gid=crawler …`
- **No active cooling.** The Pi has no fan (`/sys/class/thermal` has no
  cooling device), sat at 85-87 °C before the tests and reached **92 °C**
  during them, with throttling flags set (`get_throttled=0xe0006`). All
  numbers below are throttled numbers.

## Results

### Gemma 4 E2B: speed and memory

20 German commands, fresh conversation per request (as `LiteRtBrain` does):

| | measured | documented (benchmark) |
|---|---|---|
| wall time per request | median **21 s** (16-30 s) | – |
| time to first token | median **14 s** (10-15 s) | – |
| prefill | ~**38 tok/s** for the ~560-token prompt | 99 tok/s |
| decode | median **3.9 tok/s** (3.7-5.5) | 9 tok/s |
| peak RSS | **1.5 GB** | 1.4 GB |
| engine load with XNNPACK cache | 0.6 s | – |

- The first token takes so long because every request processes system
  prompt, the seven tool schemas and the robot state again: about 560
  tokens (the one request without a tool call, "Wie heißt du?", shows
  563 tokens at 38.5 tok/s = 14.6 s). The reply itself is short.
- Time to first token rose from 10.4 s to 14.9 s over the 7 minutes of
  the run while the temperature climbed to 92 °C: heat, not load.
- `get_benchmark_info()` only reports the *last* prefill/decode of a
  conversation (after a tool call that is the short tool result), so the
  per-request tok/s in the raw data are low-token rounds; use the wall time
  and time to first token.

### Tool calls

| | |
|---|---|
| requests that need a tool | **15 of 17** correct |
| requests that need no tool | **1 of 3** correct |
| overall hit / exact (no extra calls) | 80 % / 75 % |

Failures and oddities (raw data: `results/gemma-unit.json`):

- "Schau nach oben" / "Schau nach links" call the **`look` tool** (with an
  invented argument) instead of `do_action("look up")`. The action names
  `look left/right/up/down` clash with the tool name `look`; renaming
  either (e.g. actions `glance …` or tool `describe_view`) should fix it.
- "Such die Katze" found the cat and then **walked 3 steps forward
  unasked**. In real use the arbiter and the 20 cm interlock still apply,
  but the model adds movement nobody asked for.
- Without a number, `walk`/`turn` get 3 steps (not 1).
- "Erzähl mir einen kurzen Witz" called `do_action("look left")`; "Wie spät
  ist es?" called `look` (harmless, it then said it cannot see the time).

### CPU contention and the unit limits

First four commands, same model, one after the other (the Pi was hot
throughout, so ±10 % is noise):

| scenario | wall per request | time to first token | decode |
|---|---|---|---|
| unit limits (Nice 10, CPUQuota 300 %), vision on | 15.7-18.4 s | 10.4-12.2 s | 4.8-5.5 tok/s |
| no limits, vision on | 17.2-21.3 s | 11.2-14.2 s | 3.8-4.0 tok/s |
| no limits, vision stopped | 16.4-18.2 s | 10.8-12.2 s | 4.7-5.4 tok/s |

- **Vision does not suffer from the model:** the stream stayed at
  15.0 fps (15.1 idle); the vision process used 34 % of one core while
  Gemma ran (21 % idle).
- **The model barely suffers from vision** (at most ~10 %, within the
  thermal noise), and the CPU quota of 300 % costs nothing measurable.
- The dominant factor is temperature.

### Piper (text to speech)

| reply | synthesis | audio length |
|---|---|---|
| "Okay." | 0.9 s | 0.9 s |
| one sentence (6 words) | 1.6 s | 2.5 s |
| long sentence (14 words) | 2.4 s | 4.7 s |

### End-to-end latency (estimate from the parts)

end of speech (VAD `end_ms` 0.7 s) + whisper + Gemma (median 21 s) +
Piper (1-2.5 s) = **about 23-25 s plus whisper** from the end of a command
to the start of the spoken reply. The Gemma prompt is the bulk of it.
Not measured as one chain: injecting a real request would make the real
agent move the robot.

### Not finished

- **whisper base vs small:** the first run sent WAVs piped from ffmpeg
  without a length in the header, so whisper got zero samples (fixed in
  `bench_asr.py`). The second run stopped when the robot became
  unreachable (16:20, during the whisper "small" run, at ~86 °C). Re-run
  with the command below.
- **Prefix reuse:** `bench_agent.py --reuse-prefix` clones one prepared
  conversation per request instead of re-processing the ~560-token
  prompt. If LiteRT-LM keeps the processed prompt in the clone, the time
  to first token should drop from ~14 s to a few seconds. Not run yet.

## Re-run

On the robot, from a copy of this directory in `~/agent-spike` (the home
directory must be readable for `crawler`):

```bash
LIMITS="sudo systemd-run --quiet --scope -p CPUQuota=300% --nice=10 --uid=crawler --gid=crawler"
PY="env PICRAWLER_SRC=/opt/picrawler/src /opt/picrawler/venv/bin/python"
VPID=$(systemctl show -p MainPID --value picrawler-vision)

# Gemma: all 20 commands, then the prefix-reuse variant
$LIMITS $PY ~/agent-spike/bench_agent.py --vision-pid $VPID --label "unit limits" > results/gemma-unit.json
$LIMITS $PY ~/agent-spike/bench_agent.py --vision-pid $VPID --reuse-prefix --label "reuse prefix" > results/gemma-prefix.json

# whisper: a second server with the small model next to the running base server
curl -fL -o models/ggml-small.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin
sudo -u crawler nice -n 10 /opt/picrawler/whisper.cpp/build/bin/whisper-server \
  -m ~/agent-spike/models/ggml-small.bin -l de -t 3 --host 127.0.0.1 --port 8092 &
sudo -u crawler $PY ~/agent-spike/bench_asr.py --noise-db 30 --noise-db 20 \
  --server base=http://127.0.0.1:8082/inference --server small=http://127.0.0.1:8092/inference > results/asr.jsonl
```

Fit a fan first (official Active Cooler or a case fan): without it every
number here is limited by heat, not by the software.
