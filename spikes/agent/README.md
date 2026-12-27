# Spike M-A1b: voice and agent measured on the real Pi

Goal: replace the borrowed numbers in `docs/target-architecture.md`
(section 8a, milestone M-A1) with measurements on our robot: Gemma 4 E2B
speed and memory, tool-call accuracy with our seven tools, whisper "base"
vs "small" for German, CPU contention with vision, the effect of
`Nice=10` / `CPUQuota=300%`, the KeywordBrain fallback, the real agent
service over MQTT, and the end-to-end latency.

**The robot does not move during these tests.** `bench_agent.py` uses the
real tools, system prompt and model, but a `FakeWorld`: every movement
"succeeds" instantly and is only recorded.

Blog post with these measurements: [LiteRT-LM and Gemma 4 E2B: How a Language Model Runs Offline on a Raspberry Pi](https://bernd-zuther.de/en/blog/2026/12/27/litert-lm-gemma-4-e2b-language-model-raspberry-pi/).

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

## With a fan (2026-12-11)

Same Pi with a PWM fan (`pwmfan`, up to ~7,300 rpm), same scenario (all
services running, vision streaming at 15 fps, unit limits), script
`run_fan.sh`, raw data in `results/fan/` (`thermal.csv`: time, °C,
throttle flags, arm Hz). Over the whole 16-minute run the Pi peaked at
**68 °C** and never throttled (`0x0` in all 335 samples).

| | no fan (12-05) | fan (12-11) |
|---|---|---|
| Gemma 4 E2B, wall time per request (median / max) | 21.2 / 29.5 s | **10.8 / 15.8 s** |
| Gemma 4 E2B, time to first token | 14.3 s | **6.6 s** |
| Gemma 4 E2B, decode | 4.0 tok/s | **6.9 tok/s** |
| Gemma 4 E2B, tool cases / no-tool cases | 15/17, 1/3 | 14/17, 1/3 |
| Gemma 4 E2B, peak temperature | 92 °C | 63 °C |
| vision stream while Gemma runs | 15.0 fps | 14.9 fps |
| whisper base, latency (clean / 30 dB / 20 dB) | 2.6 / 3.0 / 3.4 s | 2.6 / 2.6 / 2.7 s |
| whisper small, latency (clean / 30 dB / 20 dB) | 13.4 / 14.1 / 15.9 s | **9.8 / 9.6 / 9.8 s** |
| Piper, 5 s sentence | 1.7 s | 1.3 s |

- The fan halves Gemma's time: the old numbers were heat, the new ones are
  what the CPU can do. 11 s per command is still far from interactive;
  the fine-tuned FunctionGemma stays the command brain.
- whisper base no longer slows down under noise (longer decoding at
  92 °C); small is ~30 % faster but at ~10 s still too slow for commands.
- Word error rates moved both ways (small clean 16 -> 27 %, small 20 dB
  49 -> 29 %): 10 sentences with random noise, so that is noise in the
  measurement, not the fan. The one-off Gemma miss is sampling.

## Results (no fan)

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

A second run right after a reboot (Pi at 50 °C at the start) was faster:
0.6 s / 1.1 s / 1.7 s for the same three replies (`results/asr.jsonl`,
first line).

### whisper "base" vs "small" (German)

10 commands spoken by Piper's thorsten voice, 16 kHz, with and without
white noise (stands in for servo noise), sent to whisper-server exactly as
`services/sensor_speech/asr.py` does; 3 threads, `nice 10`, all services
running, Pi at 85-90 °C. Word error rate (WER) after normalising case,
numbers and "stop/stopp":

| model | noise | WER | sentences without error | latency median (max) |
|---|---|---|---|---|
| base | none | 24 % | 4/10 | **2.6 s** (2.7) |
| base | -30 dB | 42 % | 3/10 | 3.0 s (3.2) |
| base | -20 dB | 73 % | 0/10 | 3.4 s (3.7) |
| small | none | **16 %** | 6/10 | 13.4 s (14.1) |
| small | -30 dB | **18 %** | 6/10 | 14.1 s (14.7) |
| small | -20 dB | 49 % | 2/10 | 15.9 s (17.3) |

- **small is about 5x slower** (13-16 s vs 2.6-3.4 s) for a third fewer
  errors. With Gemma's 21 s on top that is too slow; keep **base**.
- Latency barely depends on the clip length (1-2.6 s of audio): whisper.cpp
  always runs the encoder on a 30 s window. Shrinking it with
  whisper-server's `--audio-ctx` (e.g. 512-768 for commands under 10 s)
  is the obvious next thing to try for both models.
- Both models mangle the robot's name: "Krabbler" becomes "Krabble"
  (in every clip) and "Roboter" "Robote". A wake word or name matching in
  `KeywordBrain` must accept these forms; an initial prompt
  (`--prompt "Krabbler"`) might also help.
- base already loses whole words without noise ("Was siehst du gerade?" →
  "Was ist gerade?"); with noise at -30 dB it produces nonsense in 3 of 10
  clips. The real microphone next to the servos will be worse than this
  synthetic test, so the error rates are a lower bound.
- During the first attempt of this run (base and small servers both loaded,
  Pi at ~86 °C) the robot became unreachable and had to be power-cycled;
  the journal just stops, no OOM or kernel error. The repeat after the
  reboot ran through.

### Prefix reuse (`--reuse-prefix`)

Same 20 commands, but every request clones one conversation that already
holds system prompt and tool schemas (`results/gemma-prefix.json`, Pi at
85-88 °C):

| | fresh conversation (today) | cloned conversation |
|---|---|---|
| wall time per request, median | 21.2 s | **13.9 s** |
| fastest half of the requests | 16-18 s | **5.4-7.8 s** (time to first token ~2 s) |
| first request | 18 s | 104 s |
| tool commands right | 15/17 | 15/17 |

- The time to first token **alternates** between ~2 s and ~10 s from one
  request to the next: only every second clone seems to reuse the
  processed prefix. Worth a closer look (or a LiteRT-LM issue), since all
  requests at ~2 s would mean ~6-7 s per command.
- Creating the base conversation takes no time (`prefix_s` 0.0): the
  prefix is only processed at the first message, which is why the first
  request is slow. A warm-up request at start would hide it.
- Same tool-call mistakes as before ("schau nach oben/links" call `look`
  with invented arguments, which raises `TypeError` in the tool; LiteRT-LM
  catches it and hands the error to the model).

### Smaller model: FunctionGemma 270M (speed probe)

`litert-community/functiongemma-mobile-actions_q8_ekv1024.litertlm` (not
gated, 235 MB, int8, fine-tuned by Google for *phone* actions, not for our
tools), same 20 commands, same prompt and tools
(`results/functiongemma.json`):

| | Gemma 4 E2B | FunctionGemma 270M |
|---|---|---|
| prefill | ~38 tok/s | **135-200 tok/s** |
| decode | ~4-5 tok/s | **19 tok/s** |
| time to first token (full prompt) | ~14 s | **2.6-3.1 s** |
| wall per request (median) | 21.2 s | 9.9 s, but with 2-4 tool rounds and long replies |
| peak RSS | 1.5 GB | **0.7 GB** |
| tool commands right | 15/17 | **4/17** |

- **4-5x faster** in both phases. A request with one correct tool call and
  a short reply would take about **3-4 s** (2.6 s first token + ~1 s for
  the call), less with prefix reuse.
- **Unusable without fine-tuning:** it ignores the command and reacts to
  the robot state in the prompt: almost every request calls `look`,
  `distance` and `search("cat")`, the first two with an invented
  `required` argument, then answers in English. Only the two search
  commands and the distance question got the right tool.
- So the speed is there; whether a fine-tune on our seven tools with
  German commands reaches Gemma's 15/17 is the open question. The robot
  state would better move out of the prompt (the tools `look`/`distance`
  provide it anyway).

### KeywordBrain (the fallback without a model)

Same 20 commands, `bench_agent.py --brain keywords` (runs anywhere, no
model; raw data `results/keywords.json`): **12 of 17** tool commands right,
3 of 3 chat questions correctly not acted on, under 1 ms each.

Failures, all from the order and coverage of `PATTERNS` in
`services/agent/brains.py`:

- **"Wie weit ist das nächste Hindernis vor dir?" calls `walk forward`.**
  `\bvor\b` matches "vor dir" and comes before the distance pattern, which
  only knows "abstand/entfernung". A question makes the robot walk; fix
  before relying on this brain.
- "Lauf zwei Schritte nach vorne" is not understood: `\bvor\b` does not
  match "vorne".
- "Schau nach links" turns the robot (the `links` pattern), "Schau nach
  oben" is not understood.
- "Lauf nach vorne und dreh dich dann nach rechts" only turns: one tool per
  request, and the first matching pattern wins, not the first command.

### The real agent service over MQTT

`bench_service.py` sends requests to `agent/ask` as the web UI does and
times the reply on `agent/reply` and `voice/speaking`. The body service was
stopped (robot sitting), so every movement tool failed at once with "body
offline" and nothing could move. Pi at 85-86 °C. Raw data:
`results/service.jsonl`.

| request | brain | until `agent/reply` | reply |
|---|---|---|---|
| Was siehst du gerade? (first after start) | litert-lm | **77.0 s** | "Ich sehe gerade nichts." |
| Wie weit ist das nächste Hindernis vor dir? | litert-lm | 15.3 s | "Ich sehe kein Hindernis vor mir." |
| Wie heißt du? | litert-lm | 11.2 s | "Ich bin PiCrawler." |
| Erzähl mir einen kurzen Witz. | litert-lm | 18.0 s | declines politely, no tool |
| Setz dich hin. | litert-lm | 29.6 s | "Die Körperdienste sind derzeit nicht verfügbar." |
| Such die Katze. | litert-lm | 18.8 s | "Ich sehe nichts." |
| Stopp! | fast path | **< 0.01 s** | "Ich stoppe." + one `cmd/stop` |

- **The first request after the service starts is very slow** (77 s, of
  which 75 s pass before the first tool call). The engine was loaded at
  boot 14 minutes earlier, so the first conversation still pays for a
  lazy initialisation or for model pages that have to be read from disk.
  A warm-up request right after loading (in `LiteRtBrain.__init__` or the
  agent's start) would move this out of the user's way.
- After that the real service is as fast as `bench_agent.py`: 11-19 s
  for requests without movement; "Setz dich hin" took 30 s because the
  failed tool added a second model round.
- The stop fast path works as documented: no model involved, `cmd/stop`
  and the reply within milliseconds.
- `voice/speaking` turns true 0.05 s after the reply, *before* Piper has
  synthesised anything, so it does not mark the start of the audio. Add
  Piper's 0.6-2.4 s for when the robot is actually heard.
- The tool `distance` answered "No distance reading" although the
  ultrasonic service was running; probably because the body was offline
  (not checked). The model turned that into "Ich sehe kein Hindernis".
- Stopping the body service took longer than its 10 s `TimeoutStopSec`
  (sitting down on shutdown) and systemd killed it with SIGKILL; the
  unit ended as `failed`.

### End-to-end latency (estimate from the parts)

end of speech (VAD `end_ms` 0.7 s) + whisper base (2.6-3.4 s) + Gemma
(median 21 s) + Piper (1-2.5 s) = **about 26-28 s** from the end of a
command to the start of the spoken reply. The Gemma prompt is the bulk of
it. Not measured as one chain: injecting a real request would make the
real agent move the robot.

### Not finished

- Why only every second cloned conversation reuses the prefix.
- A fine-tuned FunctionGemma (see above), whisper's `--audio-ctx`, the
  OpenAI-compatible brain (no server configured) and the tests that need
  movement.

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

# FunctionGemma 270M (speed probe; own XNNPACK cache directory)
curl -fL -o models/fg-mobile-actions-q8.litertlm \
  https://huggingface.co/litert-community/functiongemma-mobile-actions_q8_ekv1024.litertlm/resolve/main/mobile-actions_q8_ekv1024.litertlm
$LIMITS $PY ~/agent-spike/bench_agent.py --model ~/agent-spike/models/fg-mobile-actions-q8.litertlm \
  --cache-dir /tmp/fg-cache --vision-pid $VPID > results/functiongemma.json

# whisper: a second server with the small model next to the running base server
curl -fL -o models/ggml-small.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.bin
sudo -u crawler nice -n 10 /opt/picrawler/whisper.cpp/build/bin/whisper-server \
  -m ~/agent-spike/models/ggml-small.bin -l de -t 3 --host 127.0.0.1 --port 8092 &
sudo -u crawler $PY ~/agent-spike/bench_asr.py --noise-db 30 --noise-db 20 \
  --server base=http://127.0.0.1:8082/inference --server small=http://127.0.0.1:8092/inference > results/asr.jsonl

# KeywordBrain (anywhere, from the repo root)
PICRAWLER_SRC=. python3 spikes/agent/bench_agent.py --brain keywords > spikes/agent/results/keywords.json

# the real service; the body must be stopped so nothing moves
sudo systemctl stop picrawler-body
sudo -u picrawler-web $PY ~/agent-spike/bench_service.py --config /etc/picrawler/web.toml > results/service.json
sudo systemctl start picrawler-body
```

With the fan, `run_fan.sh` repeats the Gemma, FunctionGemma round 5c and
whisper runs in one go and logs temperature and fan speed alongside.
Without a fan every number is limited by heat, not by the software.
