# Spike M-A1c: FunctionGemma 270M fine-tuned for the robot's tools

Question: can a 270M model, fine-tuned on our seven tools and German
commands, replace Gemma 4 E2B (21 s per command on the Pi, see
`spikes/agent/`) for movement commands?

Untrained, FunctionGemma is 4-5x faster on the Pi but gets 4 of 17 bench
commands right (`spikes/agent/README.md`). This spike fine-tunes it on
synthetic German data on a Mac, converts it to `.litertlm` and measures it
on the Pi with the same `bench_agent.py`.

## Pipeline

| step | script | where |
|---|---|---|
| 1. data: German commands -> tool calls -> tool results -> German reply | `gen_data.py` | anywhere |
| 2. full fine-tune, loss on the completion only | `train.py` | Mac (MPS), ~1.5 h |
| 3. tool-call accuracy before/after | `evaluate.py` | Mac |
| 4. convert to int8 `.litertlm` (KV cache 1024) | `convert.py` | Mac |
| 5. speed and accuracy on the robot | `../agent/bench_agent.py --short-tools --no-context --system-prompt …` | Pi |

Base model: `unsloth/functiongemma-270m-it` (same weights as
`google/functiongemma-270m-it`, not gated; the Gemma terms apply).

Published (public, Gemma terms): https://huggingface.co/zutherb/picrawler-functiongemma,
tags `<language>-round<n>` (`de-round4`, `de-round5c`, `en-round1`), each
with the int8 `.litertlm` and the float weights (`model/`, without
`eval_conversations.jsonl`); German at the top level, English under `en/`.
The deploy downloads each language's `.litertlm` at a pinned commit
(`picrawler_agent_command_models`). One model per language, see "English"
below.
Follows Google's notebook "Finetune FunctionGemma 270M for Mobile Actions"
(google-gemma/cookbook, `.archive/FunctionGemma`), with these changes:

- **Data** (`gen_data.py`): ~4000 synthetic conversations from templates:
  walk/turn with and without step counts (number words and digits),
  the nine body actions (the "look up/left" actions weighted up, the
  untrained models confused them with the `look` tool), stop, look,
  distance, search for 20 object classes, two movements in one sentence,
  and chat questions that must not call a tool. Wake words ("Krabbler",
  also whisper's "Krabble"/"Robote"), politeness forms and random casing
  are mixed in. Tool results are the exact strings of
  `services/agent/tools.py`; replies are short German sentences. The 20
  bench commands are never generated.
- **Two training pairs per conversation**, cut where LiteRT-LM takes over:
  (A) command -> `<start_function_call>…<start_function_response>` (the
  stop token at which the runtime runs the tool), (B) tool result ->
  German reply. The model never learns to predict tool results.
- **Short tool docstrings** (`fg_tools.py`): LiteRT-LM builds the function
  declarations from the docstrings; short ones cut the prompt from ~470 to
  391 tokens. The fine-tuned model has to be run with the same wrappers.
- **No robot state in the prompt**: the untrained model reacted to "Robot
  state: I see a cat…" instead of the command. `look` and `distance`
  provide that information when needed.
- **Plain PyTorch loop instead of TRL**: logits only for the completion
  tokens (`logits_to_keep`). With TRL the 262k-word output layer over
  every prompt token needed >10 GB and swapped (80 s per step); now
  ~15 s per step of 16 examples on an M3 (24 GB).
- **Batch shapes rounded up to multiples of 32** and `torch.mps.empty_cache()`
  after every step: with free shapes MPS kept memory per shape, the first
  run filled 16 GB of swap and slowed from 18 s to >4 min per step by step 70.

## Results

100 optimizer steps (1600 examples, 0.4 epochs of the ~7600 training
pairs), 25 min on an M3. Loss on the 5 % held-out conversations: 2.89
before, 0.13 after 50 steps, 0.056 after 100 (`results/train-history.json`).

Bench (`../agent/bench_agent.py`, the 20 commands never generated for
training):

| model | where | tool cases | no-tool | exact | median per command |
|---|---|---|---|---|---|
| FunctionGemma 270M, untrained | Mac | 3/17 | 1/3 | | |
| FunctionGemma 270M, untrained, long tools + state | Pi | 4/17 | | | 4-5 s |
| **FunctionGemma 270M, fine-tuned, int8** | Mac (fp32) | **17/17** | 3/3 | 20/20 | |
| **FunctionGemma 270M, fine-tuned, int8** | **Pi** | **17/17** | 3/3 | 20/20 | **4.0 s** (max 5.2) |
| Gemma 4 E2B (`../agent/`) | Pi | 15/17 | | | 21 s |

Pi details (`results/pi-finetuned.json`): load 1.3 s, RSS 704 MB peak,
time to first token 1.9 s, prefill 31 tok/s, decode 19 tok/s, CPUQuota
300 %, camera stream stayed at 15 fps. Held-out exact match on the Mac:
194/200.

The German replies after a tool result are short and fitting ("Vor mir
sind 85 Zentimeter Platz.", "Ich habe keinen Ball gefunden."). Free chat
is weak: the joke makes no sense, "Wie spät ist es?" gets the
capabilities sentence.

Caveats:

- The bench commands are close to the templates (the templates were
  written by someone who knew the bench), so 17/17 is optimistic. A test
  with freely worded commands from other people, and with real whisper
  transcripts, is still missing.
- No robot state in the prompt and no conversation context: follow-ups
  ("und jetzt nochmal") are not covered.
- The robot did not move; tools ran against `FakeWorld`.

### Round 1b: in the agent, freely worded commands, speech

`services/agent/functiongemma.py` (`FunctionGemmaBrain`) runs the model
without LiteRT-LM's chat template: the instruction and tool declarations
are prefilled once, each request clones that session and prefills only its
own turn; a movement that went through gets a fixed German reply, only
results that need words (look, distance, search, refusals) go back to the
model. Converted with prefill signatures 32 and 512 (`convert.py`), so a
command after the cached prefix runs the 32-token signature: prefill
0.85 s -> 0.1 s. Tool call alone: 0.5-1.0 s on the Pi.

`bench_brain.py` runs that brain on the Pi against `FakeWorld` with three
sets: the 20 bench commands, `FRESH` (50 commands worded unlike the
templates) and `FRESH2` (34 more, written before round 2, never used to
shape the data). With `--whisper` each command is spoken as "Krabbler,
<command>" by Piper, transcribed by whisper base through
`services/sensor_speech/asr.py` and the wake word stripped by the agent.

| model | input | bench 17 | FRESH 47 | FRESH2 31 | no-tool | median |
|---|---|---|---|---|---|---|
| round 1 | text | 17 | 32 | 19 | 7/9 | 1.3 s |
| round 1 | speech | 10 | 23 | 14 | 6/9 | 1.3 s |
| round 2 | text | 17 | 44 | **20** | 9/9 | 1.2 s |
| round 2 | speech | 11 | 34 | 17 | 8/9 | 1.2 s |
| round 2 + confidence check | text | 17 | 43 | 18 (8 held back) | 9/9 | 2.2 s |

(`results/brain-*.json`; speech: 9 of 104 wake words lost, 7 of them as
"Krabble", before the agent's wake-word matching became fuzzy.)

Findings:

- **whisper is as big a problem as the model.** Clips under 1 s came
  back empty ("input is too short"); "dreh dich" becomes "kred ich",
  "Krabbler" becomes "Krabble", "Grapple", "Rappler". Fixed in
  `asr.py`: clips are padded to 1.2 s, and the prompt
  "Krabbler, PiCrawler, Roboter." makes the wake word come out right. A
  prompt with whole commands helped more but whisper then turned "wink
  mal" into one of the prompt's commands, so command words stay out.
- **Round 2 (6000 examples, many more verbs, fillers, stop words, chat
  questions starting with "was ist") learned the phrasings it saw but
  barely generalizes**: FRESH, whose failures guided the new phrasings,
  went from 32 to 44 of 47; FRESH2, never looked at, from 19 to 20 of 31.
  A 270M model trained on templates learns a list of phrasings, not the
  meaning. Wrong calls include unsafe ones: "Warte!" -> sit,
  "Verabschiede dich" -> walk backward, "Mach eine Linkskurve" -> walk
  forward.
- **Confidence check** (`min_score`, default -0.3): before a movement the
  model's log-probability of its own call is measured with
  `Session.run_text_scoring` (decoding returns no scores; ~1 s). On FRESH2
  wrong calls that ran dropped from 10 to 4, 2 right ones were held back,
  the median went from 1.2 to 2.2 s.
- Consequences: stop words must not depend on the model (the agent's fast
  path); variety has to come from many more, independently written
  phrasings; whisper's errors belong in the training data
  (`asr_noise.py`, 382 of 600 transcribed so far).

## Round 3: second author, whisper noise, a real voice

Data: templates + ~1900 phrasings from a second author (`gen_llm.py`,
`data/llm_phrases.jsonl`) + 600 training commands as whisper heard them
(`asr_noise.py`, `data/asr_heard.jsonl`), 7523 examples. Trained on the Mac
with `run_round.sh round3-mac` (300 steps, batch 8 x 2, ~65 min, eval loss
3.18 -> 0.09); `HANDOVER.md` describes the same run for another machine.
Mac fp32 and Pi int8 give the same scores again.

On the Pi (`results/brain-r3/`, round 2 in `results/brain-r2-*`), tool
cases hit, wrong calls that ran in brackets:

| set | r2 no check | r3 no check | r2 check | r3 check |
|---|---|---|---|---|
| FRESH2, text | 20/31 (10) | 24/31 (6) | 18/31 (4) | 22/31 (3) |
| FRESH2, Piper -> whisper | 17/31 | - | - | 18/31 (4) |
| real voice, 27 tool tasks | 17/27 (12) | 19/27 (8) | 16/27 (4) | 17/27 (5) |

"Real voice": `record_commands.py` shows (or, with `--say`, reads out) 30
tasks; one person phrased them freely into a Jabra SPEAK 510 on the Mac,
whisper base on the Pi transcribed them (all 30 wake words found), and
`bench_brain.py --cases` ran the brain on the text.

- Round 3 generalizes better: +4 on FRESH2, fewer wrong movements.
- With a real voice most misses are whisper's: "Preischritte" (drei
  Schritte), "schön/schon nach oben" (schau), "dritte ich nach links" (dreh
  dich), "fliege Stützer" (Liegestütze), "Kugnach links" (guck). The model
  alone missed 2 of 10 ("setz dich hin und winken" -> only wave; "ist
  jemand im Zimmer" -> search bed). The next gain is in speech recognition,
  not in the command model.
- whisper small (`ggml-small.bin`, same prompt and padding) on the same 30
  clips: round 3 hits 24/27 with and without the check (base: 17/27 and
  19/27), 3 wrong calls, nothing held back. But it took 22 s per clip
  against 6 s for base, measured while the Pi was at 94 C and throttled
  (`vcgencmd get_throttled` 0xe0006); base normally takes ~1 s. Results
  `results/brain-r3/vs-r3*.json`.
- Vosk (`vosk_asr.py`, `vosk-model-small-de-0.15`, 45 MB) on the same 30
  clips, on the Pi: with a word list from the training data (1153 words,
  without the whisper transcripts, whose mishearings would become words)
  round 3 hits 21/27, recognizing freely 18/27; whisper base 17/27. Vosk
  took 0.17 s per clip with the word list and 0.58 s freely, whisper base
  2.6 s (same clips, Pi not throttled at the start, 84 C after whisper).
  The word list found the wake word in 30/30 clips (free: 26/30). Left:
  "such den bei" (Ball), "fahren schau" (Flasche), "nah von" (nach vorn).
  Results `results/brain-r3/vkpi-*.json`.
- The confidence check only covers walk/turn/do_action; a wrong `search`
  still runs.
- Recording pitfall: ffmpeg needs ~0.2 s to open the microphone; with the
  beep played first, the wake word was cut off in every clip. The script
  now starts recording, then beeps, and repeats silent clips.

## Round 4: Vosk noise; sentence grammar

Data: round 3 + 732 training commands as Vosk heard them (Piper voice on
the Pi `data/vosk_heard_piper.jsonl`, nine macOS voices via `asr_noise.py
--say` `data/vosk_heard_say.jsonl`), 8254 examples, 400 steps (~110 min,
eval loss 0.046). Text on the Mac (`results/round4-mac/eval.json`): BENCH
17/17, FRESH 43/47 (r3 45), FRESH2 24/31 (r3 24): unchanged within noise.

Vosk grammar of whole sentences instead of a word list (`phrase_asr.py`):
the user turns of gen_data.py's templates without wake word, politeness
and punctuation (no LLM phrasings, no transcripts, never the held-out test
sets) plus the chat questions, words the model does not know dropped (they
cause a warning per recognizer otherwise), 3426 entries,
`services/sensor_speech/vosk_grammar_de.json`. Vosk builds an n-gram model
from them, so it still combines words, but prefers sentence-like orders:
"such die katze" instead of "sorge katze", "such eine flasche" instead of
"fahren schau". Same 0.17 s per clip on the Pi; no wake word in the 59
silent or clipped clips of the first two recording runs except the two
where "Krabbler" was really said.

Real voice, 27 tool + 3 chat tasks, on the Pi (`results/brain-r4/`,
`results/brain-r3/vkgrammar-r3.json`), wrong calls that ran in brackets:

| recognizer | r3 | r4 |
|---|---|---|
| Vosk word list | 21/27, 3/3 (5) | 22/27, 3/3 (4) |
| **Vosk sentence grammar** | **25/27, 3/3 (2)** | **25/27, 3/3 (1)** |
| Vosk sentences, without the chat questions | 25/27, 1/3 (4) | - |

- The grammar is the big step, the extra training a small one. Without the
  chat questions the grammar pushed "wie ist das wetter" into a command
  ("wie ist das weiter" -> walk), so they belong in it.
- Left: "setz dich hin und wink" -> only wave (both rounds), r3 "ist
  jemand im zur mal" -> search person, r4 "wink mir zu und sag hallo" ->
  no call.
- Sentences mapped straight to their calls when Vosk is sure (all words
  conf >= 0.8, no [unk]), the model otherwise (`phrase_asr.py run`): 22/27
  with r3, 0 wrong among the 6 direct ones (`results/phrases/`). No gain
  over giving the grammar's text to the model; not pursued.
- sherpa-onnx (`sherpa_compare.py`): Whisper small int8 takes 3.3 s per
  clip on the Mac, out. A German streaming zipformer from the community
  (icefall, Common Voice, WER 10.6 %, int8 70 MB, 0.56 s per clip on the
  Pi with 2 threads) with command hotwords hears commands well but the
  wake word as "grabla"/"gravla": 9 of 30 missed, 15/27 with r3
  (`results/brain-r3/vzippi-hot-r3.json`).
- gen_data.py is only reproducible with a fixed PYTHONHASHSEED (it draws
  from sets); `phrase_asr.py` sets it.

## Round 5: mission macro tools

The agent has twelve macro tools (`services/agent/missions.py`, `tools.py`):
`scan_surroundings`, `search_object(label)`, `patrol`, `follow(label)`,
`come_here`, `calibrate_step`, `explore_room(name)`, `explore_home`,
`go_to_room(name)`, `name_room(name)`, `list_rooms`, `cancel_mission`. A
deterministic state machine runs them; the model only has to pick one.
Fixed phrases still start them before any model (`KeywordBrain.mission`);
round 5 is for free wording.

What changed:

- **Data** (`gen_data.py`, `MISSION_FAMILIES`, weight 50 of ~220): one
  generator per tool; results are the English `missions.TEXTS["en"]` strings
  (a mission tool returns at once, "Started mission ..."; also refusals,
  unknown rooms, no mission running), replies the German entry. Room names
  (16, some said in lower case) are passed capitalized. Meaning changes:
  "komm her" / "komm zu mir" are `come_here` now (were `walk forward`),
  "schau dich um" without an object is `scan_surroundings` (was `look`);
  rows of the older sources (LLM phrases, speech transcripts) that say
  otherwise are left out (`remapped`). Quick searches ("such die Katze",
  "dreh dich bis du X siehst") stay `search`; `search_object` is for the
  whole room ("durchsuch das Zimmer nach ...", "such überall nach ...").
  `--no-missions` builds the round 4 data.
- **Prompt**: 19 declarations, ~850 tokens instead of ~376.
  `services/agent/functiongemma.py` has them as `MISSION_DECLARATIONS`,
  sent only with `missions = true` in `[functiongemma]`
  (`picrawler_agent_command_missions`), so a round 4 model keeps its prompt.
  `make_tools.py` now checks that the agent's hand-written prompt equals the
  chat template's rendering character for character (it caught `do_action`
  listing three more actions in `fg_tools.py` than the model was trained
  with; `fg_tools.py` was brought back in line).
- **Conversion**: the prompt no longer fits the 512-token prefill
  signature: `CONVERT_ARGS="--prefill 32 128 1024 --kv 1536"`.
- **Training**: examples are twice as long; batch 8 ran out of GPU memory on
  the M3 (24 GB), batch 4 x 4 accumulation works.
- **Test set FRESH3** (`fresh_cases.py`, written before the data, never used
  to shape it): 30 mission commands in other words, plus 7 that must keep
  their old tool (dance, turn, quick search, look, walk, chat). FRESH's
  "Komm zu mir." expects `come_here` now.

```bash
STEPS=400 BATCH=4 ACCUM=4 N=9000 \
  ASR="data/asr_heard.jsonl data/vosk_heard_piper.jsonl data/vosk_heard_say.jsonl" \
  CONVERT_ARGS="--prefill 32 128 1024 --kv 1536" ./run_round.sh round5-mac
```

### Round 5 results (Mac, fp32, `results/round5-mac/`)

400 steps of 4 x 4 (10,252 examples), 3 h 15 min on the M3 (~28 s per step).
Eval loss 3.33 -> 0.052 at step 350 (round 4: 0.047).

| set | round 4 | round 5 |
|---|---|---|
| bench (tool / chat) | 17/17, 3/3 | 16/17, 3/3 |
| FRESH | 43/47, 3/3 | 44/47, 3/3 |
| FRESH2 | 24/31, 3/3 | 25/31, 2/3 |
| FRESH3 missions | (not trained) | 22/30 |
| FRESH3 old tools kept | | 5/5 |
| FRESH3 chat | | 0/2 |
| held-out conversations | 188/200 | 183/200 |

- Missions in unseen words: 22 of 30. Misses: "Verschaff dir einen
  Überblick" -> explore_home, "Kontrollgang" -> push up, "Bleib mir auf den
  Fersen" -> stop, "Komm doch mal rüber" -> sit, "Wo genau bist du" -> distance.
- None of the old tools was swallowed by a mission.
- **Regression: standing up.** "Steh auf." (bench), "Stell dich auf deine
  Beine.", "Richte dich auf." all became `sit`; the data has as many stand
  as sit examples (183/179) and none that contradict, so it is the model,
  not the data.
- Chat questions get a tool more often ("Ich finde dich echt toll" -> look,
  "Wie viele Zimmer hat eine Wohnung?" -> list_rooms).

Not deployed (`picrawler_agent_command_missions` stays false).

The agent's real brain with the int8 models, on the Mac CPU
(`bench_brain.py`, confidence check -0.3, while round 5b trained next to
it, so the times are rough):

| | round 4, 7 tools | round 5, `--missions` |
|---|---|---|
| load (prompt prefilled once) | 1.9 s | 3.5 s |
| median per command | 0.73-0.80 s | 0.83-1.11 s |
| bench / FRESH / FRESH2 tool cases | 16/17, 40/47, 23/31 | 15/17, 40/47, 21/31 |
| FRESH3 | | 24/35 (7 held back as unsure) |

So the longer prompt costs about 0.2-0.3 s per command here; on the Pi it
was measured later (below):

```bash
PICRAWLER_SRC=<checkout> python bench_brain.py --model picrawler-functiongemma_q8_ekv1536.litertlm \
  --cache-dir /tmp/fg-cache --missions > round5-pi.json
```

Vosk sentence grammar (`services/sensor_speech/vosk_grammar_de.json`,
the default recognizer): regenerated with the mission sentences (every room
template with every room, not sampled) on top of the old ones, 3,426 -> 6,130
entries (round 5c's sentences included). Two changes in `phrase_asr.py grammar`: a sentence with a word the
Vosk model does not know is left out instead of shortened ("kartier den
raum" would have become "den raum"), and the bench commands are added
(`--no-bench` leaves them out): the data holds them back as a test set, so
until now the robot's grammar had no "steh auf" and no "such die katze".
Checked with macOS's German voice: "Krabbler, geh in die Küche", "Erkunde
die ganze Wohnung", "Das hier ist der Flur", "Welche Räume kennst du",
"Folge mir", "Steh auf" come out right (0.02-0.04 s each).

Wake word in the grammar (2026-12-11): on the robot's real microphone
"Roboter, steh auf" came out as "steh auf", "vor wackel steh auf" or
"kurve steh auf" in 5 of 8 tries, and the agent ignores a command without
its wake word. The wake words were only single entries, so Vosk did not
expect one at the start of a sentence. `phrase_asr.py grammar` now adds
every sentence again behind each `--wake-prefix` word (default the agent's
`roboter krabbler crawler`; the small model knows only "roboter", so
6,130 -> 12,257 entries). `wake_test.py` on the Pi
(`results/phrases/wake-prefix-pi.json`): Piper's "Roboter, <command>" for
the 141 bench and FRESH sentences, mixed with noise recorded on the robot
(fan running, about -35 dB RMS):

| | old grammar | with wake sentences |
|---|---|---|
| real voice, 8x "Roboter, steh auf" | 3/8 | **7/8** (once "geh auf") |
| speech at -24 dB: wake word found / sentence exact | 124/141, 50/141 | **140/141, 60/141** |
| speech at -32 dB (near the noise) | 28/141, 1/141 | 89/141, 1/141 |
| Vosk per utterance on the Pi (recognizer built each time) | 0.15 s | 0.17 s |

"Krabbler" stays a weak wake word for Vosk: it only knows "krabbel" and
"krabble", which the agent accepts by similarity, and "krabbel" is also a
command verb, so those forms are not used as prefixes.

### Round 5b and 5c

Round 5b (`results/round5b-mac/`): a `gen_posture` family (stand/sit side by
side, weight 6), more chat (praise, questions about rooms; weight 16).

| exact | round 5 | round 5b |
|---|---|---|
| bench | 19/20 | 19/20 |
| FRESH | 47/50 | 47/50 |
| FRESH2 | 27/34 | 29/34 |
| FRESH3 | 27/37 | 27/37 |
| held-out conversations | 183/200 | 188/200 |

- Fixed: "Steh auf.", "Stell dich auf deine Beine.", "Richte dich auf." ->
  stand; chat ("Ich finde dich echt toll", "Was ist ein Roboter?", "Wie viele
  Zimmer hat eine Wohnung?") gets no tool; two-step commands; "Komm doch mal
  rüber" -> come_here; "Kopf hoch!" -> look up.
- New misses, too much chat: "Tanz für mich!" (bench), "Sag Hallo zu Oma",
  "Begrüße unseren Gast", "Wo steckt der Hund?" -> no tool; "Tanz mal eine
  Runde für uns" -> patrol; "Bist du müde?" -> stand; "Wir stehen hier im
  Flur" -> stop; "Kartier jedes Zimmer hier" -> explore_room.

Round 5c: chat weight 16 -> 10, a `gen_greet` family (wave/dance for
someone: "sag Hallo zu Opa", "tanz für uns", weight 6), more name_room
sentences ("wir sind hier im {room}", `{in}` = im / in der) and explore_home
sentences ("erkunde jedes Zimmer"). Results (`results/round5c-mac/`, final
eval loss 0.059, round 5b 0.085):

| exact | round 5 | round 5b | round 5c |
|---|---|---|---|
| bench | 19/20 | 19/20 | 20/20 |
| FRESH | 47/50 | 47/50 | 49/50 |
| FRESH2 | 27/34 | 29/34 | 28/34 |
| FRESH3 | 27/37 | 27/37 | 27/37 |
| held-out conversations | 183/200 | 188/200 | 185/200 |

- Back: "Tanz für mich!", "Sag Hallo zu Oma", "Begrüße unseren Gast", "Tanz
  mal eine Runde für uns", "Wir stehen hier im Flur" -> name_room, "Kartier
  jedes Zimmer hier" -> explore_home, "Bist du müde?" -> chat. Standing up
  and the two-step commands stay right; "Erst hinsetzen, dann winken" is
  right for the first time.
- New misses: "Zeig uns deine Moves" -> push up, "Schwenk nach links" ->
  look left, "Ruh dich aus" -> stop, "Runter mit dir" -> walk backward,
  "Komm doch mal rüber" -> follow, "Such die ganze Bude nach dem Hund ab" ->
  search (not search_object), "Stell deine Schrittweite neu ein" -> walk.
- Still wrong in every round: "Verschaff dir einen Überblick",
  "Kontrollgang", "Bleib mir auf den Fersen", "Du kannst aufhören, mir
  hinterherzulaufen", "Wo genau bist du", "Find heraus, wie weit ein Schritt
  geht", "Mach mal Sport", "Such den Regenschirm".

int8 in the agent's brain on the Mac CPU (`bench_brain.py --missions`,
nothing else running): load 1.4 s, median 0.49-0.52 s per command (the
round 5 times above were taken next to a training run). Tool cases: bench
16/17, FRESH 41/47, FRESH2 23/31, FRESH3 22/35 (8 held back as unsure, 7
wrong calls run); round 5 int8 had 15/17, 40/47, 21/31, 24/35.

Round 5c on the Pi (2026-12-11, `results/round5c-pi/brain-missions.json`,
text input, confidence check -0.3, fan fitted, all robot services
running, unit limits, `../agent/run_fan.sh`): exactly the Mac int8
scores (bench 16/17, FRESH 41/47, FRESH2 23/31, FRESH3 22/35, same held
back and wrong calls), load 3.5 s, median **2.0-2.2 s** per command (max
4.3 s) including the scoring pass and the spoken reply. Rounds 3/4 with the
check and the seven-tool prompt took ~2.2 s on the hot Pi, so the longer
mission prompt costs nothing noticeable once the prefix is cached.

Still open: mission + movement sequences.

## English (en-round1)

Same pipeline with `LANGUAGE=en ./run_round.sh <round>`: `gen_data_en.py`
(English templates with the German families and weights, mission replies
from `missions.SPOKEN_EN`), `fresh_cases_en.py` (BENCH_EN, FRESH_EN with
idioms, MISSIONS_EN; overlap with the training data is checked),
`evaluate.py --lang en`, Vosk grammar `phrase_asr.py --lang en`
(`services/sensor_speech/vosk_grammar_en.json`). 500 steps, batch 4 x 4,
9000 conversations, ~27 s/step on the Mac, final eval loss 0.022.

| set | exact |
|---|---|
| bench_en | 20/20 |
| missions_en | 28/28 |
| fresh_en | 32/45 |
| held-out | 200/200 |

The misses are idioms the templates lack: "Retreat three steps" walks
forward, "Hang a right" stands, "Cut it out" / "Hold it right there" are
not `stop`, "Can you make me a coffee?" waves. A round 2 needs those
phrasings (as German round 3 did). Not yet measured on the Pi.
Results: `results/en-round1-mac/`.

## Training on the Strix Halo (bf16)

`strix_train.sh` trains and evaluates in a throwaway ROCm PyTorch
container on an AMD Strix Halo (Radeon 8060S, gfx1151; PyTorch 2.10 +
ROCm 7.2); data, `tools.json` and the conversion stay on the Mac.
Cross-check: en-round1 retrained there in bf16 autocast (weights and
optimizer fp32) scores as the Mac's float32 run (bench_en 20/20,
missions_en 28/28, fresh_en 33/45 vs 32/45, held-out 200/200; final eval
loss 0.0235 vs 0.0218) in 18 min instead of 3 h 45 min: 2.05 s per step of
4 x 4 against 27 s on MPS (`results/en-round1-strix/`).

## Round 6 / en-round2: calculate, current_time, weather

Three information tools (`services/agent/info.py`): `calculate`
(+ - * / ^ and parentheses, parsed with `ast`, never `eval`),
`current_time` (time or date) and `weather` (today or tomorrow, Open-Meteo
for the configured `[location]`). The spoken reply is built by a table per
language from the tool's result (`info.spoken`), not by the model, so the
270M model never writes numbers. The chat answers of rounds 1-5 ("Ich habe
keine Uhr", "Dafür habe ich keinen Sensor") are gone, also from the speech
transcripts (`gen_data.info_chat`); `--no-info` brings them back for the
old rounds. English also gets idioms (retreat, back up, hang a right,
knock it off, track down, ...): FRESH_EN's misses in other words, so
FRESH_EN is no fair test for en-round2 any more; FRESH2_EN (25 new idioms)
is. New held-out sets: INFO_DE and INFO_EN (25 each). Vosk chains grammar
entries ("was ist" + "siebzehn" + "mal" + "drei" comes out whole), so the
grammar gets number words, operators and the question starts as pieces
(`phrase_asr.calc_pieces`); the small German model knows few compounds
above 100 and splits 308 into "drei hundertacht", which the data has too.

600 steps of 4 x 4, bf16 on the Strix (27 min each; de: 10,224 examples,
en: 9,000), `results/de-round6-strix/`, `results/en-round2-strix/`:

| set | de-round5c | de-round6 | en-round1 | en-round2 |
|---|---|---|---|---|
| bench | 20/20 | 20/20 | 20/20 | 20/20 |
| fresh / fresh_en | 49/50 | 48/50 | 32/45 | 41/45 (trained on its misses) |
| fresh2 / fresh2_en | 28/34 | 29/34 | - | 21/25 |
| fresh3 / missions_en | 27/37 | 30/37 | 28/28 | 28/28 |
| info / info_en | - | 20/25, **22/25** | - | 23/25, **24/25** |
| held-out | 185/200 | 184/200 | 200/200 | 193/200 |

The model misreads number words ("zweiundvierzig durch sieben" ->
`24 / 7`, "half of ninety" -> `9 / 2`); the bold scores are with
`numwords.math_digits`, which the agent applies before the model when a
calculation is asked (`evaluate.py --digits`): number words become digits
by rule, every calculation of both sets is then right except "take eight
away from three" (`8 - 3`). The other sets do not change. Left over:
"Kannst du auf die Uhr schauen?" (look up), "Den Wievielten haben wir?"
(list_rooms; Vosk does not know "wievielte" anyway), "am morgigen Tag"
(today). The prompt is 1001 tokens with the info tools (850 before):
still inside the 1024 prefill and the 1536 KV cache.

## Round 7-8 / en-round3-4: the misses, then a real voice

de-round7 and en-round3 add patterns behind the misses of round 6 /
en-round2 (not the test sentences): household wishes the robot cannot do
(round 6 mapped them to a random action), general knowledge questions (no
tool), "wo ist ..." (search) and subtraction/division said the other way
round ("zieh 8 von 3 ab" is 3 - 8). New held-out sets FRESH4_DE/FRESH4_EN
(28 each). de-round8 adds what a real voice through the Vosk grammar got
wrong (`work/voice/20261212-155203`: "warte" heard as "wackel", "zu
trinken" as "zur linken"); en-round4 drops "turn around" from the scan
phrasings (en-round3 scanned on "Turn around."). Variants: `-lr4` learning
rate 4e-5, `-s2` another seed. 1200 steps of 4 x 4, bf16 on the Strix
(held-out 200 each, info and fresh4 with `--digits`):

| set | de-round7 | de-round8 | de-round8-lr4 | de-round8-s2 | en-round3 | en-round4 | en-round4-lr4 |
|---|---|---|---|---|---|---|---|
| bench | 20/20 | 20/20 | 18/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| fresh | 49/50 | 48/50 | 47/50 | 48/50 | 43/45 | 45/45 | 45/45 |
| fresh2 | 33/34 | 31/34 | 30/34 | 32/34 | 24/25 | 24/25 | 24/25 |
| fresh3 / missions_en | 35/37 | 36/37 | 32/37 | 33/37 | 28/28 | 27/28 | 28/28 |
| info | 24/25 | 23/25 | 23/25 | 24/25 | 25/25 | 25/25 | 24/25 |
| fresh4 | 24/28 | 26/28 | 24/28 | 23/28 | 26/28 | 26/28 | 27/28 |
| held-out | 196/200 | 196/200 | 194/200 | 197/200 | 198/200 | 198/200 | 199/200 |

End to end on real recordings (`live_test.py --replay`, Vosk small model
with the grammar, int8 .litertlm): de-round7 50/58 on the clean session,
de-round8 50, the variants 51; on the older sessions all 35-36/89 (quiet
or cut-off recordings). The differences are within noise, so de-round7
stays the German model. Published: de-round7 and en-round4-lr4 (tag
`en-round4`) on Hugging Face, results in `results/de-round7-strix/` and
`results/en-round4-strix/`.

## Round 9: small vocabulary, no tool list, household sentences

`prune_vocab.py` keeps about 6000 of the 262144 tokens (first meant for the
Hailo), and the model is trained without the tool declarations in the prompt.
Such a model needs `tools_in_prompt = false` in the agent. The first small
model did something for sentences like "Mach die Rollläden runter", so round 9
adds household requests, "nothing to do" sentences and two command families
(`ROUND9_FAMILIES`). `FRESH5` (36 sentences, 20 of them not for the robot)
is the new held-out set.

On the Pi 5's CPU, 230 test sentences, int8, with the agent's safety check
(`min_score` -0.3):

| | de-round7 (full) | de-round9 (small) |
|---|---|---|
| exact | 216/230 | 217/230 |
| fresh5 | 31/36 | 33/36 |
| wrong call executed | 10 | 8 |
| asked back (would have been right) | 9 (6) | 7 (3) |
| median time with the check | 2.19 s | 0.76 s |
| peak memory | 749 MB | 303 MB |
| file | 282 MB | 107 MB |

The accuracy is the same within noise; speed and memory are the gain. Known
misses: "Geh ein paar Schritte weiter" walks backward, two movements in one
sentence sometimes run only the first, "Ich gehe jetzt schlafen" sits (the
full model too). Typed sentences only, no speech recordings yet. A second try
with more waits, stops and double movements scored 214/230 and invented a
tool; it was dropped. German only. Published as tag
`de-round9`, files under `de-small/`; the deploy downloads it from there.

```bash
python gen_data.py --n 11000 --llm data/llm_phrases.jsonl --asr data/asr_heard.jsonl \
  data/vosk_heard_piper.jsonl data/vosk_heard_say.jsonl --out work/de-small9/data.jsonl
python prune_vocab.py --model work/base --out work/de-small9/base work/de-small9/data.jsonl \
  work/de-round8/data.jsonl work/de-round7/data.jsonl work/en-round4/data.jsonl
echo null > work/no-tools.json
python train.py --base work/de-small9/base --tools work/no-tools.json --data work/de-small9/data.jsonl \
  --out work/de-small9/model --epochs 2 --batch 8 --accum 2 --bf16 --lr 4e-5
python evaluate.py --model work/de-small9/model --no-tools --info --digits
python convert.py --model work/de-small9/model --out work/de-small9/litertlm --prefix fg-small --prefill 32 128 --kv 512
```

## Setup (Mac, Apple Silicon)

```bash
uv venv --python 3.12 --python-preference only-managed .venv-train
VIRTUAL_ENV=.venv-train uv pip install torch "transformers==4.57.1" "trl==0.25.1" "datasets==4.4.1" accelerate sentencepiece protobuf

uv venv --python 3.12 --python-preference only-managed .venv-convert
VIRTUAL_ENV=.venv-convert uv pip install litert-torch "jax==0.11.2" "jaxlib==0.11.2" "litert-lm-builder==0.18.1" "transformers==4.57.1" sentencepiece protobuf
```

Conversion pitfalls (litert-torch 0.10.0, December 2026):

- **jax**: 0.12.x emits a StableHLO `fma` op that the converter (which
  targets the version from 12 weeks back) rejects: "failed to legalize
  operation 'vhlo.fma_v1'". Pin `jax==0.11.2`.
- **litert-lm-builder**: 0.20.x removed `TfLiteModelType`, which
  litert-torch 0.10.0 still uses. Pin `0.18.1`. The resulting file loads
  in LiteRT-LM 0.20.1 on the Pi.
- **tensorflow**: litert-torch imports `tensorflow.lite.python.schema_py_generated`
  but does not depend on tensorflow; with tensorflow installed it crashes
  ("Option 'info-output-file' registered more than once", two LLVMs).
  Instead of tensorflow, add a stub that maps the schema to `ai_edge_litert`:

  ```bash
  SP=.venv-convert/lib/python3.12/site-packages
  mkdir -p $SP/tensorflow/lite/python
  touch $SP/tensorflow/__init__.py $SP/tensorflow/lite/__init__.py $SP/tensorflow/lite/python/__init__.py
  echo 'from ai_edge_litert.schema_py_generated import *' > $SP/tensorflow/lite/python/schema_py_generated.py
  ```

## Re-run

```bash
.venv-train/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('unsloth/functiongemma-270m-it', local_dir='work/base')"
.venv-train/bin/python gen_data.py --n 4000          # work/data.jsonl
.venv-train/bin/python make_tools.py                 # work/tools.json (short declarations)
.venv-train/bin/python evaluate.py --model work/base # before
.venv-train/bin/python train.py                      # work/model
.venv-train/bin/python evaluate.py --model work/model --show
.venv-convert/bin/python convert.py --model work/model --out work/litertlm
python fresh_cases.py                                # overlap of the test sets with the data: none
```

Brain on the Pi (`services/` from this checkout, `bench_agent.py` and
`bench_asr.py` in `../agent/` next to this folder):

```bash
PICRAWLER_SRC=<checkout> python bench_brain.py --model fg.litertlm --cache-dir /tmp/fg-cache \
  [--whisper http://127.0.0.1:8082/inference]
```

On the Pi (copy `bench_agent.py` and `fg_tools.py` into one directory):

```bash
python bench_agent.py --model picrawler-functiongemma_q8_ekv1024.litertlm --cache-dir /tmp/fg-cache \
  --short-tools --no-context \
  --system-prompt "You control PiCrawler, a small four-legged robot. Commands come in German. Call the matching tool, then answer in one short German sentence."
```

### Room talk (`chatter_test.py`, `data/chatter_de.txt`)

60 everyday lines without the robot's name (many with command words:
"setz dich doch", "links neben dem Bäcker", "stopp, nicht so schnell") and
20 lines that name it without a command ("Der Krabbler ist echt süß",
"Krabbler, ich gehe jetzt einkaufen"), spoken by the nine macOS voices,
Vosk on the Mac, round 4 on the Pi (`results/chatter/`):

| | woke, plain | woke, named | calls run (named) | after the wake word rule |
|---|---|---|---|---|
| sentence grammar | 0/60 | 7/20 | 4 (dance, turn, stop, distance) | 1 (stop) |
| word list | 0/60 | 12/20 | 8 (walk, turn, dance, search, ...) | 4 |

Most calls came from talk *about* the robot, with the name after "der" or
"mein". The agent now takes the wake word only as the first word or after
a greeting/filler ("hey", "okay", "also", ...; `LEAD_WORDS` in
services/agent/agent.py); all 30 recorded commands still wake it.
