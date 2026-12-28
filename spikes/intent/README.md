# Intent classifier for the Pi 4

The Pi 4 cannot run FunctionGemma: LiteRT-LM needs the ARMv8 AES
instructions, which the Pi 4's Cortex-A72 lacks. Until now it understood
speech with the keyword rules only (`KeywordBrain`). This spike trains a
small linear classifier that sits in front of those rules
(`services/agent/intent.py`, `IntentBrain`).

- **Features:** words, word pairs and character 2-5-grams, hashed (crc32)
  into 2^16 buckets. The same `hashed()` runs on the Mac and the Pi.
- **Model:** logistic regression (scikit-learn), stored as float16 weights in
  `services/agent/intent.npz` (3.6 MB). On the Pi it needs numpy only.
- **Classes:** the tool call with its discrete argument (`walk_forward`,
  `turn_left`, `action:sit`, `time_date`, `search_object`, ..., `none`).
  Rules fill in free values: steps, object, room and arithmetic.
- **Rules around it:** stop runs first, always. Sequences are split at
  "und dann", "danach", "then" (and at "und" if every part is a sure
  command). A negated command is not run. Below the threshold (0.6) the
  reply is "not understood": the keyword rules do not guess. The classifier
  also decides missions before the keyword mission rules.
- **Data:** `make_data.py` runs the FunctionGemma generators
  (`spikes/functiongemma/gen_data.py` with LLM phrasings and transcripts of
  synthetic voices, plus `gen_data_en.py`). It adds the hand-written everyday
  sentences in `data/none_*.txt` as class `none`, each with ASR-like copies.

```
uv venv -p 3.12 .venv && uv pip install -p .venv numpy scipy scikit-learn
.venv/bin/python make_data.py                    # work/rows.jsonl, ~33k rows, 2 s
.venv/bin/python gen_unlabeled.py                # work/unlabeled.jsonl, ~12k sentences, 294 requests to Claude
.venv/bin/python train.py --distill work/unlabeled.jsonl --labels topic    # work/intent.npz, ~1 min on the Mac
.venv/bin/python evaluate.py --no-fallback >| work/eval.json
cp work/intent.npz ../../services/agent/intent.npz
```

## Results (2026-12-14, first model)

`evaluate.py` runs `KeywordBrain` and `IntentBrain` the agent's way
(mission fast path, then `ask`) against tools on a fake world. The sets were
worded separately; five of the 27 voice commands ("Tanz", "Was siehst du") and
"Stop!" are also produced by the generators. Without the five: 21/22.

| set | keywords hit | intent hit | wrong moves (kw -> intent) |
|---|---|---|---|
| bench (20 bench commands) | 11/18 | 18/18 | 5 -> 0 |
| fresh, fresh2, fresh3 (other wording, missions) | 26/113 | 91/113 | 18 -> 1 |
| info (arithmetic, time, weather) | 6/23 | 19/23 | 1 -> 1 |
| **voice (real speaker, Vosk)** | **12/27** | **26/27** | 10 -> 1 |
| chatter (80 lines of room talk, written) | - | - | 17 -> 7 |
| chatter_vosk (the same, spoken, as Vosk heard it) | - | - | 41 -> 29 |
| English (bench, fresh, fresh2, missions, info) | 45/131 | 104/131 | 22 -> 3 |
| **total** | **100/312 (32 %)** | **258/312 (83 %)** | **114 -> 42** |

The one voice "miss" is `wie ist das wetter`: it was recorded as a chat
question before the robot knew the weather, and answering it is right
now. The remaining chatter moves are mostly real imperatives ("Geh schon
mal vor", "Tanze ein bisschen in der Küche") or stops (always allowed). The
wake word keeps them away from the agent.

A threshold of 0.7 gives 232 hits and 57 wrong moves. With the keyword rules
guessing below the threshold (`--fallback`, not the default) there were
about 40 more wrong moves for 2 more hits.

On the Pi 4: 0.6 s to load, 0.4 ms per request, 45 MB RSS (mostly numpy).

## Distillation from FunctionGemma (2026-12-28)

Question: does the classifier get better with FunctionGemma as its teacher?
So far it only knew the generators' sentences.

- `gen_unlabeled.py`: 11,738 new sentences, German and English, from a fresh
  Claude session per request that knows neither templates nor test sets: 32
  commands and six kinds of talk not meant for the robot, in eleven styles.
  Sentences equal to a test sentence are left out.
- `label.py`: FunctionGemma (de-round9, en-round4) answers each sentence
  eight times at temperature 1; the shares are the soft label.
- `train.py --distill ... --labels teacher|topic|mixed`: the teacher's labels,
  the topic the sentence was written for (no teacher), or the topic for talk
  and the teacher for commands where both agree.

`evaluate.py`, now with FRESH4/FRESH5 (372 commands):

| labels of the new sentences | commands hit | wrong moves |
|---|---|---|
| none (first model) | 292 (78 %) | 46 |
| teacher | 316 (85 %) | 70 |
| mixed | 313 (84 %) | 48 |
| **topic** | **321 (86 %)** | 50 |

**The gain comes from the new sentences, not from the teacher.** Teacher and
topic differ by five commands, which is noise. The teacher itself is poor at
talk not meant for it (German topics 29-63 % recognized as "no command",
English 7-43 %) and hands that on: 70 wrong moves. All three make a few more
wrong moves on `chatter_vosk` than the first model (29 -> 34-49): the new
talk is clean text, not what Vosk makes of it. The wake word is in front of
that on the robot.

`voice_test.py` lets a voice speak the test commands and the robot's Vosk hear
them; `compare.py` gives the same transcripts to teacher and students. With the
speaker's cloned voice (`../voiceclone/`, de3 epoch 4, en2 epoch 9), German and
English together, 345 commands and 56 sentences without one:

| | typed: hit | typed: wrong | spoken: hit | spoken: wrong |
|---|---|---|---|---|
| first model | 266 | 9 | 238 | 24 |
| teacher | 290 | 8 | 257 | 28 |
| mixed | 286 | 6 | 249 | 28 |
| topic | 295 | 7 | 257 | 34 |
| FunctionGemma, int8 | 317 | 23 | 265 | 67 |

Heard through Vosk, the students are close to FunctionGemma and make about half
as many wrong calls. Synthetic speech; a decision needs real recordings.

In the Microduck's own system (VM on a Mac mini, all services except MCP, limit
450 MB, the eight commands in the cloned voice): 8 of 8 understood and carried
out with every model, control loop at 50 Hz, 543 MB left, nothing killed. The
new models are 3.6 MB instead of 2 MB; the agent's memory stays at 48 MB, load
0.23 s, below 3 ms per request. From transcript to movement command about 0.1 s.
With half the CPU Vosk takes 0.23-0.46 s per sentence (the first 1.1 s) instead
of 0.07-0.17 s (0.4 s).

A model trained on the teacher's labels is a derivative of Gemma under its
terms; the topic model is not. **`services/agent/intent.npz` is the topic model**
since 2026-12-28. `gen_unlabeled.py` asks a language model, so a new run gives
other sentences and slightly other numbers.

## Hugging Face

Published (public, GPL-3.0): https://huggingface.co/zutherb/picrawler-intent.
`huggingface/` holds its model card and standalone script. The robot keeps using
the file in this repository, so that the model always fits
`services/agent/intent.py`; after a retraining, upload `intent.npz` again. Published is still the first
model; the card in `huggingface/` already describes the second one. Order: tag
the published state `v1`, test the new model on real recordings, then upload
model and card and tag them `v2`.

## Behaviour changes on a Pi 4

- "such die Katze" turns in place until the cat is seen (`search`), as
  FunctionGemma does. It used to start the room-wide `search_object`
  mission. "Durchsuch das Zimmer nach der Katze" still starts the mission.
- Unsure requests and chatter get "Das habe ich nicht verstanden." instead
  of a keyword guess.
- `[intent] model = ""` in agent.toml switches back to the keyword rules.
