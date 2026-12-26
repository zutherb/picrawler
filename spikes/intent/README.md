# Intent classifier for the Pi 4

The Pi 4 cannot run FunctionGemma: LiteRT-LM needs the ARMv8 AES
instructions, which the Pi 4's Cortex-A72 lacks. Until now it understood
speech with the keyword rules only (`KeywordBrain`). This spike trains a
small linear classifier that sits in front of those rules
(`services/agent/intent.py`, `IntentBrain`).

- **Features:** words, word pairs and character 2-5-grams, hashed (crc32)
  into 2^16 buckets. The same `hashed()` runs on the Mac and the Pi.
- **Model:** logistic regression (scikit-learn), stored as float16 weights in
  `services/agent/intent.npz` (2 MB). On the Pi it needs numpy only.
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
.venv/bin/python train.py                        # work/intent.npz, ~40 s on the Mac
.venv/bin/python evaluate.py --no-fallback >| work/eval.json
cp work/intent.npz ../../services/agent/intent.npz
```

## Results (2026-12-14)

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

## Hugging Face

Published (public, GPL-3.0): https://huggingface.co/zutherb/picrawler-intent.
`huggingface/` holds its model card and standalone script. The robot keeps using
the file in this repository, so that the model always fits
`services/agent/intent.py`; after a retraining, upload `intent.npz` again.

## Behaviour changes on a Pi 4

- "such die Katze" turns in place until the cat is seen (`search`), as
  FunctionGemma does. It used to start the room-wide `search_object`
  mission. "Durchsuch das Zimmer nach der Katze" still starts the mission.
- Unsure requests and chatter get "Das habe ich nicht verstanden." instead
  of a keyword guess.
- `[intent] model = ""` in agent.toml switches back to the keyword rules.
