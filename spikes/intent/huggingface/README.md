---
license: gpl-3.0
language: [de, en]
library_name: numpy
pipeline_tag: text-classification
tags: [intent-classification, robotics, voice-commands, raspberry-pi, edge-ai]
---

# PiCrawler intent classifier

A 2 MB linear model that turns short spoken commands for a four-legged robot
(SunFounder PiCrawler) into one of 34 classes, in German and English. It runs
with numpy alone: 0.4 ms per request on a Raspberry Pi 4, 0.6 s to load.

It exists because the Pi 4 cannot run the project's fine-tuned language model,
[picrawler-functiongemma](https://huggingface.co/zutherb/picrawler-functiongemma):
LiteRT-LM needs ARMv8 AES instructions, which the Pi 4 lacks. On a Pi 5 use that one.

- Project (robot code, training and evaluation):
  https://github.com/zutherb/picrawler, the training lives in
  [`spikes/intent`](https://github.com/zutherb/picrawler/tree/master/spikes/intent)
- Author: Bernd Zuther, https://bernd-zuther.de

## Use

```bash
hf download zutherb/picrawler-intent --local-dir picrawler-intent && cd picrawler-intent
python intent_model.py "geh zwei Schritte vor"      # walk_forward
```

```python
from intent_model import IntentModel
model = IntentModel("intent.npz")
model.predict("turn a bit to the left")             # [("turn_left", 0.99), ...]
```

Act only from a probability of 0.6 on, and look for "stop" yourself first: on
the robot a stop word never waits for a model. The model only names the
command. Free values (how many steps, which object, which room, the numbers)
are taken from the text by rules in
[`services/agent/intent.py`](https://github.com/zutherb/picrawler/blob/master/services/agent/intent.py),
which also splits sequences ("... und dann ...") and refuses negated commands.
The results below are for the model with these rules.

## Classes

`walk_forward`, `walk_backward`, `turn_left`, `turn_right`, `stop`,
`action:` `sit`, `stand`, `wave`, `dance`, `push up`, `look left`, `look right`,
`look up`, `look down`; `look`, `distance`, `search`, `search_object`, `follow`,
`come_here`, `scan_surroundings`, `patrol`, `explore_room`, `explore_home`,
`go_to_room`, `name_room`, `list_rooms`, `calibrate_step`, `cancel_mission`;
`calculate`, `time_time`, `time_date`, `weather`; and `none` for everything else.

## How it works

Words, word pairs and 2- to 5-character pieces of every word are hashed (crc32)
into 65536 buckets; multinomial logistic regression (scikit-learn, C = 10) on the
length-normalized counts. The character pieces make it tolerant of slips of the
speech recognizer. `intent.npz` holds `weights` (65536 x 34, float16), `bias`,
`classes` and `bits`, no pickled objects.

## Training data

33,532 short texts (21,378 German, 12,154 English), all made up: templates,
phrasings written by Claude, transcripts of synthetic voices, and about 200
hand-written everyday sentences as `none`. No recordings of people. The data is
not part of this repository; its generators are in the project.

## Results

Against the robot's older keyword rules, on test sentences worded separately
from the training data. A hit is the right command with the right values.

| set | keyword rules | this model |
|---|---|---|
| German, typed | 43/154 | 128/154 |
| English, typed | 45/131 | 104/131 |
| German, one real speaker through Vosk | 12/27 | 26/27 |
| **all** | **100/312 (32 %)** | **258/312 (83 %)** |
| wrong movements, all sets | 114 | 42 |

Six of the 312 are plain commands that the generators also happen to produce
("Tanz", "Was siehst du", "Stop!"), five of them in the spoken set. Without those
five the spoken set is 21/22, against 10/22 for the keyword rules.

## Limits

- 36 of the 42 wrong movements come from everyday talk that was not meant for the
  robot. Put a wake word in front.
- The real speech is one speaker and 27 commands: a hint, not a proof.
- The robot's later actions `nod`, `shake head` and `excited` are not in it.
- It knows this robot's commands only and does not hold a conversation.
