# Wake word "Roboter" (openWakeWord)

Trains an openWakeWord model on the Strix (`strix_night.sh`, `sweep.sh`,
Docker image from `Dockerfile`) from Piper voices (`gen_clips.py`), the
user's own recordings (`real_clips.py`) and servo noise (`stretch_noise.py`),
and evaluates it on held-out sessions (`test_sessions.txt`, `eval_wake.py`).
Models are trained on a real voice: `models/` is not committed. The speech
sensor runs the model (`services/sensor_speech/wake.py`); Ansible copies it
from `models/` (`picrawler_wake_model_src`).

## Results (Pi USB microphone, held-out test, 2026-12-14)

50 calls, 24 similar words, 65 min of room sound; `results/test2-*.json`.

| model | alone, t=0.5 | + Vosk, t=0.02 | + Vosk, servo noise 5 dB | similar words |
|---|---|---|---|---|
| v2 (32 units, 50k steps) | 14/50 | 41/50 | 22/50 | 0/24 |
| l64, 50k steps | 24/50 | 42/50 | – | 0/24 |
| l128, 50k steps | 28/50 | 42/50 | – | 0/24 |
| **l128, 150k steps** (deployed) | 35/50 | **43/50** | **28/50** | 0/24 |

The only wakes in the room sound were a real "Roboter irgendwann" said in it.
Alone (no Vosk) l128-s150000 found 37/50 under servo noise: Vosk rejects
some calls in noise.

Live on the Pi 4 (arecord, two-stage, t=0.02): 8 of 8 calls near, from 2-3 m,
quiet and turned away; one candidate in 4 min of talk, rejected by Vosk.
About 20 % of one core, Vosk 0.2 s per candidate.

Noise filters do not help (`denoise.py`): the servo noise comes in bursts
(16-28 dB swing), so a noise-floor subtraction lags it (v2 at 5 dB: 30 vs 31
of 50), and DeepFilterNet changes the voice too much for the model (28 vs 41
of 50 without noise). Training on the noise does help.

## Labelled utterances from the Speech page (2026-12-19)

`real_clips.py --labels` adds them to the training. 14 calls and 113 noise
utterances on top of the 341 real takes, two runs of l128, 150k steps: no gain
beyond chance, so the deployed model stays. Two-stage, t=0.02:

| model | 10 later calls | held-out test | + servo noise 5 dB |
|---|---|---|---|
| deployed | 8/10 | 43/50 | 30/50 |
| with labels, run 1 | 9/10 | 44/50 | 30/50 |
| with labels, run 2 | 9/10 | 43/50 | 28/50 |

More calls are what is missing (distance, quiet, other speakers), not more noise.
