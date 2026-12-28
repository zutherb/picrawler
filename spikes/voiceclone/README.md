# Voice clone for ASR tests (Piper fine-tune)

A Piper voice that sounds like one real speaker, to generate test audio
for the robot's speech recognition (Vosk + grammar) in that speaker's
voice. Evaluation only: the voice never runs on the robot, and a voice
model of a person is not published (not in git, not on Hugging Face).
Decisions about the recognizer still rest on real recordings
(`spikes/functiongemma/record_commands.py`); synthetic voices once gave the
opposite ranking.

## Data: the speaker's own talks

1. `transcribe.py`: Whisper large-v3 (MLX, Mac) with word times.
2. `prepare.py`: segments of 1-15 s that Whisper was sure about, cut at
   the word times; only the main speaker (Resemblyzer similarity to the
   talk's mean voice >= 0.75); 22050 Hz, LJSpeech-style `metadata.csv`.
3. `verify.py`: every clip transcribed again, kept only at a character
   error rate <= 0.08 and 6-22 letters per second (text from the
   neighbouring segment, words cut off at the edges).
4. `denoise.py`: DeepFilterNet (48 kHz inside), back to 22050 Hz.

Three talks (one English, two German) gave 769 German clips (72 min)
after step 2, 324 (32 min) after step 3; English 450 -> 220 (25 min).

## Data: read sentences

`record.py` shows the 150 sentences of `sentences_de.txt` one by one in the
browser and writes one WAV each plus `metadata.csv` to
`~/voiceclone-recordings/de` (outside the repository). They are written the
way people talk, with the robot's commands in between; not trained with yet.

## Training (Strix Halo, ROCm)

`Dockerfile` builds `piper-train:rocm` (piper1-gpl with `[train]`) on a
ROCm PyTorch image; `train_voice.sh` warm-starts from the Thorsten medium
checkpoint (rhasspy/piper-checkpoints, a dataset repo) at batch 32,
about 45 s per epoch for 324 clips.

A plain fine-tune turns into babble after the first epoch (8 steps), with
the raw talk audio and with the cleaned set alike, while a control run
(Thorsten fine-tuned on the same sentences in Thorsten's own synthesized
voice) stays clear (val_mos 3.1-3.4 vs 1.3). The weights move no more
than in the control; what breaks is the duration predictor: every phoneme
gets about one frame, so `--length-scale` no longer changes the length.
Presumably the alignment of a new voice against the base model's prior is
wrong at first and the durations learn that.

`train_frozen.py` (`FREEZE=enc_p,dp`) freezes the text encoder and the
duration predictor: pronunciation and timing stay the base voice's, only
flow, posterior encoder and decoder learn the sound. Intelligible from
epoch 0 on.

## Evaluation

`eval_voice.py`: 60 robot sentences from the German grammar, Whisper word
error rate, how often "roboter" comes out first, and Resemblyzer
similarity to 60 of the speaker's real clips:

| voice | WER | "roboter" first | similarity |
|---|---|---|---|
| Thorsten (base) | 9.6 % | 57/60 | 0.65 |
| frozen fine-tune, epoch 4 | 12.2 % | 55/60 | 0.79 |
| frozen fine-tune, epoch 24 | 18.2 % | 49/60 | 0.81 |
| frozen fine-tune, epoch 43 | 19.4 % | 48/60 | 0.83 |
| frozen fine-tune, epoch 73 | 35.6 % | 34/60 | 0.83 |

Longer training buys no similarity after about 40 epochs but costs
intelligibility, so the run stopped at epoch 73; an early checkpoint
(epoch 4-24) is the useful test voice. Ready-made zero-shot cloners
(XTTS-v2, F5-TTS, Qwen3-TTS, Chatterbox) are the alternative for test
audio when the voice need not run on a Pi.

### English (en2, 2026-12-28)

The 220 cleaned English clips (25 min) on the Ryan medium checkpoint, 80
epochs, frozen as above. `EVAL_LANG=en`, 60 sentences of the English grammar:

| voice | WER | "robot" first | similarity |
|---|---|---|---|
| Ryan (base) | 7.7 % | 56/60 | 0.62 |
| epoch 3 | 9.5 % | 53/60 | 0.75 |
| epoch 9 | 7.9 % | 57/60 | 0.79 |
| epoch 38 | 8.1 % | 56/60 | 0.81 |
| epoch 79 | 9.1 % | 58/60 | 0.82 |

Unlike German, longer training costs little intelligibility here; epoch 9 to 38 is
the useful range.
`../intent/voice_test.py` uses both voices to test the command models.
