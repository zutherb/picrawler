#!/usr/bin/env python3
"""Synthetic clips for openWakeWord with every German Piper voice.

Writes 16 kHz mono WAVs into <out>/{positive,negative}_{train,test}/, the
layout openwakeword.train expects. Voices are split: the test sets use
voices (and Multilingual-LibriSpeech speakers) the training never heard,
so the test score says something about new voices.

Every voice file gets the same share, its speakers split it: the
multi-speaker MLS voice has hundreds of speakers and would otherwise make
almost every clip. Clips are trimmed to the speech; a positive with more
than MAX_SPEECH["positive"] s of speech is babble and is synthesized
again with less noise. The MLS voice (hundreds of speakers) speaks
gibberish, not German ("Roboter" -> Vosk hears "werfe seifert"), so it
only speaks negatives; says_roboter() guards any multi-speaker positive.

    python3 gen_clips.py --voices data/voices --out work/roboter --n-pos 20000 --n-neg 15000
"""
import argparse
import glob
import json
import os
import random
import sys
from multiprocessing import Pool

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phrases import CHATTER, CHATTER_TEST, CONFUSABLE, POSITIVE   # noqa: E402

TEST_VOICES = {"de_DE-kerstin-low", "de_DE-thorsten-high"}
MAX_SPEECH = {"positive": 2.0, "negative": 6.0}   # seconds after trimming
_voices = {}


def speakers(path):
    cfg = json.load(open(path + ".json"))
    return cfg.get("num_speakers", 1), cfg["audio"]["sample_rate"]


def plan(voice_dir, n_pos, n_neg, n_pos_test, n_neg_test, seed):
    rnd = random.Random(seed)
    train, test = {}, {}                   # voice file -> its speakers
    for path in sorted(glob.glob(os.path.join(voice_dir, "*.onnx"))):
        name = os.path.basename(path)[:-5]
        n, _ = speakers(path)
        for spk in range(n):
            # multi-speaker voices: every 5th speaker is a test voice
            is_test = name in TEST_VOICES or (n > 1 and spk % 5 == 4)
            (test if is_test else train).setdefault(path, []).append(spk if n > 1 else None)
    print("voices: %d files/%d speakers train, %d/%d test" % (len(train), sum(map(len, train.values())),
                                                             len(test), sum(map(len, test.values()))))
    jobs = []
    for split, voices, npos, nneg, chatter in (("train", train, n_pos, n_neg, CHATTER),
                                                ("test", test, n_pos_test, n_neg_test, CHATTER + CHATTER_TEST)):
        for kind, count, texts in (("positive", npos, POSITIVE), ("negative", nneg, None)):
            for i in range(count):
                if texts is None:
                    text = rnd.choice(CONFUSABLE) if rnd.random() < 0.6 else rnd.choice(chatter)
                else:
                    text = rnd.choice(texts)
                # the MLS voice speaks gibberish with every speaker (Vosk hears "Roboter"
                # as "werfe seifert"): negatives only, where it does no harm
                path = rnd.choice([v for v in sorted(voices) if kind == "negative" or len(voices[v]) == 1])
                spk = rnd.choice(voices[path])
                # the MLS voice (many speakers, trained on noisy audiobooks) babbles at high noise
                noise = rnd.uniform(0.2, 0.5) if spk is not None else rnd.uniform(0.4, 1.0)
                jobs.append({"out": "%s_%s/%06d.wav" % (kind, split, i), "text": text, "voice": path, "speaker": spk,
                             "length": rnd.uniform(0.75, 1.35), "noise": noise,
                             "noise_w": rnd.uniform(0.5, 1.0),
                             # played 0.88-1.14x: pitch and tempo move together, more "speakers"
                             "speed": rnd.uniform(0.88, 1.14)})
    return jobs


def synth(job, out_dir):
    from piper import PiperVoice, SynthesisConfig
    dest = os.path.join(out_dir, job["out"])
    if os.path.exists(dest):
        return
    if job["voice"] not in _voices:
        import onnxruntime
        voice = PiperVoice.load(job["voice"])
        # one thread per worker: Piper's default session takes every core, and
        # 24 workers x 32 threads drove the Strix to a load of 356
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        voice.session = onnxruntime.InferenceSession(job["voice"], sess_options=opts,
                                                     providers=["CPUExecutionProvider"])
        _voices[job["voice"]] = (voice, speakers(job["voice"])[1])
    voice, rate = _voices[job["voice"]]
    cfg = SynthesisConfig(speaker_id=job["speaker"], length_scale=job["length"], noise_scale=job["noise"],
                          noise_w_scale=job["noise_w"])
    limit = MAX_SPEECH[job["out"].split("_")[0]]
    for attempt in range(4):
        audio = np.concatenate([np.frombuffer(c.audio_int16_bytes, np.int16)
                                for c in voice.synthesize(job["text"], cfg)])
        audio = resample_poly(audio.astype(np.float32), 16000, rate) if rate != 16000 else audio.astype(np.float32)
        audio = np.interp(np.arange(0, len(audio) - 1, job.get("speed", 1.0)), np.arange(len(audio)), audio)
        audio = trim(audio)
        if len(audio) <= limit * 16000 and (job["speaker"] is None or not job["out"].startswith("positive")
                                            or says_roboter(audio)):
            break
        cfg.noise_scale, cfg.noise_w_scale = cfg.noise_scale * 0.5, cfg.noise_w_scale * 0.7
    else:
        print("babble %s (%.1f s), dropped" % (job["out"], len(audio) / 16000), flush=True)
        return
    sf.write(dest, np.clip(audio, -32768, 32767).astype(np.int16), 16000, subtype="PCM_16")


VOSK = os.environ.get("VOSK_MODEL", "/opt/vosk/vosk-model-small-de-0.15")
_vosk = []


def says_roboter(audio):
    """Does Vosk (free recognition, no grammar) hear a word close to "Roboter"?"""
    import difflib
    from vosk import KaldiRecognizer, Model, SetLogLevel
    if not _vosk:
        SetLogLevel(-1)
        _vosk.append(Model(VOSK))
    rec = KaldiRecognizer(_vosk[0], 16000)
    pcm = np.clip(np.concatenate([np.zeros(4000), audio, np.zeros(4000)]), -32768, 32767).astype(np.int16)
    rec.AcceptWaveform(pcm.tobytes())
    words = json.loads(rec.FinalResult()).get("text", "").split()
    return any(difflib.SequenceMatcher(None, w, "roboter").ratio() >= 0.75 for w in words)


def trim(audio, pad=0.1):
    """Cut leading/trailing silence, keep pad s around the speech."""
    win = 400
    n = len(audio) // win
    if n == 0:
        return audio
    peak = np.abs(audio[:n * win]).reshape(n, win).max(1)
    on = np.nonzero(peak > 0.05 * peak.max())[0]
    a, b = on[0] * win, (on[-1] + 1) * win
    p = int(pad * 16000)
    return audio[max(0, a - p):min(len(audio), b + p)]


def _run(args):
    job, out_dir = args
    try:
        synth(job, out_dir)
    except Exception as e:                # one bad text must not stop 40k clips
        print("failed %s: %s" % (job["out"], e), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--voices", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n-pos", type=int, default=20000)
    p.add_argument("--n-neg", type=int, default=15000)
    p.add_argument("--n-pos-test", type=int, default=1500)
    p.add_argument("--n-neg-test", type=int, default=1500)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args()
    for d in ("positive_train", "positive_test", "negative_train", "negative_test"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    jobs = plan(args.voices, args.n_pos, args.n_neg, args.n_pos_test, args.n_neg_test, args.seed)
    with open(os.path.join(args.out, "clips.jsonl"), "w", encoding="utf-8") as fh:
        for j in jobs:
            fh.write(json.dumps(j, ensure_ascii=False) + "\n")
    with Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(_run, [(j, args.out) for j in jobs], chunksize=64)):
            if i % 2000 == 0:
                print("%d/%d" % (i, len(jobs)), flush=True)
    print("done: %d clips" % len(jobs))


if __name__ == "__main__":
    main()
