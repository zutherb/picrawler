"""Score Piper voices on 60 robot sentences from the German Vosk grammar:
Whisper word error rate, how often "roboter" comes out first, and speaker
similarity (Resemblyzer) to the real voice's clips.

    .venv-voice/bin/python eval_voice.py work/de-final work/evalvoice model.onnx [...]"""
import glob, json, os, random, subprocess, sys
import numpy as np
import mlx_whisper
from resemblyzer import VoiceEncoder, preprocess_wav

HERE = os.path.dirname(os.path.abspath(__file__))
GRAMMAR = os.path.join(HERE, "..", "..", "services", "sensor_speech", "vosk_grammar_de.json")
PIPER = os.path.join(os.path.dirname(sys.executable), "piper")
r = random.Random(7)
sents = r.sample([s for s in json.load(open(GRAMMAR)) if s.startswith("roboter ") and len(s.split()) >= 3], 60)

def norm(t):
    return "".join(c if c.isalpha() or c == " " else " " for c in t.lower()).split()

def wer(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, a in enumerate(ref, 1):
        p, d[0] = d[0], i
        for j, b in enumerate(hyp, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a != b))
    return d[-1]

enc = VoiceEncoder(verbose=False)
real = sorted(glob.glob(sys.argv[1] + "/wavs/*.wav")); random.Random(0).shuffle(real)
ref = enc.embed_speaker([preprocess_wav(p) for p in real[:60]])
for model in sys.argv[3:]:
    name = os.path.basename(model)[:-5]; out = os.path.join(sys.argv[2], name); os.makedirs(out, exist_ok=True)
    errs = words = wake = 0; sims = []
    for i, s in enumerate(sents):
        wav = os.path.join(out, "%02d.wav" % i)
        if not os.path.exists(wav):
            subprocess.run([PIPER, "-m", model, "-f", wav], input=s.encode(), capture_output=True)
        hyp = norm(mlx_whisper.transcribe(wav, path_or_hf_repo="mlx-community/whisper-large-v3-mlx", language="de")["text"])
        rw = norm(s); errs += wer(rw, hyp); words += len(rw); wake += bool(hyp) and hyp[0] == "roboter"
        sims.append(float(np.dot(ref, enc.embed_utterance(preprocess_wav(wav)))))
    print("%-28s WER %5.1f%%  wake %2d/%d  sim %.3f" % (name, 100.0 * errs / words, wake, len(sents), np.mean(sims)), flush=True)
