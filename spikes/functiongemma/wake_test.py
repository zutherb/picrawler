"""Vosk grammar with vs without wake-word sentences, on the Pi.

Piper says "Roboter, <command>" for the bench and FRESH sets, mixed with real
background noise from the robot's mic (/tmp/test-say.wav, 48 kHz, nobody
talking) at two speech levels; plus a real recording of "Roboter, steh auf"
(/tmp/test-say2.wav). Grammars: phrase_asr.py grammar --wake-prefix (plain)
and the default (wake) into /mnt/picrawler-data/bench/grammar-{plain,wake}.json.

    PICRAWLER_SRC=<checkout> python wake_test.py > results/phrases/wake-prefix-pi.json
"""
import json, os, sys, time, subprocess, tempfile, wave
import numpy as np
SRC = os.environ["PICRAWLER_SRC"]
sys.path[:0] = [SRC, os.path.join(SRC, "spikes/agent"), os.path.join(SRC, "spikes/functiongemma")]
from vosk import Model, KaldiRecognizer, SetLogLevel
from bench_agent import CASES
from fresh_cases import FRESH, FRESH2, FRESH3
from phrase_asr import normalize
from services.agent.agent import Agent
SetLogLevel(-1)
B = "/mnt/picrawler-data/bench"
model = Model("/var/lib/picrawler/speech/vosk-model-small-de-0.15")
grammars = {n: json.dumps(json.load(open("%s/grammar-%s.json" % (B, n))) + ["[unk]"], ensure_ascii=False)
            for n in ("plain", "wake")}
agent = Agent(lambda *a: None, [], world=object())

def load(path):
    w = wave.open(path); a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
    r = w.getframerate()
    if r == 48000: a = a[::3]
    elif r != 16000:
        idx = np.arange(0, len(a), r / 16000); a = np.interp(idx, np.arange(len(a)), a)
    return a

noise = load("/tmp/test-say.wav")
def rms_db(a): return 20 * np.log10(np.sqrt(np.mean((a / 32768) ** 2)) + 1e-9)

def recognize(g, pcm):
    t = time.monotonic()
    rec = KaldiRecognizer(model, 16000, grammars[g])
    rec.AcceptWaveform(pcm.astype(np.int16).tobytes())
    text = " ".join(json.loads(rec.FinalResult())["text"].replace("[unk]", " ").split())
    return text, time.monotonic() - t

cases = [t for t, *_ in CASES] + [t for t, *_ in FRESH + FRESH2 + FRESH3]
rng = np.random.default_rng(0)
res = {}
tmp = tempfile.mkdtemp()
clips = []
for i, text in enumerate(cases):
    p = os.path.join(tmp, "c.wav")
    subprocess.run(["/opt/picrawler/piper/piper", "--model", "/var/lib/picrawler/speech/de_DE-thorsten-medium.onnx",
                    "--output_file", p], input=("Roboter, " + text).encode(), check=True, capture_output=True)
    clips.append((text, load(p)))
for level in (-24, -32):
    for g in grammars:
        wake = exact = 0; times = []; misses = []
        for text, sp in clips:
            sp = sp * 10 ** ((level - rms_db(sp[np.abs(sp) > 300])) / 20)
            pad = np.zeros(8000)
            x = np.concatenate([pad, sp, pad])
            o = rng.integers(0, len(noise) - len(x)); x = x + noise[o:o + len(x)]
            heard, dt = recognize(g, np.clip(x, -32768, 32767)); times.append(dt)
            cmd = agent.strip_wake_word(heard)
            wake += cmd is not None
            ok = cmd is not None and cmd == normalize(text)
            exact += ok
            if cmd is None and len(misses) < 6: misses.append(heard)
        times.sort()
        res["%s %d dB" % (g, level)] = dict(wake="%d/%d" % (wake, len(clips)), exact_sentence="%d/%d" % (exact, len(clips)),
                                           median_s=round(times[len(times) // 2], 3), max_s=round(times[-1], 3), no_wake=misses)
        print(json.dumps({k: v for k, v in res.items()}, ensure_ascii=False)[-600:], file=sys.stderr, flush=True)
# the real recording, split at pauses
real = load("/tmp/test-say2.wav")
for g in grammars:
    t = time.monotonic()
    rec = KaldiRecognizer(model, 16000, grammars[g]); out = []
    b = real.astype(np.int16).tobytes()
    for k in range(0, len(b), 32000):
        if rec.AcceptWaveform(b[k:k + 32000]): out.append(json.loads(rec.Result())["text"])
    out.append(json.loads(rec.FinalResult())["text"])
    res["real recording " + g] = [o for o in out if o]
print(json.dumps(res, ensure_ascii=False, indent=1))
