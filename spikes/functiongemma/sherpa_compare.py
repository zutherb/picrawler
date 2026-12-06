"""sherpa-onnx on the recorded clips: German streaming zipformer (+hotwords) and Whisper small.

    python sherpa_compare.py <model> <cases.jsonl> <wav root> <out.jsonl> [hotwords.txt]
model: zip-de | whisper-small
"""
import json, os, sys, time, wave
import numpy as np
import sherpa_onnx
sys.path.insert(0, os.environ.get("PICRAWLER_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from services.agent.agent import Agent

HERE = os.path.dirname(os.path.abspath(__file__))
kind, cases, root, out_path = sys.argv[1:5]
hot = sys.argv[5] if len(sys.argv) > 5 else ""
T = int(os.environ.get("THREADS", "4"))
t0 = time.monotonic()
if kind == "zip-de":
    d = os.environ.get("ZIP_DE", os.path.join(HERE, "zip-de"))
    kw = dict(decoding_method="modified_beam_search", hotwords_file=hot, hotwords_score=2.0,
              modeling_unit="bpe", bpe_vocab=os.path.join(d, "bpe.vocab")) if hot else {}
    rec = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=os.path.join(d, "tokens.txt"), encoder=os.path.join(d, "encoder.int8.onnx"),
        decoder=os.path.join(d, "decoder.int8.onnx"), joiner=os.path.join(d, "joiner.int8.onnx"),
        num_threads=T, sample_rate=16000, feature_dim=80, **kw)
else:
    d = os.environ.get("WHISPER_SMALL", os.path.join(HERE, "sherpa-onnx-whisper-small"))
    rec = sherpa_onnx.OfflineRecognizer.from_whisper(
        encoder=os.path.join(d, "small-encoder.int8.onnx"), decoder=os.path.join(d, "small-decoder.int8.onnx"),
        tokens=os.path.join(d, "small-tokens.txt"), language="de", task="transcribe", num_threads=T)
print("load %.1f s" % (time.monotonic() - t0), file=sys.stderr)
agent = Agent(lambda *a: None, [], world=object())


def read(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768, w.getframerate()


def recognize(path):
    samples, rate = read(path)
    if kind == "zip-de":
        s = rec.create_stream()
        s.accept_waveform(rate, samples)
        s.accept_waveform(rate, np.zeros(int(0.66 * rate), dtype=np.float32))
        s.input_finished()
        while rec.is_ready(s):
            rec.decode_stream(s)
        return rec.get_result(s)
    s = rec.create_stream()
    s.accept_waveform(rate, samples)
    rec.decode_stream(s)
    return s.result.text


rows = [json.loads(l) for l in open(cases, encoding="utf-8")]
times = []
with open(out_path, "w", encoding="utf-8") as out:
    for r in rows:
        t = time.monotonic()
        text = recognize(os.path.join(root, r["wav"]))
        times.append(time.monotonic() - t)
        heard = " ".join(text.lower().replace(",", " ").replace(".", " ").replace("!", " ").replace("?", " ").split())
        command = agent.strip_wake_word(heard)
        print("%.2fs | %-40s | %s" % (times[-1], r["heard"][:40], heard), file=sys.stderr, flush=True)
        out.write(json.dumps(dict(r, heard=heard, command=command or None, asr="sherpa-" + kind + ("-hot" if hot else "")),
                             ensure_ascii=False) + "\n")
times.sort()
print(json.dumps({"model": kind, "hot": bool(hot), "clips": len(times), "median_s": round(times[len(times) // 2], 3),
                  "max_s": round(times[-1], 3)}))
