"""Wake word "Roboter": an openWakeWord model proposes, Vosk confirms.

The model (spikes/wakeword, trained on the Strix) runs on every 80 ms of
audio through the same three ONNX stages as openWakeWord 0.6 (mel
spectrogram, Google's speech embedding, our classifier), with
onnxruntime only: the openwakeword package pulls in tflite-runtime,
requests and tqdm, which the Pi does not need. Scores match the package's
streaming predict() exactly (checked on 10 Pi takes, 2026-12-14).

A score at or above `threshold` (0.02, low) is checked by Vosk with the
grammar ["roboter", "[unk]"] on the last 2 s plus 0.4 s after it: on the
held-out test (Pi microphone, 2026-12-14) 43 of 50 calls woke it, 0 of 24
similar words and no false wake in 65 min of room sound, besides a real
"Roboter" said in it.

    arecord -q -D plughw:1 -f S16_LE -r 16000 -c 1 -t raw | \\
        python3 -m services.sensor_speech.wake --model roboter.onnx --resources DIR [--vosk-model DIR]

prints the scores and wakes live (hardware test).
"""
import collections
import json
import os
import time

import numpy as np

RATE = 16000
CHUNK = 1280                 # 80 ms: one embedding and one score
MEL_CONTEXT = 160 * 3        # samples before a chunk the mel model needs
MEL_WINDOW = 76              # mel frames per embedding
FEATURES = 16                # embeddings per score
WARMUP = 5                   # openWakeWord's first scores are zeroed too


class WakeModel:
    """openWakeWord's streaming feature pipeline plus one classifier, onnxruntime only.

    feed(int16 samples) -> list of scores, one per complete 80 ms chunk.
    """

    def __init__(self, model_path, melspec_path, embedding_path, threads=1):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = threads
        providers = ["CPUExecutionProvider"]
        self.mel = ort.InferenceSession(melspec_path, sess_options=opts, providers=providers)
        self.emb = ort.InferenceSession(embedding_path, sess_options=opts, providers=providers)
        self.clf = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
        self.clf_input = self.clf.get_inputs()[0].name
        self.reset()

    def _melspec(self, x):
        spec = np.squeeze(self.mel.run(None, {"input": x.astype(np.float32)[None, :]})[0])
        return spec / 10 + 2

    def _embed(self, windows):
        return self.emb.run(None, {"input_1": windows.astype(np.float32)[..., None]})[0].reshape(len(windows), -1)

    def reset(self):
        self.pending = np.zeros(0, np.int16)
        self.raw = np.zeros(0, np.int16)
        self.mels = np.ones((MEL_WINDOW, 32), np.float32)
        # like openWakeWord: the first features come from noise, not silence
        noise = np.random.default_rng(0).integers(-1000, 1000, RATE * 4).astype(np.int16)
        spec = self._melspec(noise)
        windows = np.array([spec[i:i + MEL_WINDOW] for i in range(0, len(spec) - MEL_WINDOW + 1, 8)])
        self.features = self._embed(windows)[-FEATURES:]
        self.chunks = 0

    def feed(self, samples):
        x = np.concatenate([self.pending, np.asarray(samples, np.int16)])
        scores = []
        n = len(x) // CHUNK * CHUNK
        for i in range(0, n, CHUNK):
            chunk = x[i:i + CHUNK]
            self.raw = np.concatenate([self.raw, chunk])[-(CHUNK + MEL_CONTEXT):]
            self.mels = np.vstack([self.mels, self._melspec(self.raw)])[-MEL_WINDOW:]
            self.features = np.vstack([self.features, self._embed(self.mels[None])])[-FEATURES:]
            self.chunks += 1
            score = float(np.ravel(self.clf.run(None, {self.clf_input: self.features[None]})[0])[0])
            scores.append(score if self.chunks > WARMUP else 0.0)
        self.pending = x[n:]
        return scores


class VoskConfirm:
    """True if Vosk, allowed only `word` or nothing, hears the word in the window."""

    def __init__(self, model, word="roboter", peak=0.5):
        from vosk import Model, SetLogLevel
        SetLogLevel(-1)
        self.model = Model(model) if isinstance(model, str) else model
        self.word, self.peak = word, peak

    def __call__(self, samples):
        from vosk import KaldiRecognizer
        from .audio import normalize
        rec = KaldiRecognizer(self.model, RATE, json.dumps([self.word, "[unk]"]))
        rec.AcceptWaveform(normalize(np.asarray(samples, np.int16).tobytes(), self.peak))
        return self.word in json.loads(rec.FinalResult()).get("text", "").split()


Wake = collections.namedtuple("Wake", "score at_s confirmed")


class WakeWord:
    """Scores audio, asks `confirm` about candidates, reports wakes.

    Time is counted in samples fed, so the logic needs no clock (tests).
    feed() returns a list of Wake (confirmed or rejected candidates).
    """

    def __init__(self, scores, confirm=None, threshold=0.02, cooldown_s=2.0, before_s=2.0, after_s=0.4, retry_s=0.5):
        self.scores, self.confirm = scores, confirm
        self.threshold = threshold
        self.cooldown, self.retry = int(cooldown_s * RATE), int(retry_s * RATE)
        self.before, self.after = int(before_s * RATE), int(after_s * RATE)
        self.ring = np.zeros(0, np.int16)   # the last samples received
        self.received = 0               # samples fed so far
        self.scored = 0                 # of them, in complete 80 ms chunks
        self.last_wake = self.last_check = -10 ** 12
        self.candidate = None           # (score, sample index where its chunk ends)
        self.best = 0.0                 # highest score since the last take_best()

    def take_best(self):
        best, self.best = self.best, 0.0
        return best

    def feed(self, samples):
        """int16 samples or raw 16-bit PCM bytes, any length."""
        samples = np.frombuffer(samples, np.int16) if isinstance(samples, (bytes, bytearray)) \
            else np.asarray(samples, np.int16)
        self.received += len(samples)
        self.ring = np.concatenate([self.ring, samples])[-(self.before + self.after + 2 * CHUNK):]
        for score in self.scores(samples):
            self.scored += CHUNK
            self.best = max(self.best, score)
            if (self.candidate is None and score >= self.threshold
                    and self.scored - self.last_wake > self.cooldown and self.scored - self.last_check > self.retry):
                self.candidate = (score, self.scored)
        if self.candidate is None:
            return []
        score, end = self.candidate
        if self.confirm is not None and self.received - end < self.after:
            return []                   # wait for the rest of the word
        self.candidate = None
        self.last_check = end
        ok = True
        if self.confirm is not None:
            first = self.received - len(self.ring)          # sample index of ring[0]
            ok = bool(self.confirm(self.ring[max(0, end - self.before - first):end + self.after - first]))
        if ok:
            self.last_wake = end
        return [Wake(round(score, 3), round(end / RATE, 2), ok)]


def load(settings):
    """WakeWord from [sensor] wake_model (+ wake_resources, the directory of
    openWakeWord's melspectrogram.onnx and embedding_model.onnx, default the
    model's), wake_vosk_model (confirms; without it the score alone decides)
    and wake_threshold (default 0.02 with Vosk, 0.5 without)."""
    path = settings["wake_model"]
    resources = settings.get("wake_resources") or os.path.dirname(path)
    model = WakeModel(path, os.path.join(resources, "melspectrogram.onnx"),
                      os.path.join(resources, "embedding_model.onnx"))
    confirm = VoskConfirm(settings["wake_vosk_model"]) if settings.get("wake_vosk_model") else None
    return WakeWord(model.feed, confirm, float(settings.get("wake_threshold", 0.02 if confirm else 0.5)))


def main():
    import argparse
    import sys
    p = argparse.ArgumentParser(description="live wake-word test: raw 16 kHz mono S16_LE on stdin")
    p.add_argument("--model", required=True)
    p.add_argument("--resources", required=True, help="directory with melspectrogram.onnx and embedding_model.onnx")
    p.add_argument("--vosk-model", help="Vosk model directory: confirm candidates (two-stage)")
    p.add_argument("--threshold", type=float, default=0.02)
    p.add_argument("--show", type=float, default=0.01, help="print scores from this value up")
    a = p.parse_args()
    model = WakeModel(a.model, a.resources + "/melspectrogram.onnx", a.resources + "/embedding_model.onnx")
    wake = WakeWord(model.feed, VoskConfirm(a.vosk_model) if a.vosk_model else None, a.threshold)
    busy, audio_s, t0, last_report = 0.0, 0.0, time.monotonic(), time.monotonic()
    print("listening, threshold %.2f%s" % (a.threshold, ", Vosk confirms" if a.vosk_model else ""), flush=True)
    while True:
        data = sys.stdin.buffer.read(CHUNK * 2)
        if not data:
            break
        started = time.process_time()
        wakes = wake.feed(np.frombuffer(data, np.int16))
        busy += time.process_time() - started
        audio_s += len(data) / 2 / RATE
        best = wake.best
        if best >= a.show:
            print("  score %.3f" % best, flush=True)
            wake.take_best()
        for w in wakes:
            print("%s  %s (score %.2f)" % (time.strftime("%H:%M:%S"),
                                          "WAKE  Roboter!" if w.confirmed else "candidate, Vosk said no", w.score),
                  flush=True)
        if time.monotonic() - last_report > 30:
            print("-- CPU %.1f %% of one core for %.0f s of audio" % (100 * busy / audio_s, audio_s), flush=True)
            last_report = time.monotonic()


if __name__ == "__main__":
    main()
