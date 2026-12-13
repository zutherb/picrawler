#!/usr/bin/env python3
"""The robot's speech -> command chain on the Mac, without the robot.

Uses the services' own code: the speech sensor's high-pass and utterance
detector, VoskAsr with the shipped sentence grammar, the agent (wake word
rule, stop fast path, mission phrases, keyword fallback) and
FunctionGemmaBrain on a .litertlm through LiteRT-LM, as on the Pi. The
body is the test suite's fake (tests/test_agent.make_world): every
movement "succeeds" at once and is only printed. Nothing is published.

    # live from the Jabra (or another microphone), Ctrl-C ends
    .venv-litert/bin/python live_test.py --model work/de-round7/litertlm/<file>.litertlm
    # replay recordings of record_commands.py and score them
    .venv-litert/bin/python live_test.py --model ... --replay work/voice/20261212-155203.jsonl [more.jsonl]

Needs .venv-litert with vosk and numpy (uv pip install vosk numpy) and
ffmpeg for the live microphone; --wake needs openwakeword and onnxruntime.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path[:0] = [ROOT, os.path.join(HERE, "..", "agent")]

from bench_agent import score  # noqa: E402
from services.agent.agent import CANCEL_MISSION, STOP_WORDS, Agent  # noqa: E402
from services.agent.brains import BrainUnavailable, KeywordBrain  # noqa: E402
from services.agent.functiongemma import FunctionGemmaBrain  # noqa: E402
from services.agent.info import Weather  # noqa: E402
from services.agent.missions import MissionRunner  # noqa: E402
from services.agent.tools import build_tools  # noqa: E402
from services.sensor_speech.asr import VoskAsr, load_words  # noqa: E402
from services.sensor_speech.audio import FRAME_BYTES, HighPass, UtteranceDetector, rms, to_wav  # noqa: E402
from tests.test_agent import make_world  # noqa: E402

GRAMMAR = {"de": "vosk_grammar_de.json", "en": "vosk_grammar_en.json"}
VOSK = {"de": "vosk-model-small-de-0.15", "en": "vosk-model-small-en-us-0.15"}
MOVES = ("walk", "turn", "do_action")


def record_calls(tools, calls):
    """Each tool also appends (name, args) to `calls`; LiteRT-LM reads the
    name, docstring and annotations, so those are kept."""
    out = []
    for fn in tools:
        def wrapper(*args, _fn=fn, **kwargs):
            names = list(_fn.__annotations__)[:len(args)]
            calls.append((_fn.__name__, dict(zip(names, args), **kwargs)))
            return _fn(*args, **kwargs)
        wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
        wrapper.__annotations__ = dict(fn.__annotations__)
        wrapper.__wrapped__ = fn
        out.append(wrapper)
    return out


class Chain:
    """Speech text -> agent -> (reply, brain, calls), like services/agent."""

    def __init__(self, model, language, min_score):
        self.body, self.world, _ = make_world()
        self.world.on_message("sensor/ultrasonic/distance", {"cm": 120})
        self.world.on_message("map/rooms", {"rooms": [{"name": n} for n in ("Küche", "Wohnzimmer", "Bad", "Flur")],
                                            "usable": True})
        runner = MissionRunner(self.world.send_goal, self.world.take_outcome, lambda reason: self.world.stop(reason),
                               language=language)
        self.calls = []
        tools = record_calls(build_tools(self.world, runner=runner, language=lambda: language,
                                                weather=Weather(auto=True)), self.calls)
        keywords = KeywordBrain(tools, language)
        brain = FunctionGemmaBrain(model, tools, cache_dir="/tmp/fg-cache", missions=True, info=True,
                                   language=language, min_score=min_score)
        self.agent = Agent(lambda *a: None, [brain, keywords], {"language": language}, world=self.world,
                           runner=runner, fast_path=keywords.mission)
        self.brain = brain

    def __call__(self, heard, listening=False):
        """What the agent does with a transcript: None if it was not for us.
        listening: as after a bare wake word, the whole text is the command."""
        command = self.agent.strip_wake_word(heard)
        if command is None and listening and heard.strip():
            command = heard
        if command is None:
            return None
        del self.calls[:]
        if STOP_WORDS.search(command):
            self.world.stop("voice")
            return {"command": command, "reply": "(stop)", "brain": "fast path", "calls": [("stop", {})]}
        cancelled = self.agent.runner.cancel("new request")
        if CANCEL_MISSION.search(command):            # as Agent.handle: before any brain
            return {"command": command, "reply": "(mission cancelled)" if cancelled else "(no mission)",
                    "brain": "fast path", "calls": [("cancel_mission", {})]}
        t = time.time()
        reply, used = self.agent.think(command)
        return {"command": command, "reply": reply, "brain": used, "calls": list(self.calls),
                "score": self.brain.last_score, "invalid": self.brain.last_invalid, "s": time.time() - t}


def show(heard, conf, asr_s, out):
    print("  gehört: %r  (Vosk %.2fs%s)" % (heard, asr_s, "" if conf is None else ", conf %.2f" % conf), flush=True)
    if out is None:
        print("  -> kein Weckwort, ignoriert", flush=True)
        return
    extra = []
    if out.get("score") is not None:
        extra.append("score %.2f" % out["score"])
    if out.get("invalid"):
        extra.append("ungültig: %s" % out["invalid"])
    print("  -> %s %s  [%s%s%s]" % (out["calls"] or "keine Aktion", repr(out["reply"]), out["brain"],
                                     " %.2fs" % out["s"] if "s" in out else "", ", " + ", ".join(extra) if extra
                                     else ""), flush=True)


# The mission fast path (KeywordBrain.mission) turns "such die Katze" into a
# search of the whole room, by design since round 5; the recorded tasks of
# round 3 still expect the turn-on-the-spot search.
SAME = {"search_object": "search"}


def louder(wav, peak=0.5):
    """Scale a quiet recording up to `peak` of full scale (never down)."""
    import array
    import io
    import wave
    with wave.open(io.BytesIO(wav)) as w:
        rate, samples = w.getframerate(), array.array("h", w.readframes(w.getnframes()))
    top = max((abs(v) for v in samples), default=0)
    if not top or top >= peak * 32767:
        return wav
    k = peak * 32767 / top
    return to_wav(array.array("h", (int(v * k) for v in samples)).tobytes(), rate)


def replay(chain, asr, paths, listening=False, gain=False):
    rows = [json.loads(line) for p in paths for line in open(p, encoding="utf-8")]
    hit = woke = bad = 0
    for row in rows:
        wav = open(os.path.join(HERE, row["wav"]), "rb").read()
        if gain:
            wav = louder(wav)
        t = time.time()
        heard, conf = asr.transcribe_scored(wav)
        asr_s = time.time() - t
        out = chain(heard, listening)
        got = [(SAME.get(n, n), a) for n, a in (out or {}).get("calls", [])]
        expected = [[SAME.get(n, n), a] for n, a in row["expected"]]
        result = score(expected, got)
        ok = result["hit"] and (out is not None or not row["expected"])
        hit += ok
        woke += out is not None
        bad += (not result["hit"]) and any(n in MOVES for n, _ in got)
        print("%s %s" % ("OK " if ok else "BAD", row["task"]))
        show(heard, conf, asr_s, out)
    print("\n%d/%d richtig, Weckwort %d/%d, falsche Bewegungen %d" % (hit, len(rows), woke, len(rows), bad))


class WakeGate:
    """A wake word model in front, as on an Echo: openWakeWord scores every
    80 ms; after a hit the command is recorded until `end_ms` of silence and
    only the command goes to Vosk. feed() returns None, ("wake", score),
    ("command", pcm) or ("nothing", None) when no command followed."""

    CHUNK_BYTES = 1280 * 2          # 80 ms, what openWakeWord expects

    def __init__(self, model, threshold=0.5, end_ms=700, wait_ms=3000, max_ms=7000):
        import numpy
        from openwakeword.model import Model
        self.np = numpy
        path = model if os.path.exists(model) else None
        self.model = Model(wakeword_models=[path or model], inference_framework="onnx")
        self.name = list(self.model.models)[0]
        self.threshold = threshold
        self.end, self.wait, self.max = end_ms // 80, wait_ms // 80, max_ms // 80
        self.noise = None
        self.command = None         # chunks after a hit

    def feed(self, chunk):
        level = rms(chunk)
        if self.command is None:
            self.noise = level if self.noise is None else 0.98 * self.noise + 0.02 * level
            score = self.model.predict(self.np.frombuffer(chunk, dtype=self.np.int16))[self.name]
            if score < self.threshold:
                return None
            self.model.reset()
            self.command, self.voiced, self.silent = [], 0, 0
            return ("wake", float(score))
        self.command.append(chunk)
        voiced = level > max(300.0, 2.5 * (self.noise or 0))
        self.voiced += voiced
        self.silent = 0 if voiced else self.silent + 1
        n = len(self.command)
        if self.voiced and self.silent >= self.end or n >= self.max:
            pcm, self.command = b"".join(self.command[:n - self.silent + 2]), None
            return ("command", pcm)
        if not self.voiced and n >= self.wait:
            self.command = None
            return ("nothing", None)
        return None


def live_wake(chain, asr, proc, gate):
    print("Weckwort-Modell: %s (Schwelle %.2f)\n" % (gate.name, gate.threshold), flush=True)
    highpass = HighPass(100.0)
    while True:
        chunk = proc.stdout.read(WakeGate.CHUNK_BYTES)
        if len(chunk) < WakeGate.CHUNK_BYTES:
            break
        event = gate.feed(highpass.filter(chunk))
        if event is None:
            continue
        kind, value = event
        if kind == "wake":
            print("* Weckwort (%.2f), höre zu ..." % value, flush=True)
        elif kind == "nothing":
            print("  -> kein Befehl gefolgt", flush=True)
        else:
            t = time.time()
            heard, conf = asr.transcribe_scored(to_wav(value))
            show(heard, conf, time.time() - t, chain(heard, listening=True) if heard else None)


def live(chain, asr, device, wake=None, threshold=0.5):
    out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                         capture_output=True, text=True).stderr.split("audio devices:")[-1]
    names = re.findall(r"\[(\d+)\] (.+)", out)
    idx, name = next(((i, n) for pref in [device, "Jabra", "MacBook"] if pref
                      for i, n in names if pref.lower() in n.lower()), (None, None))
    if idx is None:
        sys.exit("kein Mikrofon gefunden: %s" % names)
    proc = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "avfoundation", "-i", ":" + idx,
                             "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], stdout=subprocess.PIPE)
    detector, highpass = UtteranceDetector(), HighPass(100.0)
    print("Mikrofon: %s. Strg-C beendet." % name.strip(), flush=True)
    try:
        if wake:
            live_wake(chain, asr, proc, WakeGate(wake, threshold))
            return
        print("Sag \"Roboter, ...\".\n", flush=True)
        while True:
            frame = proc.stdout.read(FRAME_BYTES)
            if len(frame) < FRAME_BYTES:
                break
            pcm = detector.feed(highpass.filter(frame))
            if pcm is None:
                continue
            t = time.time()
            heard, conf = asr.transcribe_scored(to_wav(pcm))
            show(heard, conf, time.time() - t, chain(heard) if heard else None)
    except KeyboardInterrupt:
        pass
    finally:
        proc.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help=".litertlm of the command model")
    parser.add_argument("--language", default="de", choices=sorted(GRAMMAR))
    parser.add_argument("--min-score", type=float, default=-0.3, help="as [functiongemma] min_score on the robot")
    parser.add_argument("--replay", nargs="+", help="recordings (record_commands.py .jsonl) instead of the microphone")
    parser.add_argument("--device", help="part of the microphone name")
    parser.add_argument("--listening", action="store_true",
                        help="replay: take each recording as the follow-up after a bare wake word "
                             "(for recordings whose wake word was cut off)")
    parser.add_argument("--gain", action="store_true", help="replay: raise quiet recordings to half full scale")
    parser.add_argument("--wake", help="live: openWakeWord model (name like hey_jarvis or .onnx path) in front of "
                                       "Vosk; then only the command after the wake word is recognized")
    parser.add_argument("--wake-threshold", type=float, default=0.5)
    args = parser.parse_args()
    asr = VoskAsr(os.path.join(HERE, "work", "vosk", VOSK[args.language]),
                  load_words(os.path.join(ROOT, "services", "sensor_speech", GRAMMAR[args.language])))
    try:
        chain = Chain(args.model, args.language, args.min_score)
    except BrainUnavailable as e:
        sys.exit("Modell nicht ladbar: %s" % e)
    if args.replay:
        replay(chain, asr, args.replay, args.listening, args.gain)
    else:
        live(chain, asr, args.device, args.wake, args.wake_threshold)


if __name__ == "__main__":
    main()
