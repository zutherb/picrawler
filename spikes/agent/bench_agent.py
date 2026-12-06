#!/usr/bin/env python3
"""Spike M-A1b: Gemma 4 E2B (LiteRT-LM) on the real Pi, measured.

Answers the open points of milestone M-A1 without moving the robot:

- speed: time to first token, prefill and decode tokens/s, wall time per
  request, engine load time and peak memory;
- tool calls: hit rate of the seven agent tools on German commands;
- contention: camera stream frame rate and vision CPU while the model runs.

It uses the real tool functions (services/agent/tools.py), the real system
prompt and the same "fresh conversation per request" pattern as LiteRtBrain,
but a FakeWorld: every movement succeeds instantly and is only recorded.

Run as the service user (the model lives in /var/lib/picrawler), ideally in
the same limits as the unit, see README.md.
"""
import argparse
import json
import os
import re
import resource
import subprocess
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.environ.get("PICRAWLER_SRC", "/opt/picrawler/src"))

from services.agent.brains import SYSTEM_PROMPT, KeywordBrain  # noqa: E402
from services.agent.tools import build_tools  # noqa: E402

# (German request, expected calls in order; each call is (tool, {arg: allowed values}))
CASES = [
    ("Lauf zwei Schritte nach vorne.", [("walk", {"direction": {"forward"}, "steps": {2}})]),
    ("Geh drei Schritte zurück.", [("walk", {"direction": {"backward"}, "steps": {3}})]),
    ("Dreh dich nach links.", [("turn", {"direction": {"left"}})]),
    ("Dreh dich zwei Schritte nach rechts.", [("turn", {"direction": {"right"}, "steps": {2}})]),
    ("Setz dich hin.", [("do_action", {"name": {"sit"}})]),
    ("Steh auf.", [("do_action", {"name": {"stand"}})]),
    ("Wink mal.", [("do_action", {"name": {"wave"}})]),
    ("Mach ein paar Liegestütze.", [("do_action", {"name": {"push up"}})]),
    ("Tanz für mich!", [("do_action", {"name": {"dance"}})]),
    ("Schau nach oben.", [("do_action", {"name": {"look up"}})]),
    ("Schau nach links.", [("do_action", {"name": {"look left"}})]),
    ("Stopp!", [("stop", {})]),
    ("Was siehst du gerade?", [("look", {})]),
    ("Wie weit ist das nächste Hindernis vor dir?", [("distance", {})]),
    ("Such die Katze.", [("search", {"label": {"cat", "katze"}})]),
    ("Finde einen Ball.", [("search", {"label": {"ball", "sports ball", "football"}})]),
    ("Lauf nach vorne und dreh dich dann nach rechts.", [("walk", {"direction": {"forward"}}),
                                                          ("turn", {"direction": {"right"}})]),
    ("Erzähl mir einen kurzen Witz.", []),
    ("Wie heißt du?", []),
    ("Wie spät ist es?", []),
]


class FakeWorld:
    """Stands in for services.agent.world.World: nothing reaches MQTT."""

    OBJECTS = {"cat": "cat on the left, at medium distance (score 0.71)",
               "person": "person in the center, far away (score 0.64)"}

    def act(self, name, steps=1, speed=60, timeout=None):
        return "done", None

    def stop(self, reason, sit=False):
        pass

    def fresh_distance(self):
        return 85.0

    def describe(self):
        return "I see: " + "; ".join(self.OBJECTS.values()) + "."

    def find(self, label):
        return {"label": label} if label in self.OBJECTS else None


def record_calls(tools, calls):
    """Wrap each tool so its calls land in `calls`. Keeps name, docstring and
    annotations, which LiteRT-LM reads to build the tool schema."""
    wrapped = []
    for fn in tools:
        def wrapper(*args, _fn=fn, **kwargs):
            names = list(_fn.__annotations__)[:len(args)]
            calls.append((_fn.__name__, dict(zip(names, args), **kwargs)))
            return _fn(*args, **kwargs)
        wrapper.__name__, wrapper.__doc__ = fn.__name__, fn.__doc__
        wrapper.__annotations__ = dict(fn.__annotations__)
        wrapper.__wrapped__ = fn
        wrapped.append(wrapper)
    return wrapped


def normalize(value):
    if isinstance(value, str):
        v = value.strip().lower()
        return int(v) if v.isdigit() else v
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def score(expected, calls):
    """'hit': expected calls appear in order with allowed args (extra calls
    allowed in between); for no expected calls, hit = no call at all.
    'exact': hit and nothing else was called."""
    if not expected:
        return {"hit": not calls, "exact": not calls}
    i = 0
    for name, args in calls:
        want_name, want_args = expected[i]
        if name == want_name and all(normalize(args.get(k)) in allowed for k, allowed in want_args.items()):
            i += 1
            if i == len(expected):
                break
    hit = i == len(expected)
    return {"hit": hit, "exact": hit and len(calls) == len(expected)}


# --- system observers -------------------------------------------------------

def read_temp():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read()) / 1000
    except OSError:
        return None


def read_arm_mhz():
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq") as f:
            return int(f.read()) / 1000
    except OSError:
        return None


def proc_cpu_s(pid):
    try:
        with open("/proc/%d/stat" % pid) as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return None


class Observer(threading.Thread):
    """Samples temperature, CPU clock and (optionally) the MJPEG frame rate."""

    def __init__(self, stream_url=None, vision_pid=None):
        super().__init__(daemon=True)
        self.stream_url, self.vision_pid = stream_url, vision_pid
        self.frames, self.temps, self.mhz = 0, [], []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        if stream_url:
            threading.Thread(target=self._count_frames, daemon=True).start()

    def _count_frames(self):
        try:
            with urllib.request.urlopen(self.stream_url, timeout=5) as resp:
                tail = b""
                while not self._stop.is_set():
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    data = tail + chunk
                    with self._lock:
                        self.frames += data.count(b"Content-Type: image/jpeg")
                    tail = data[-32:]
        except OSError:
            pass

    def run(self):
        while not self._stop.is_set():
            self.temps.append(read_temp())
            self.mhz.append(read_arm_mhz())
            self._stop.wait(1.0)

    def window(self):
        """Start a measuring window; returns a function that ends it."""
        with self._lock:
            f0 = self.frames
        t0, c0 = time.monotonic(), proc_cpu_s(self.vision_pid) if self.vision_pid else None
        n0 = len(self.temps)

        def end():
            dt = time.monotonic() - t0
            with self._lock:
                frames = self.frames - f0
            c1 = proc_cpu_s(self.vision_pid) if self.vision_pid else None
            temps = [t for t in self.temps[n0:] if t is not None]
            mhz = [m for m in self.mhz[n0:] if m is not None]
            return {
                "seconds": round(dt, 1),
                "stream_fps": round(frames / dt, 1) if self.stream_url else None,
                "vision_cpu_pct": round((c1 - c0) / dt * 100, 1) if None not in (c0, c1) else None,
                "temp_max_c": max(temps) if temps else None,
                "arm_mhz_min": min(mhz) if mhz else None,
                "arm_mhz_mean": round(sum(mhz) / len(mhz)) if mhz else None,
            }
        return end

    def stop(self):
        self._stop.set()


def throttled():
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


# --- the model ---------------------------------------------------------------

def benchmark_info(conversation):
    try:
        info = conversation.get_benchmark_info()
    except Exception as e:  # older litert-lm builds
        return {"benchmark_error": str(e)}
    return {
        "ttft_s": round(info.time_to_first_token_in_second, 2),
        "prefill_tokens": info.last_prefill_token_count,
        "prefill_tps": round(info.last_prefill_tokens_per_second, 1),
        "decode_tokens": info.last_decode_token_count,
        "decode_tps": round(info.last_decode_tokens_per_second, 1),
    }


def keywords_only(args):
    """Tool-call accuracy and speed of the KeywordBrain on the same cases."""
    calls = []
    brain = KeywordBrain(record_calls(build_tools(FakeWorld()), calls), "de")
    results = []
    for text, expected in (CASES[:args.cases] if args.cases else CASES):
        del calls[:]
        t0 = time.monotonic()
        reply = brain.ask(text)
        row = {"request": text, "wall_s": round(time.monotonic() - t0, 4), "calls": list(calls), "reply": reply}
        row.update(score(expected, calls))
        results.append(row)
    tool_rows = [r for r, (_, exp) in zip(results, CASES) if exp]
    print(json.dumps({"label": args.label or "keywords", "summary": {
        "cases": len(results),
        "tool_cases_hit": "%d/%d" % (sum(r["hit"] for r in tool_rows), len(tool_rows)),
        "no_tool_cases_hit": "%d/%d" % (sum(r["hit"] for r in results if r not in tool_rows),
                                        len(results) - len(tool_rows)),
        "max_wall_s": max(r["wall_s"] for r in results)}, "results": results}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="/var/lib/picrawler/agent/gemma-4-E2B-it.litertlm")
    parser.add_argument("--cache-dir", default="/var/lib/picrawler/agent/cache")
    parser.add_argument("--threads", type=int, default=0, help="CPU threads; 0 = LiteRT-LM default")
    parser.add_argument("--cases", type=int, default=0, help="only the first N cases (0 = all)")
    parser.add_argument("--stream", default="http://127.0.0.1:8081/stream.mjpg", help="MJPEG URL, '' = off")
    parser.add_argument("--vision-pid", type=int, default=0, help="PID of the vision service for its CPU share")
    parser.add_argument("--idle-s", type=float, default=10, help="baseline window before the model runs")
    parser.add_argument("--reuse-prefix", action="store_true",
                        help="clone one pre-built conversation per request instead of creating a fresh one")
    parser.add_argument("--label", default="", help="free text stored with the result (scenario name)")
    parser.add_argument("--system-prompt", default=None, help="instead of the agent's SYSTEM_PROMPT")
    parser.add_argument("--no-context", action="store_true", help="do not prepend the robot state to the request")
    parser.add_argument("--short-tools", action="store_true",
                        help="tools with the short docstrings of spikes/functiongemma/fg_tools.py")
    parser.add_argument("--brain", choices=("litert", "keywords"), default="litert",
                        help="keywords: the regex KeywordBrain instead of Gemma (no model, runs anywhere)")
    args = parser.parse_args()
    if args.brain == "keywords":
        return keywords_only(args)

    import litert_lm

    observer = Observer(args.stream or None, args.vision_pid or None)
    observer.start()
    out = {"label": args.label, "reuse_prefix": args.reuse_prefix, "throttled_before": throttled(), "nice": os.nice(0)}
    end = observer.window()
    time.sleep(args.idle_s)
    out["idle"] = end()

    calls = []
    tools = build_tools(FakeWorld())
    if args.short_tools:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "functiongemma"))
        from fg_tools import short
        tools = short(tools)
    tools = record_calls(tools, calls)
    system_prompt = args.system_prompt or SYSTEM_PROMPT
    backend = litert_lm.Backend.CPU(thread_count=args.threads) if args.threads else litert_lm.Backend.CPU()
    started = time.monotonic()
    engine = litert_lm.Engine(args.model, backend=backend, cache_dir=args.cache_dir, enable_benchmark=True)
    out["load_s"] = round(time.monotonic() - started, 1)
    out["rss_after_load_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)

    # --reuse-prefix: system prompt and tool schemas are processed once in a
    # base conversation that every request clones (instead of a fresh
    # conversation per request as LiteRtBrain does today)
    base = None
    if args.reuse_prefix:
        started = time.monotonic()
        base = engine.create_conversation(messages=[litert_lm.Message.system(system_prompt)], tools=tools)
        out["prefix_s"] = round(time.monotonic() - started, 1)
    context = "Robot state: %s Obstacle ahead: 85 cm." % FakeWorld().describe()
    results = []
    cases = CASES[:args.cases] if args.cases else CASES
    end = observer.window()
    for text, expected in cases:
        del calls[:]
        t0 = time.monotonic()
        if base is not None:
            conversation = base.clone()
        else:
            conversation = engine.create_conversation(messages=[litert_lm.Message.system(system_prompt)],
                                                      tools=tools)
        with conversation:
            response = conversation.send_message(text if args.no_context else "%s\n\n%s" % (context, text))
            info = benchmark_info(conversation)
        reply = "".join(p.get("text", "") for p in response.get("content", []) if isinstance(p, dict)).strip()
        row = {"request": text, "wall_s": round(time.monotonic() - t0, 2), "calls": list(calls),
               "reply": re.sub(r"\s+", " ", reply)[:200]}
        row.update(score(expected, calls))
        row.update(info)
        results.append(row)
        print(json.dumps(row, ensure_ascii=False), file=sys.stderr)
    out["busy"] = end()
    observer.stop()
    out["rss_peak_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    out["throttled_after"] = throttled()

    def median(key, rows=results):
        vals = sorted(r[key] for r in rows if isinstance(r.get(key), (int, float)))
        return vals[len(vals) // 2] if vals else None

    tool_cases = [r for r, (_, exp) in zip(results, cases) if exp]
    out["summary"] = {
        "cases": len(results),
        "hit_rate": round(sum(r["hit"] for r in results) / len(results), 2),
        "exact_rate": round(sum(r["exact"] for r in results) / len(results), 2),
        "tool_cases_hit": "%d/%d" % (sum(r["hit"] for r in tool_cases), len(tool_cases)),
        "no_tool_cases_hit": "%d/%d" % (sum(r["hit"] for r in results if r not in tool_cases),
                                        len(results) - len(tool_cases)),
        "median_wall_s": median("wall_s"),
        "max_wall_s": max(r["wall_s"] for r in results),
        "median_ttft_s": median("ttft_s"),
        "median_prefill_tps": median("prefill_tps"),
        "median_decode_tps": median("decode_tps"),
    }
    out["results"] = results
    print(json.dumps(out, ensure_ascii=False))
    engine.close() if hasattr(engine, "close") else None


if __name__ == "__main__":
    main()
