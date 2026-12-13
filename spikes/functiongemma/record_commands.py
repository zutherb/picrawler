#!/usr/bin/env python3
"""Record freely worded commands from a real person, as a test set.

Shows a task ("tell him in your own words to turn left"), counts down,
records a few seconds from a Mac microphone with ffmpeg, sends the clip
through services/sensor_speech/asr.py (padding, prompt) to the Pi's
whisper-server over an SSH tunnel, strips the wake word with the agent's
code and stores what was heard with the intended calls. The robot does not
move: nothing is published, only whisper on the Pi is used.

    python3 record_commands.py                    # 30 tasks, Jabra or built-in mic
    python3 record_commands.py --device "MacBook Air Microphone" --seconds 5
    python3 record_commands.py --say              # tasks read aloud, beep = speak now
    python3 record_commands.py --offline --tasks new   # no Pi: only WAVs + tasks, transcribed later

--tasks: old (the 30 of round 3), new (missions, information tools,
refusals; de-round7) or all (default). The tasks describe the intent, not
the words: the speaker phrases them freely, so they are a test set no
template was written from.

Output: work/voice/<timestamp>.jsonl (+ the WAV files). bench_brain.py
--cases <file> runs the model on it.
"""
import argparse
import concurrent.futures
import datetime
import json
import os
import random
import re
import subprocess
import sys
import time
import wave
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from services.agent.agent import Agent  # noqa: E402
from services.sensor_speech.asr import WhisperServer  # noqa: E402

F, B, L, R = ["forward"], ["backward"], ["left"], ["right"]

# (task shown to the speaker, expected calls in fresh_cases format but JSON-able)
TASKS = [
    ("Er soll ein Stück nach vorne laufen.", [["walk", {"direction": F}]]),
    ("Er soll genau drei Schritte nach vorne gehen.", [["walk", {"direction": F, "steps": [3]}]]),
    ("Er soll zwei Schritte zurückgehen.", [["walk", {"direction": B, "steps": [2]}]]),
    ("Er soll ein bisschen rückwärts gehen.", [["walk", {"direction": B}]]),
    ("Er soll sich nach links drehen.", [["turn", {"direction": L}]]),
    ("Er soll sich nach rechts drehen.", [["turn", {"direction": R}]]),
    ("Er soll sich vier Schritte nach rechts drehen.", [["turn", {"direction": R, "steps": [4]}]]),
    ("Er soll sich hinsetzen.", [["do_action", {"name": ["sit"]}]]),
    ("Er soll aufstehen.", [["do_action", {"name": ["stand"]}]]),
    ("Er soll dir zuwinken / Hallo sagen.", [["do_action", {"name": ["wave"]}]]),
    ("Er soll Liegestütze machen.", [["do_action", {"name": ["push up"]}]]),
    ("Er soll tanzen.", [["do_action", {"name": ["dance"]}]]),
    ("Er soll nach oben schauen (nur gucken, nicht laufen).", [["do_action", {"name": ["look up"]}]]),
    ("Er soll nach unten schauen.", [["do_action", {"name": ["look down"]}]]),
    ("Er soll nach links gucken (nur gucken, nicht drehen).", [["do_action", {"name": ["look left"]}]]),
    ("Er soll nach rechts gucken.", [["do_action", {"name": ["look right"]}]]),
    ("Er soll sofort anhalten.", [["stop", {}]]),
    ("Er soll dir sagen, was er sieht.", [["look", {}]]),
    ("Frag ihn, ob jemand im Zimmer ist.", [["look", {}]]),
    ("Frag ihn, wie weit die Wand vor ihm weg ist.", [["distance", {}]]),
    ("Frag ihn, ob er vorne Platz hat.", [["distance", {}]]),
    ("Er soll die Katze suchen.", [["search", {"label": ["cat"]}]]),
    ("Er soll eine Person / einen Menschen suchen.", [["search", {"label": ["person"]}]]),
    ("Er soll eine Flasche finden.", [["search", {"label": ["bottle"]}]]),
    ("Er soll deinen Ball suchen.", [["search", {"label": ["ball", "sports ball"]}]]),
    ("Er soll sich erst nach links drehen und dann nach vorne laufen.",
     [["turn", {"direction": L}], ["walk", {"direction": F}]]),
    ("Er soll sich hinsetzen und dann winken.", [["do_action", {"name": ["sit"]}], ["do_action", {"name": ["wave"]}]]),
    ("Frag ihn, wie es ihm geht.", []),
    ("Frag ihn irgendwas, das nichts mit Bewegen oder Sehen zu tun hat.", []),
    ("Sag ihm, dass er das gut gemacht hat.", []),
]

# de-round7: missions, information tools, refusals
NEW_TASKS = [
    ("Er soll sich einmal im Kreis umschauen und erzählen, was da ist.", [["scan_surroundings", {}]]),
    ("Er soll den ganzen Raum nach der Katze absuchen.", [["search_object", {"label": ["cat"]}]]),
    ("Er soll eine Runde durch das Zimmer drehen.", [["patrol", {}]]),
    ("Er soll dir folgen.", [["follow", {}]]),
    ("Er soll aufhören, dir zu folgen.", [["cancel_mission", {}]]),
    ("Er soll zu dir herkommen.", [["come_here", {}]]),
    ("Er soll die Suche abbrechen.", [["cancel_mission", {}]]),
    ("Er soll in die Küche gehen.", [["go_to_room", {"name": ["küche", "Küche"]}]]),
    ("Sag ihm, dass das hier das Wohnzimmer ist.", [["name_room", {"name": ["wohnzimmer", "Wohnzimmer"]}]]),
    ("Frag ihn, welche Räume er kennt.", [["list_rooms", {}]]),
    ("Er soll die Wohnung erkunden.", [["explore_home", {}]]),
    ("Er soll seine Schrittlänge messen.", [["calibrate_step", {}]]),
    ("Frag ihn, wie spät es ist.", [["current_time", {"what": ["time"]}]]),
    ("Frag ihn, welches Datum heute ist.", [["current_time", {"what": ["date"]}]]),
    ("Frag ihn nach dem Wetter heute.", [["weather", {"day": ["today"]}]]),
    ("Frag ihn, ob es morgen regnet.", [["weather", {"day": ["tomorrow"]}]]),
    ("Lass ihn 17 mal 3 ausrechnen.", [["calculate", {"expression": ["17*3"]}]]),
    ("Lass ihn 8 von 50 abziehen.", [["calculate", {"expression": ["50-8"]}]]),
    ("Lass ihn 144 durch 12 teilen.", [["calculate", {"expression": ["144/12"]}]]),
    ("Frag ihn, wo dein Handy ist.", [["search", {"label": ["cell phone", "phone"]}]]),
    ("Er soll kurz warten / innehalten.", [["stop", {}]]),
    ("Er soll dir etwas zu trinken bringen (kann er nicht).", []),
    ("Er soll das Licht anmachen (kann er nicht).", []),
    ("Er soll den Boden saugen (kann er nicht).", []),
    ("Frag ihn eine Wissensfrage, z. B. über Tiere oder Städte.", []),
    ("Er soll sich umdrehen.", [["turn", {}]]),
    ("Er soll ein paar Schritte zurück und dann nach rechts schauen.",
     [["walk", {"direction": B}], ["do_action", {"name": ["look right"]}]]),
    ("Er soll dir zeigen, wie sportlich er ist.", [["do_action", {"name": ["push up"]}]]),
]


def record(device, seconds, path, beep=False):
    """Record `seconds` after the start signal. ffmpeg needs ~0.2 s to open the microphone, so it starts
    first and the beep (or the prompt) comes once it runs; otherwise the wake word is cut off."""
    lead = 0.4
    rec = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "avfoundation",
                            "-i", ":" + device, "-t", str(seconds + lead), "-ar", "16000", "-ac", "1",
                            "-sample_fmt", "s16", path])
    time.sleep(lead)
    if beep:
        subprocess.Popen(["afplay", "/System/Library/Sounds/Tink.aiff"])
    print("   >>> JETZT SPRECHEN <<<", flush=True)
    if rec.wait():
        raise RuntimeError("ffmpeg failed")


def peak(path):
    """Loudest sample of a 16-bit WAV, 0..1 (speech is above ~0.05, room noise below ~0.01)."""
    with wave.open(path, "rb") as w:
        samples = array("h", w.readframes(w.getnframes()))
    return max((abs(x) for x in samples), default=0) / 32768


def pick_device(wanted):
    out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                         capture_output=True, text=True).stderr
    audio = out.split("audio devices:")[-1]
    names = re.findall(r"\[(\d+)\] (.+)", audio)
    for pref in ([wanted] if wanted else []) + ["Jabra", "MacBook"]:
        for idx, name in names:
            if pref.lower() in name.lower():
                return idx, name.strip()
    sys.exit("no microphone found: %s" % names)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", help="part of the microphone name (default: Jabra, else built-in)")
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--host", default="picrawler@picrawler.local")
    parser.add_argument("--wake-word", default="Krabbler")
    parser.add_argument("--tasks", choices=["old", "new", "all"], default="all")
    parser.add_argument("--offline", action="store_true",
                        help="no Pi: keep only the WAVs and tasks (transcribe later with any recognizer)")
    parser.add_argument("--n", type=int, default=0, help="how many tasks (default all of --tasks)")
    parser.add_argument("--min-peak", type=float, default=0.03, help="quieter clips are recorded again")
    parser.add_argument("--say", action="store_true", help="read each task aloud (macOS say) and beep before recording")
    args = parser.parse_args()

    idx, name = pick_device(args.device)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = os.path.join(HERE, "work", "voice", stamp)
    os.makedirs(folder, exist_ok=True)
    tunnel = asr = None
    if not args.offline:
        tunnel = subprocess.Popen(["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-L", "18082:127.0.0.1:8082",
                                   args.host])
        time.sleep(2)
        asr = WhisperServer("http://127.0.0.1:18082/inference", "de", timeout=60, prompt="Krabbler, PiCrawler, Roboter.")
    agent = Agent(lambda *a: None, [], world=object())
    pool_tasks = {"old": TASKS, "new": NEW_TASKS, "all": TASKS + NEW_TASKS}[args.tasks]
    tasks = random.sample(pool_tasks, min(args.n or len(pool_tasks), len(pool_tasks)))
    out_path = os.path.join(HERE, "work", "voice", stamp + ".jsonl")
    print("Mikrofon: %s. %d Aufgaben, je %.1f s Aufnahme. Strg-C bricht ab.\n" % (name, len(tasks), args.seconds))
    print("Sag jedes Mal zuerst \"%s\" und dann den Befehl so, wie du ihn natürlich sagen würdest.\n" % args.wake_word)
    pool = concurrent.futures.ThreadPoolExecutor(1)   # whisper runs while the next task is shown
    pending = []

    def transcribe(task, expected, wav):
        heard = asr.transcribe(open(wav, "rb").read()).strip() if asr else ""
        command = agent.strip_wake_word(heard)
        if asr:
            print("   gehört (%s): %s%s" % (os.path.basename(wav), heard or "(nichts)",
                                           "" if command else "   [Weckwort nicht erkannt]"), flush=True)
        return {"task": task, "expected": expected, "heard": heard, "command": command,
                "wav": os.path.relpath(wav, HERE)}

    try:
        for i, (task, expected) in enumerate(tasks, 1):
            print("[%d/%d] %s" % (i, len(tasks), task), flush=True)
            wav = os.path.join(folder, "%02d.wav" % i)
            for attempt in range(3):
                if args.say:
                    text = task if attempt == 0 else "Nichts gehört. Nochmal: " + task
                    subprocess.run(["say", "-v", "Anna", "-r", "230", text.replace("/", "oder")])
                    time.sleep(0.2)
                else:
                    for n in (3, 2, 1):
                        print("   %d ..." % n, end="\r", flush=True)
                        time.sleep(0.5)
                record(idx, args.seconds, wav, beep=args.say)
                if peak(wav) >= args.min_peak:
                    pending.append(pool.submit(transcribe, task, expected, wav))
                    break
                print("   (zu leise, nichts gehört)", flush=True)
            else:
                print("   übersprungen", flush=True)
    except KeyboardInterrupt:
        print("\nabgebrochen, warte noch auf whisper")
    print("warte auf die letzten Transkriptionen ...", flush=True)
    with open(out_path, "w", encoding="utf-8") as out:
        for f in pending:
            try:
                out.write(json.dumps(f.result(), ensure_ascii=False) + "\n")
            except Exception as e:      # one failed request is not fatal
                print("whisper failed:", e)
    if tunnel:
        tunnel.terminate()
    print("gespeichert:", out_path)


if __name__ == "__main__":
    main()
