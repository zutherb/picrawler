#!/usr/bin/env python3
"""Record real wake word data for training/evaluating a "Roboter" openWakeWord model.

Records from several microphones at once, each running all the time (no
cut-off starts): the Pi's USB microphone over SSH (arecord) and/or a Mac
microphone (ffmpeg). Three kinds of takes:

  positive     "Roboter" alone or with a command, varied distance/voice
  confusable   words that sound alike (Roberta, Robert, Arbeiter, Motor ...)
  negative     long stretches of speech/TV/noise without the wake word

Each take is saved per microphone as 16 kHz mono WAV under
work/wake/<session>/<mic>/, described in work/wake/<session>.jsonl.

    .venv-train/bin/python record_wakeword.py --pi picrawler@picrawler.local --mac Jabra
    .venv-train/bin/python record_wakeword.py --pi picrawler@picrawler.local --only negative
    .venv-train/bin/python record_wakeword.py --mac MacBook --background 60 --room wohnzimmer

Keys per take: Enter = record, r = record the previous take again,
s = skip, q = quit (everything so far is kept).

--background N records N one-minute negative takes in a row without any
key presses: leave the microphone in the room during an ordinary evening
(talk, TV, cooking). Nobody should say "Roboter" meanwhile. Ctrl-C stops,
the minutes so far are kept.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
RATE = 16000

STYLES = ["normal", "leise", "laut", "schnell", "langsam", "fragend", "aus 2-3 m Entfernung",
          "vom Mikrofon weggedreht", "nebenbei, wie zu jemand anderem", "genervt"]
COMMANDS = ["steh auf", "setz dich", "lauf nach vorne", "dreh dich nach links", "was siehst du",
            "such die katze", "stopp", "wie spät ist es", "wie wird das wetter", "winke",
            "komm her", "folge mir", "wie viel ist sieben mal acht", "schau nach oben", "geh zurück"]
CONFUSABLE = ["Roberta", "Robert", "Arbeiter", "Motor", "Rotor", "Moderator", "Robbe", "Oberteil",
              "Protokoll", "Rohbau", "Brot holen", "Rote Beete", "Roberto", "Robotik",
              "Opa", "Kopfhörer"]
NEGATIVE = ["Erzähl eine Minute irgendwas: was du heute gemacht hast.",
            "Lies eine Minute einen Text vor (Zeitung, Buch, Webseite).",
            "Lass eine Minute Fernseher/Radio/Podcast laufen.",
            "Eine Minute Alltagsgeräusche: Geschirr, Tippen, Schritte, Tür.",
            "Unterhalte dich eine Minute mit jemandem (ohne 'Roboter')."]


def tasks(n_alone, n_command, kinds):
    out = []
    if "positive" in kinds:
        out += [{"kind": "positive", "text": "Roboter", "say": "Roboter", "style": random.choice(STYLES),
                 "seconds": 3} for _ in range(n_alone)]
        out += [{"kind": "positive", "text": "Roboter " + c, "say": "Roboter, %s" % c,
                 "style": random.choice(STYLES), "seconds": 5}
                for c in random.sample(COMMANDS * 4, n_command)]
    if "confusable" in kinds:
        words = list(CONFUSABLE)
        out += [{"kind": "confusable", "text": w, "say": w, "style": random.choice(STYLES[:5]), "seconds": 3}
                for w in words + random.sample(words, len(words) // 2)]
    if "negative" in kinds:
        out += [{"kind": "negative", "text": "", "say": s, "style": "", "seconds": 60} for s in NEGATIVE]
    random.shuffle(out)
    # longest takes last, so a session stopped early still has every kind
    out.sort(key=lambda t: t["kind"] == "negative")
    return out


class Stream:
    """A microphone that records all the time into memory."""

    def __init__(self, name, cmd):
        self.name, self.cmd = name, cmd
        self.buf = bytearray()
        self.lock = threading.Lock()
        self.start()

    def start(self):
        """(Re)start the recording process, e.g. after the SSH link dropped."""
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL)
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _read(self, proc):
        while True:
            data = proc.stdout.read(3200)
            if not data:
                break
            with self.lock:
                self.buf += data

    def mark(self):
        with self.lock:
            return len(self.buf)

    def take(self, start, end):
        with self.lock:
            return bytes(self.buf[start:end])

    def trim(self, keep_from):
        """Drop audio before keep_from; returns the offset shift."""
        with self.lock:
            del self.buf[:keep_from]
        return keep_from

    def alive(self):
        return self.proc.poll() is None

    def stop(self):
        self.proc.terminate()


def mac_stream(device):
    out = subprocess.run(["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""],
                         capture_output=True, text=True).stderr.split("audio devices:")[-1]
    names = re.findall(r"\[(\d+)\] (.+)", out)
    hit = next(((i, n) for i, n in names if device.lower() in n.lower()), None)
    if hit is None:
        sys.exit("no Mac microphone matching %r: %s" % (device, names))
    print("Mac: %s" % hit[1].strip())
    return Stream("mac", ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "avfoundation", "-i", ":" + hit[0],
                          "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"])


def pi_stream(host, device):
    print("Pi: %s %s" % (host, device))
    return Stream("pi", ["ssh", "-o", "ServerAliveInterval=2", "-o", "ServerAliveCountMax=2", host,
                         "exec arecord -q -D %s -f S16_LE -r %d -c 1 -t raw" % (device, RATE)])


def level(pcm):
    import array
    import math
    a = array.array("h", pcm)
    return int(math.sqrt(sum(v * v for v in a) / len(a))) if a else 0


def save(path, pcm):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm)


def background(streams, base, log_path, args):
    print("\nNehme %d Minuten Hintergrund auf (Ctrl-C beendet). Bitte nicht 'Roboter' sagen.\n" % args.background)
    for s in streams:
        s.trim(s.mark())
    done = 0
    with open(log_path, "a", encoding="utf-8") as log:
        try:
            for i in range(args.background):
                starts = {s.name: s.mark() for s in streams}
                time.sleep(60)
                files, levels = {}, {}
                for s in streams:
                    pcm = s.take(starts[s.name], s.mark())
                    if len(pcm) < RATE * 2 * 40:
                        print("\a   !!! %s liefert keinen Ton mehr, verbinde neu" % s.name, flush=True)
                        s.stop()
                        s.start()
                        continue
                    path = os.path.join(base, s.name, "%03d-negative.wav" % i)
                    save(path, pcm)
                    files[s.name] = os.path.relpath(path, HERE)
                    levels[s.name] = level(pcm)
                    s.trim(s.mark())
                if files:
                    row = {"kind": "negative", "text": "", "say": "background", "style": args.room, "seconds": 60,
                           "index": i, "speaker": args.speaker, "files": files, "time": time.time()}
                    log.write(json.dumps(row, ensure_ascii=False) + "\n")
                    log.flush()
                    done += 1
                print("   %d/%d min, Pegel %s" % (i + 1, args.background,
                                                ", ".join("%s %d" % kv for kv in levels.items()) or "-"), flush=True)
        except KeyboardInterrupt:
            pass
    for s in streams:
        s.stop()
    print("\n%d Minuten -> %s" % (done, log_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pi", help="user@host of a Pi with a microphone (arecord over SSH)")
    parser.add_argument("--pi-device", default="plughw:1,0", help="ALSA device on the Pi")
    parser.add_argument("--mac", help="part of a Mac microphone's name, e.g. Jabra")
    parser.add_argument("--alone", type=int, default=60, help="takes of 'Roboter' alone")
    parser.add_argument("--command", type=int, default=40, help="takes of 'Roboter, <command>'")
    parser.add_argument("--only", nargs="+", choices=["positive", "confusable", "negative"],
                        default=["positive", "confusable", "negative"])
    parser.add_argument("--speaker", default="", help="who speaks (kept in the jsonl, for a per-voice split)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--background", type=int, metavar="MIN",
                        help="record MIN one-minute negative takes back to back, no prompts")
    parser.add_argument("--room", default="", help="where the background takes were made")
    args = parser.parse_args()
    if not (args.pi or args.mac):
        sys.exit("give --pi and/or --mac")
    random.seed(args.seed)

    streams = ([pi_stream(args.pi, args.pi_device)] if args.pi else []) + ([mac_stream(args.mac)] if args.mac else [])
    time.sleep(2)
    for s in streams:
        if not s.alive() or not s.mark():
            sys.exit("%s delivers no audio" % s.name)
    session = time.strftime("%Y%m%d-%H%M%S")
    base = os.path.join(HERE, "work", "wake", session)
    log_path = base + ".jsonl"
    os.makedirs(os.path.dirname(base), exist_ok=True)
    if args.background:
        background(streams, base, log_path, args)
        return
    todo = tasks(args.alone, args.command, args.only)
    print("\n%d Aufnahmen. Enter = aufnehmen, r = letzte nochmal, s = überspringen, q = Ende.\n" % len(todo))
    done, i, last = 0, 0, None
    with open(log_path, "a", encoding="utf-8") as log:
        while i < len(todo):
            t = todo[i]
            hint = " (%s)" % t["style"] if t["style"] else ""
            print("[%d/%d] %s: \033[1m%s\033[0m%s  [%d s]" % (i + 1, len(todo), t["kind"], t["say"], hint,
                                                               t["seconds"]))
            key = input("> ").strip().lower()
            if key == "q":
                break
            if key == "s":
                i += 1
                continue
            if key == "r" and last is not None:
                i = last
                t = todo[i]
                print("   nochmal: %s" % t["say"])
            # half a second before the prompt ends up in the take, so a quick
            # start is never cut off
            starts = {s.name: max(0, s.mark() - RATE) for s in streams}
            print("   ... jetzt sprechen", flush=True)
            time.sleep(t["seconds"])
            # a microphone that stopped delivering (SSH dropped, 2026-12-12: 68
            # of 76 takes were empty) must not be saved as a silent take
            short = [s for s in streams if s.mark() - starts[s.name] < 0.8 * (t["seconds"] * RATE * 2)]
            if short:
                for s in short:
                    print("\a   !!! %s liefert keinen Ton mehr, verbinde neu ..." % s.name, flush=True)
                    s.stop()
                    s.start()
                time.sleep(3)
                dead = [s.name for s in short if not s.alive() or not s.mark()]
                if dead:
                    sys.exit("kein Ton von %s; bisherige Aufnahmen: %s" % (", ".join(dead), log_path))
                print("   wieder da, die Aufnahme bitte noch einmal.\n", flush=True)
                for s in streams:
                    s.trim(s.mark())
                continue
            files = {}
            for s in streams:
                pcm = s.take(starts[s.name], s.mark())
                name = "%03d-%s.wav" % (i, t["kind"])
                path = os.path.join(base, s.name, name)
                save(path, pcm)
                files[s.name] = os.path.relpath(path, HERE)
                print("   %s: %.1f s, Pegel %d" % (s.name, len(pcm) / 2 / RATE, level(pcm)))
                s.trim(s.mark())
            row = dict(t, index=i, speaker=args.speaker, files=files, time=time.time())
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            last, i, done = i, i + 1, done + 1
    for s in streams:
        s.stop()
    print("\n%d Aufnahmen -> %s" % (done, log_path))


if __name__ == "__main__":
    main()
