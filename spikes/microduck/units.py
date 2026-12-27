"""systemctl and journalctl for the web UI of the simulation (voice.py): there is no systemd here.

    units.py RUN_DIR systemctl show picrawler-agent.service --property=...
    units.py RUN_DIR journalctl -u picrawler-agent.service -n 100 [-f] ...

RUN_DIR/pids.json: {service: pid}, its log is RUN_DIR/<service>.log. A service on another computer
(vm/away.sh) has RUN_DIR/<service>.pid instead, the process that receives its log. Only looking: the services
belong to voice.py, which ends when one of them does.
"""
import json
import os
import pathlib
import subprocess
import sys


def service(unit):
    return unit.removeprefix("picrawler-").removesuffix(".service")


def show(run, unit):
    elsewhere = run / ("%s.pid" % service(unit))
    try:
        pid = int(elsewhere.read_text()) if elsewhere.exists() else json.loads((run / "pids.json").read_text())[service(unit)]
        out = subprocess.run(["ps", "-o", "rss=,lstart=", "-p", str(pid)], capture_output=True, text=True).stdout.split(None, 1)
    except (OSError, ValueError, KeyError):
        out = []
    if len(out) < 2:
        return "ActiveState=inactive\nSubState=dead"
    memory = "" if elsewhere.exists() else "\nMemoryCurrent=%d" % (int(out[0]) * 1024)
    return "ActiveState=active\nSubState=running%s\nActiveEnterTimestamp=%s" % (memory, out[1].strip())


def main(argv):
    run, tool, args = pathlib.Path(argv[0]), argv[1], argv[2:]
    if tool == "systemctl":
        if args[0] != "show":
            sys.exit("not in the simulation: stop voice.py and start it again")
        print(show(run, args[1]))
        return
    log = run / ("%s.log" % service(args[args.index("-u") + 1]))
    follow = ["-F"] if "-f" in args else []
    os.execvp("tail", ["tail", "-n", args[args.index("-n") + 1], *follow, str(log)])


if __name__ == "__main__":
    main(sys.argv[1:])
