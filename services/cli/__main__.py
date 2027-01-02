"""picrawler: check and control the robot from a shell on the Pi (e.g. over SSH).

    picrawler [status]          services, hardware, battery, network at a glance
    picrawler watch             status, refreshed every 2 s
    picrawler logs body [-f]    journal of a service (body, arbiter, hat, speech, ...)
    picrawler restart speech    restart a service (sudo)
    picrawler stop [--sit]      emergency stop
    picrawler do wave           one action (stand, sit, wave, dance, look left, ...)
    picrawler fold              sit down and draw all legs in, to put the robot away
    picrawler drive             drive with the keyboard (WASD/arrows, space = stop)
    picrawler gait [policy]     walking gait: show it, or switch to auto, classic, policy, trot or climb
    picrawler chat              talk to the robot's agent (LLM)
    picrawler ask "text"        one question, prints the answer
    picrawler mqtt [topic ...]  live MQTT messages (all, or matching filters)
    picrawler battery-log       CSV of pack voltage, Pi draw, motion and gait (battery tests)
    picrawler memory [--csv]    RAM per service (systemd cgroups: current, peak, anon, file)
    picrawler test servos       wiring check, one servo at a time (sudo, stops the body)
    picrawler test ultrasonic   wiring check of the distance sensor (sudo)
    picrawler test imu          readings, mounting and compass; tilt and turn the robot by hand
    picrawler test map          where each plug goes, Robot HAT <-> Fusion HAT+

Talks to the local broker as MQTT user "cli" (/etc/picrawler/cli.toml).
Movement goes the same way as the web remote (remote/state to the arbiter),
so the safety stop and the body's obstacle interlock still apply. For the
Mac there is the MCP server (services/mcp).
"""
import argparse
import asyncio
import os
import re
import subprocess
import sys
import threading
import time

from services.common import config
from services.common.mqtt import encode, make_bus

from . import logic

DEFAULT_CONFIG = "/etc/picrawler/cli.toml"
STATUS_TOPIC = "cli/status"
STOP_TOPIC = "cmd/stop"
GAIT_TOPIC, GAIT_STATE_TOPIC = "config/gait", "state/gait"
GAITS = ("auto", "classic", "policy", "trot", "climb")      # services/body/walker.py, which needs numpy
GAIT_WAIT_S = 5.0                          # loading the policy takes a moment
REMOTE_TOPIC = "remote/state"
ASK_TOPIC = "agent/ask"
MISSION_TOPIC = "agent/mission"
REPLY_TOPIC = "agent/reply"
SPEECH_TOPIC = "sensor/speech/text"
CURRENT_TOPIC, CURRENT_STATUS = "sensor/current/reading", "sensor/current/status"
DEMO_CURRENT = {"a": 0.64, "a_max": 0.9, "v": 7.62, "v_min": 7.6, "w": 4.9, "out_mah": 41.0, "in_mah": 0.0, "out_wh": 0.3}
ALL_TOPICS = "#"
DRIVE_TICK_S = 0.2
DEFAULT_UNITS = ["picrawler-body.service", "picrawler-arbiter.service", "picrawler-agent.service",
                 "picrawler-vision.service", "picrawler-voice.service", "picrawler-web.service",
                 "picrawler-display.service", "picrawler-power.service", "picrawler-netwatch.service",
                 "picrawler-whisper.service", "picrawler-sensor@ultrasonic.service",
                 "picrawler-sensor@gamepad.service", "picrawler-sensor@hat.service",
                 "picrawler-sensor@speech.service"]


class Session:
    """Broker connection plus collected facts."""

    def __init__(self, cfg, fake=False):
        self.cfg = cfg
        self.fake = fake
        self.facts = logic.Facts()
        self.handlers = []
        self.connected = threading.Event()
        self.bus = make_bus(cfg, "picrawler-cli-%d" % os.getpid(), STATUS_TOPIC, fake=fake)
        self.bus.on_message = self._on_message
        self.bus.on_connect = self.connected.set

    def _on_message(self, suffix, payload, retain):
        self.facts.on_message(suffix, payload, retain)
        for handler in list(self.handlers):
            handler(suffix, payload, retain)

    def start(self, subscribe=(ALL_TOPICS,), timeout=3.0):
        for topic in subscribe:
            self.bus.subscribe(topic, qos=0)
        self.bus.start()
        if not self.connected.wait(timeout):
            raise SystemExit("picrawler: MQTT broker not reachable (is mosquitto running?)")
        if self.fake:
            demo(self.bus)

    def publish(self, suffix, payload, qos=1, retain=False):
        self.bus.publish(suffix, payload, qos, retain)

    def close(self):
        try:
            self.bus.stop()
        except Exception:      # noqa: BLE001 - leaving anyway
            pass


def demo(bus):
    """Plausible facts for --fake on a laptop."""
    now = time.time()
    for suffix, payload in (
            ("status", {"status": "online", "ts": now}),
            ("state/motion", {"status": "idle", "name": None, "priority": None, "queue_len": 0, "error": None}),
            ("state/battery", {"present": True, "voltage": 7.62, "percent": 52, "level": "ok", "ts": now}),
            (CURRENT_STATUS, {"status": "online", "ts": now}),
            (CURRENT_TOPIC, dict(DEMO_CURRENT, ts=now)),
            ("sensor/ultrasonic/status", {"status": "online", "ts": now}),
            ("sensor/ultrasonic/distance", {"cm": 48.0, "ts": now}),
            ("sensor/speech/status", {"status": "online", "recording": True, "ts": now}),
            ("sensor/speech/level", {"rms_db": -58.0, "threshold_db": -50.0, "muted": False, "ts": now}),
            ("agent/status", {"status": "online", "busy": False, "ts": now})):
        bus.inject(suffix, payload, retain=True)


def load_config(path, fake):
    if fake and not os.path.exists(path):
        return {}
    try:
        return config.load(path)
    except PermissionError:
        raise SystemExit("picrawler: cannot read %s (run as the login user that Ansible set up)" % path)
    except FileNotFoundError:
        raise SystemExit("picrawler: %s missing (deploy with Ansible, or try --fake)" % path)


def units_of(cfg):
    return cfg.get("system", {}).get("units") or DEFAULT_UNITS


def interfaces():
    """[(name, ipv4, extra)] for eth0/wlan0 from `ip -br -4 addr` and /proc/net/wireless."""
    from services.display.sysinfo import network_status, parse_wireless
    try:
        out = subprocess.run(["ip", "-br", "-4", "addr"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    try:
        with open("/proc/net/wireless") as f:
            wifi = parse_wireless(f.read())
    except OSError:
        wifi = None
    watcher = network_status() or {}
    found = []
    for line in out.splitlines():
        parts = line.split()
        if not parts or parts[0] == "lo":
            continue
        addr = next((p.split("/")[0] for p in parts[2:] if re.match(r"\d+\.\d+\.\d+\.\d+/", p)), None)
        extra = []
        if parts[0] == (wifi[0] if wifi else None):
            extra.append("%s dBm" % wifi[2])
        if parts[0] == watcher.get("interface") and watcher.get("mode"):
            extra.append(str(watcher["mode"]))
        found.append((parts[0], addr, " · ".join(extra) or None))
    return found


async def gather_system(units, fake, hardware=True):
    from services.web.hardware import probe_local
    from services.web.system import FakeSystem, System, _run
    system = FakeSystem(units) if fake else System(units)
    services, info = await asyncio.gather(system.services(), system.info())
    local = await probe_local(_run) if hardware and not fake else {}
    return services, info, local


def status_lines(session, units, color, hardware=True):
    from services.web.hardware import assess
    services, info, local = asyncio.run(gather_system(units, session.fake, hardware))
    components = assess(local, session.facts.latest, time.time()) if hardware else []
    return logic.render_status(session.facts, services, info, components, [] if session.fake else interfaces(),
                               color=color, prefix=session.bus.prefix)


# --- commands ---

def cmd_status(args, cfg):
    session = Session(cfg, args.fake)
    session.start()
    time.sleep(1.2)            # retained facts arrive at once, the mic level once a second
    try:
        print("\n".join(status_lines(session, units_of(cfg), sys.stdout.isatty(), not args.no_hardware)))
    finally:
        session.close()


def cmd_watch(args, cfg):
    session = Session(cfg, args.fake)
    session.start()
    time.sleep(1.2)
    try:
        while True:
            lines = status_lines(session, units_of(cfg), True, hardware=False)
            sys.stdout.write("\033[H\033[2J" + "\n".join(lines) + "\n\n(Ctrl-C to quit)\n")
            sys.stdout.flush()
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        session.close()


def cmd_logs(args, cfg):
    unit = logic.unit_for(args.service, units_of(cfg))
    cmd = ["journalctl", "-u", unit, "-n", str(args.lines), "--no-pager", "-o", "short-iso"]
    if args.follow:
        cmd.append("-f")
    os.execvp(cmd[0], cmd)


def cmd_restart(args, cfg):
    unit = logic.unit_for(args.service, units_of(cfg))
    if unit not in units_of(cfg):
        raise SystemExit("picrawler: %s is not one of the robot's services" % unit)
    print("restarting %s ..." % unit)
    sys.exit(subprocess.call(["sudo", "systemctl", "restart", unit]))


def send_stop(session, sit, user):
    session.publish(STOP_TOPIC, {"id": os.urandom(8).hex(), "sit": sit, "reason": user[:64], "ts": time.time()})


def cmd_stop(args, cfg):
    session = Session(cfg, args.fake)
    session.start(subscribe=())
    send_stop(session, args.sit, logic.cli_user())
    time.sleep(0.3)
    session.close()
    print("stop sent%s" % (" (sit down)" if args.sit else ""))


def cmd_gait(args, cfg):
    """Show the gait, or switch it like the web UI (retained) and wait for the body's answer."""
    session = Session(cfg, args.fake)
    answered, state = threading.Event(), {}

    def on_message(suffix, payload, retain):
        if suffix == GAIT_STATE_TOPIC and (args.gait is None or not retain):     # retained: from before the switch
            state.update(payload)
            answered.set()

    session.handlers.append(on_message)
    session.start(subscribe=(GAIT_STATE_TOPIC,))
    if args.gait:
        time.sleep(0.3)                    # subscribed before the body answers
        session.publish(GAIT_TOPIC, {"gait": args.gait, "user": logic.cli_user(), "ts": time.time()}, 1, True)
    if args.fake:
        session.bus.inject(GAIT_STATE_TOPIC, {"gait": args.gait or "classic", "error": None})
    ok = answered.wait(GAIT_WAIT_S)
    session.close()
    if not ok:
        raise SystemExit("picrawler: no answer from the body (picrawler logs body)")
    print("gait: %s" % state.get("gait"))
    if state.get("error"):
        print("error: %s" % state["error"])
    if args.gait and state.get("gait") != args.gait:
        raise SystemExit(1)


def cmd_do(args, cfg):
    action = "fold" if args.command == "fold" else " ".join(args.action)
    if action not in logic.ACTIONS:
        raise SystemExit("picrawler: unknown action %r; one of: %s" % (action, ", ".join(logic.ACTIONS)))
    session = Session(cfg, args.fake)
    session.start(subscribe=())
    drive = logic.Drive(args.speed)
    session.publish(REMOTE_TOPIC, drive.payload(logic.cli_user(), action=action), 0)
    time.sleep(0.3)
    session.close()
    print("%s sent to the arbiter" % action)


def drive_line(session, drive):
    battery = session.facts.get("state/battery") or {}
    distance = (session.facts.get("sensor/ultrasonic/distance") or {}).get("cm")
    parts = ["%-10s" % drive.direction, "speed %3d" % drive.speed, "body: %s" % logic.motion_line(session.facts, False)]
    if battery.get("present"):
        parts.append("battery %s%%" % battery.get("percent", "?"))
    if isinstance(distance, (int, float)):
        parts.append("%3.0f cm" % distance)
    return "  ".join(parts)


def cmd_drive(args, cfg):
    from .term import RawKeys
    if not sys.stdin.isatty():
        raise SystemExit("picrawler: drive needs a terminal")
    session = Session(cfg, args.fake)
    session.start(subscribe=("status", "state/#", "sensor/ultrasonic/distance"))
    user = logic.cli_user()
    drive = logic.Drive(args.speed)
    print("WASD/arrows: walk (keeps going)   x: stand still   space: STOP   +/-: speed\n"
          "1 stand 2 sit 3 wave 4 dance 5 nod 6 shake head 7/8 look left/right 9/0 look up/down   q: quit\n")
    try:
        with RawKeys() as keys:
            while True:
                key = keys.read_key(DRIVE_TICK_S)
                event, value = drive.key(key) if key else (None, None)
                if event == "quit":
                    break
                if event == "stop":
                    send_stop(session, False, user)
                session.publish(REMOTE_TOPIC, drive.payload(user, action=value if event == "action" else None), 0)
                sys.stdout.write("\r\033[K" + drive_line(session, drive))
                sys.stdout.flush()
    finally:
        drive.stick = (0.0, 0.0)
        session.publish(REMOTE_TOPIC, drive.payload(user), 0)
        time.sleep(0.2)
        session.close()
        print()


def cmd_chat(args, cfg):
    session = Session(cfg, args.fake)
    session.start(subscribe=(REPLY_TOPIC, SPEECH_TOPIC))
    user = logic.cli_user()
    waiting = threading.Event()
    clear = "\r\033[K" if sys.stdout.isatty() else ""

    def show(suffix, payload, retain):
        if retain:
            return
        if suffix == REPLY_TOPIC and (args.all or logic.reply_for(payload, user)):
            mine = logic.reply_for(payload, user)
            tag = "robot" if mine else "robot (%s)" % payload.get("source", "?")
            extra = " [%s, %ss]" % (payload.get("brain", "?"), payload.get("seconds", "?")) if args.verbose else ""
            sys.stdout.write("%s%s: %s%s\n> " % (clear, tag, payload.get("text", ""), extra))
            sys.stdout.flush()
            if mine:
                waiting.set()
        elif suffix == SPEECH_TOPIC and args.all:
            sys.stdout.write("%s(heard) %s\n> " % (clear, payload.get("text", "")))
            sys.stdout.flush()

    session.handlers.append(show)
    print("Chat with the robot's agent. Commands like \"walk forward\" move it. Empty line or Ctrl-D quits.")
    try:
        while True:
            try:
                text = input("> ").strip()
            except EOFError:
                break
            if not text:
                break
            waiting.clear()
            session.publish(ASK_TOPIC, {"id": os.urandom(8).hex(), "text": text[:500], "user": user, "ts": time.time()})
            if args.fake:
                session.bus.inject(REPLY_TOPIC, {"text": "(fake) Okay: %s" % text, "request": text, "source": user,
                                                 "brain": "fake", "ts": time.time()})
            if not waiting.wait(args.timeout):
                print("(no answer within %ds; is the agent running? picrawler logs agent)" % args.timeout)
    except KeyboardInterrupt:
        print()
    finally:
        session.close()


def cmd_ask(args, cfg):
    session = Session(cfg, args.fake)
    session.start(subscribe=(REPLY_TOPIC,))
    user = logic.cli_user()
    answer = []
    done = threading.Event()

    def on_reply(suffix, payload, retain):
        if suffix == REPLY_TOPIC and not retain and logic.reply_for(payload, user):
            answer.append(payload)
            done.set()

    session.handlers.append(on_reply)
    text = " ".join(args.text)
    session.publish(ASK_TOPIC, {"id": os.urandom(8).hex(), "text": text[:500], "user": user, "ts": time.time()})
    if args.fake:
        session.bus.inject(REPLY_TOPIC, {"text": "(fake) Okay: %s" % text, "source": user, "ts": time.time()})
    ok = done.wait(args.timeout)
    session.close()
    if not ok:
        raise SystemExit("picrawler: no answer within %ds (picrawler logs agent)" % args.timeout)
    print(answer[0].get("text", ""))


def cmd_calibrate(args, cfg):
    """Start the calibrate_step mission and wait for its result (agent/mission ended)."""
    session = Session(cfg, args.fake)
    session.start(subscribe=(REPLY_TOPIC, MISSION_TOPIC))
    user = logic.cli_user()
    started, ended = [], threading.Event()
    result = {}

    def on_message(suffix, payload, retain):
        if retain:
            return
        if suffix == REPLY_TOPIC and logic.reply_for(payload, user) and not started:
            started.append(payload.get("text", ""))
            print(started[0], flush=True)
        elif suffix == MISSION_TOPIC and payload.get("event") == "ended" and payload.get("mission") == "calibrate_step":
            result.update(payload)
            ended.set()

    session.handlers.append(on_message)
    session.publish(ASK_TOPIC, {"id": os.urandom(8).hex(), "text": "kalibrieren", "user": user, "ts": time.time()})
    if args.fake:
        session.bus.inject(MISSION_TOPIC, {"event": "ended", "mission": "calibrate_step", "status": "done",
                                           "reason": "(fake) Ich mache etwa 4,6 Zentimeter pro Schritt."})
    ok = ended.wait(args.timeout)
    session.close()
    if not ok:
        raise SystemExit("picrawler: calibration did not finish within %ds (picrawler logs agent)" % args.timeout)
    print(result.get("reason") or result.get("status", ""))
    if result.get("status") != "done":
        raise SystemExit(1)


def cmd_mqtt(args, cfg):
    session = Session(cfg, args.fake)
    color = sys.stdout.isatty()

    def show(suffix, payload, retain):
        stamp = time.strftime("%H:%M:%S")
        flag = " (retained)" if retain else ""
        print("%s %s%s %s" % (stamp, logic.paint(suffix, "bold", color), flag, encode(payload)[:args.width]),
              flush=True)

    session.handlers.append(show)
    session.start(subscribe=args.topics or (ALL_TOPICS,))
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        session.close()


def cmd_current(args, cfg):
    """What the battery delivers, a line a second: mean and peak of that second."""
    session, seen = Session(cfg, args.fake), []
    session.handlers.append(lambda suffix, payload, retain: seen.append(payload) if suffix == CURRENT_TOPIC and not retain else None)
    session.start(subscribe=(CURRENT_TOPIC, CURRENT_STATUS))
    n, silent = 0, 0
    try:
        while args.count is None or n < args.count:
            time.sleep(0.1 if args.fake else 1.0)
            if args.fake:
                seen.append(dict(DEMO_CURRENT, ts=time.time()))
            second, seen[:] = list(seen), []
            if not second:
                silent += 1
                if silent == 3:
                    status = session.facts.get(CURRENT_STATUS) or {}
                    raise SystemExit("picrawler: no current sensor: %s" % (status.get("reason") or status.get("status")
                                                                         or "the service does not run (Ansible)"))
                continue
            silent, n = 0, n + 1
            a = sum(r["a"] for r in second) / len(second)
            watts = [r["w"] for r in second if r.get("w") is not None]
            reading = dict(second[-1], a=a, a_max=max(r["a_max"] for r in second), w=sum(watts) / len(watts) if watts else None,
                           over=any(r.get("over") for r in second))
            volts = "%.2f V" % reading["v"] if reading.get("v") is not None else "no voltage (V+ or VBS pin)"
            print("%s  %s  %s" % (time.strftime("%H:%M:%S"), volts, logic.current_text(reading)), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        session.close()


def cmd_battery_log(args, cfg):
    from . import batterylog
    session = Session(cfg, args.fake)
    try:
        batterylog.run(session, args)
    finally:
        session.close()


def cmd_memory(args, cfg):
    from . import memory
    memory.run(args)


def cmd_test(args, cfg):
    from . import hwtest
    if args.what == "imu":
        from . import imutest
        session = Session(cfg, args.fake)
        session.start(subscribe=(imutest.TOPIC, imutest.STATUS))
        try:
            good = imutest.run(session)
        except KeyboardInterrupt:
            raise SystemExit("\npicrawler: test ended") from None
        finally:
            session.close()
        if not good:
            raise SystemExit(1)
    elif args.what == "power":
        from . import powertest
        session = Session(cfg, args.fake)
        session.start(subscribe=(powertest.READING, powertest.MOTION, powertest.VISION))
        try:
            powertest.run(powertest.Bench(session), rounds=args.rounds)
        except powertest.Refused as e:
            raise SystemExit("picrawler: %s" % e) from None
        except KeyboardInterrupt:
            raise SystemExit("\npicrawler: test ended") from None
        finally:
            session.close()
    elif args.what == "map":
        print(hwtest.board_map(args.trig, args.echo))
        print()
        print(hwtest.servo_map())
        print()
        print(hwtest.ultrasonic_map(args.trig, args.echo))
    elif args.what == "servos":
        hwtest.run_servos(args, args.argv)
    else:
        hwtest.run_ultrasonic(args, args.argv)


def parser():
    p = argparse.ArgumentParser(prog="picrawler", description="Check and control the PiCrawler from a shell.",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="Without a command: status.")
    p.add_argument("--config", default=DEFAULT_CONFIG, help="default: %(default)s")
    p.add_argument("--fake", action="store_true", help="no broker (demo facts, for development)")
    sub = p.add_subparsers(dest="command")
    s = sub.add_parser("status", help="services, hardware, battery, network")
    s.add_argument("--no-hardware", action="store_true", help="skip the slower local probes (camera list)")
    s = sub.add_parser("watch", help="status, refreshed")
    s.add_argument("-n", "--interval", type=float, default=2.0)
    s = sub.add_parser("logs", help="journal of a service")
    s.add_argument("service", help="body, arbiter, agent, vision, web, hat, speech, gamepad, ...")
    s.add_argument("-f", "--follow", action="store_true")
    s.add_argument("-n", "--lines", type=int, default=50)
    s = sub.add_parser("restart", help="restart a service (sudo)")
    s.add_argument("service")
    s = sub.add_parser("stop", help="emergency stop")
    s.add_argument("--sit", action="store_true", help="also sit down")
    s = sub.add_parser("do", help="one action: %s" % ", ".join(logic.ACTIONS))
    s.add_argument("action", nargs="+")
    s.add_argument("--speed", type=int, default=70)
    s = sub.add_parser("fold", help="sit down and draw all legs in, to put the robot away")
    s.set_defaults(speed=40)
    s = sub.add_parser("gait", help="walking gait: show it, or switch it")
    s.add_argument("gait", nargs="?", choices=GAITS)
    s = sub.add_parser("drive", help="drive with the keyboard")
    s.add_argument("--speed", type=int, default=70)
    s = sub.add_parser("chat", help="talk to the agent")
    s.add_argument("--all", action="store_true", help="also show voice commands and their answers")
    s.add_argument("-v", "--verbose", action="store_true", help="show which brain answered and how long it took")
    s.add_argument("--timeout", type=int, default=60)
    s = sub.add_parser("ask", help="one question to the agent")
    s.add_argument("text", nargs="+")
    s.add_argument("--timeout", type=int, default=60)
    s = sub.add_parser("calibrate", help="measure the step length at a wall 50-150 cm ahead")
    s.add_argument("--timeout", type=int, default=120)
    s = sub.add_parser("mqtt", help="live MQTT messages")
    s.add_argument("topics", nargs="*", help="filters relative to crawler/<id>/, e.g. 'sensor/#'")
    s.add_argument("--width", type=int, default=200, help="cut payloads after this many characters")
    s = sub.add_parser("current", help="what the battery delivers, live (INA226)")
    s.add_argument("--count", type=int, help="end after this many lines")
    s = sub.add_parser("battery-log", help="CSV of pack voltage, Pi draw, motion and gait")
    s.add_argument("--out", help="CSV file (default: ~/battery-<date>-<time>.csv)")
    s.add_argument("--dir", help="run for good: one file per day in this folder (picrawler-battery-log.service)")
    s.add_argument("--keep-days", type=int, default=14, help="with --dir: delete older files")
    s.add_argument("-n", "--interval", type=float, default=1.0, help="seconds between rows")
    s.add_argument("--print-every", type=float, default=10.0, help="seconds between summary lines")
    s.add_argument("--poweroff-below", type=float, help="power off when the resting pack voltage stays below this")
    s.add_argument("--hold", type=float, default=60.0, help="seconds below --poweroff-below before powering off")
    s = sub.add_parser("memory", help="RAM per service from systemd's cgroups")
    s.add_argument("--csv", action="store_true", help="CSV instead of a table")
    s.add_argument("--all", action="store_true", help="every service, not only picrawler-* and mosquitto")
    s = sub.add_parser("test", help="hardware check: servos, ultrasonic, imu, power (watts of the vision card), map")
    s.add_argument("--rounds", type=int, default=3, help="power: repetitions")
    s.add_argument("what", choices=["servos", "ultrasonic", "imu", "power", "map"])
    s.add_argument("--channel", type=int, help="servos: only this channel (0-11)")
    s.add_argument("--board", default="auto", help="servos: auto, robot_hat or fusion_hat")
    s.add_argument("--trig", default="D1", help="ultrasonic: TRIG pin (D0-D3 or a GPIO number)")
    s.add_argument("--echo", default="D0", help="ultrasonic: ECHO pin")
    s.add_argument("--count", type=int, default=30, help="ultrasonic: readings")
    return p


COMMANDS = {"status": cmd_status, "watch": cmd_watch, "logs": cmd_logs, "restart": cmd_restart, "stop": cmd_stop,
            "do": cmd_do, "fold": cmd_do, "gait": cmd_gait, "drive": cmd_drive, "chat": cmd_chat, "ask": cmd_ask, "calibrate": cmd_calibrate,
            "mqtt": cmd_mqtt, "current": cmd_current, "battery-log": cmd_battery_log, "memory": cmd_memory,
            "test": cmd_test}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    args = parser().parse_args(argv)
    args.argv = argv       # `test` runs itself again under sudo
    if args.command is None:
        args.command, args.no_hardware = "status", False
    cfg = load_config(args.config, args.fake)
    COMMANDS[args.command](args, cfg)


if __name__ == "__main__":
    main()
