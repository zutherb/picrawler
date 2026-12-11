#!/usr/bin/env python3
"""Fall back to the PiCrawler hotspot when no known Wi-Fi is around.

    netwatch.py --hotspot picrawler-hotspot [--status /run/picrawler/network.json]

Standard library plus nmcli/iw. Rules:
- Connected to a known network and the gateway answers a ping: nothing to
  do. NetworkManager can report "connected" while the chip has stopped
  passing traffic; when the gateway has not answered for `stuck_s`, that
  counts as lost.
- Not connected for `boot_grace_s` after start (or later for `lost_s`):
  first switch the radio off and on once and give NetworkManager
  `reset_wait_s` more; only then bring the hotspot up. The Pi's brcmfmac
  chip sometimes stops answering (auth timeouts at boot, or after AP mode)
  until the radio is reset.
- Hotspot active and nobody connected to it for `idle_s`: every `retry_s`
  take it down and let NetworkManager try the known networks for
  `probe_s` (radio reset first, for the same reason); if that fails, the
  hotspot comes back. With a phone connected
  the hotspot stays, so the connection never drops under you.
- When a radio reset did not help, the next try within the same offline
  spell reloads the brcmfmac driver instead (deeper reset of the chip).
- Wi-Fi power saving is switched off at start and after every reset: the
  brcmfmac power save is a known cause of drops and missed packets.
- A button on the robot (services.sensor_hat, long press) creates the
  request file (--request): without a hotspot the hotspot comes up at once
  and stays until the next request, which goes back to the known networks.
The state goes to a JSON file for the OLED and the web UI.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HOTSPOT_IP = "10.42.0.1"


def run(*args, timeout=20):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


def wifi_state(interface):
    """('connected' | 'connecting' | 'disconnected' | 'unavailable', connection name)."""
    code, out = run("nmcli", "-t", "-f", "DEVICE,TYPE,STATE,CONNECTION", "device")
    if code != 0:
        return "unavailable", None
    for line in out.splitlines():
        parts = line.split(":")
        if len(parts) >= 4 and parts[0] == interface and parts[1] == "wifi":
            state = parts[2]
            connection = ":".join(parts[3:]) or None
            if state.startswith("connected"):
                return "connected", connection
            if state.startswith("connecting"):
                return "connecting", connection
            return ("unavailable" if state == "unavailable" else "disconnected"), None
    return "unavailable", None


def gateway(interface):
    """IPv4 default gateway on the interface, or None."""
    code, out = run("ip", "-4", "route", "show", "default", "dev", interface)
    if code != 0:
        return None
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0] == "default" and parts[1] == "via":
            return parts[2]
    return None


def reachable(interface):
    """True if the default gateway answers a ping, None if there is no gateway to ask."""
    gw = gateway(interface)
    if gw is None:
        return None
    for _ in range(2):
        if run("ping", "-c", "1", "-W", "2", "-I", interface, gw, timeout=5)[0] == 0:
            return True
    return False


def power_save_off(interface):
    run("iw", "dev", interface, "set", "power_save", "off")


def station_count(interface):
    code, out = run("iw", "dev", interface, "station", "dump")
    return sum(1 for line in out.splitlines() if line.startswith("Station")) if code == 0 else 0


def mode_of(state, connection, hotspot):
    if state == "connected":
        return "hotspot" if connection == hotspot else "client"
    return "connecting" if state == "connecting" else "none"


class Watch:
    """The decisions, without side effects (testable)."""

    def __init__(self, boot_grace_s=45, lost_s=20, idle_s=120, retry_s=600, probe_s=40, reset_wait_s=40,
                 stuck_s=60, start=0.0):
        self.boot_grace_s = boot_grace_s
        self.stuck_s = stuck_s
        self.reset_wait_s = reset_wait_s
        self.lost_s = lost_s
        self.idle_s = idle_s
        self.retry_s = retry_s
        self.probe_s = probe_s
        self.start = start
        self.offline_since = start
        self.hotspot_since = None
        self.last_station = None
        self.probing_since = None
        self.reset_at = None          # radio reset in this offline spell
        self.resets = 0               # resets in this offline spell without a working connection
        self.unreachable_since = None
        self.manual = False           # hotspot started by the button: no probing

    def request(self, mode, now):
        """The button was pressed: 'hotspot_up', 'leave_hotspot' or None.

        A hotspot that came up by itself is kept (no more probing) and the
        next press leaves it; otherwise the press starts the hotspot.
        """
        self.offline_since = self.probing_since = self.reset_at = self.unreachable_since = None
        self.resets = 0
        if mode == "hotspot" and self.manual:
            self.manual = False
            self.hotspot_since = None
            self.probing_since = now
            return "leave_hotspot"
        self.manual = True
        self.hotspot_since = now
        return None if mode == "hotspot" else "hotspot_up"

    def _reset(self, now):
        self.reset_at = now
        self.resets += 1
        return "reset_radio" if self.resets == 1 else "reload_driver"

    def decide(self, mode, stations, now, gateway_ok=None):
        """Returns 'reset_radio', 'reload_driver', 'hotspot_up', 'probe' or None.

        gateway_ok: in client mode, whether the gateway answered (None: unknown).
        """
        if mode == "client":
            self.manual = False
            self.offline_since = self.hotspot_since = self.probing_since = None
            if gateway_ok is False:
                if self.unreachable_since is None:
                    self.unreachable_since = now
                if now - self.unreachable_since >= self.stuck_s:
                    self.unreachable_since = None
                    return self._reset(now)
                return None
            self.unreachable_since = self.reset_at = None
            self.resets = 0
            return None
        self.unreachable_since = None
        if mode == "hotspot":
            self.offline_since = self.probing_since = self.reset_at = None
            self.resets = 0
            if self.manual:
                return None              # stays until the button is pressed again
            if self.hotspot_since is None:
                self.hotspot_since = now
            if stations > 0:
                self.last_station = now
            quiet_since = max(self.hotspot_since, self.last_station or self.hotspot_since)
            if now - self.hotspot_since >= self.retry_s and now - quiet_since >= self.idle_s:
                self.hotspot_since = None
                self.probing_since = now
                return "probe"
            return None
        if mode == "connecting" and self.reset_at is None:
            return None
        # mode == "none", or still connecting after the radio reset
        if self.reset_at is not None:
            if now - self.reset_at < self.reset_wait_s:
                return None
            self.reset_at = None
            self.offline_since = now
            return "hotspot_up"
        if mode == "connecting":
            return None
        if self.probing_since is not None:
            if now - self.probing_since < self.probe_s:
                return None          # give NetworkManager time to find a known network
            self.probing_since = None
            return "hotspot_up"
        if self.offline_since is None:
            self.offline_since = now
        grace = self.boot_grace_s if now - self.start < self.boot_grace_s else self.lost_s
        if now - self.offline_since >= grace:
            return self._reset(now)
        return None


def reset_radio(interface):
    """Switch Wi-Fi off and on and let NetworkManager pick a known network."""
    run("nmcli", "radio", "wifi", "off")
    time.sleep(3)
    run("nmcli", "radio", "wifi", "on")
    time.sleep(5)
    power_save_off(interface)
    run("nmcli", "device", "connect", interface, timeout=40)


def reload_driver(interface):
    """Unload and load the Wi-Fi driver: resets the chip when it no longer answers at all."""
    run("modprobe", "-r", "brcmfmac_wcc", timeout=30)     # newer kernels: vendor module on top
    run("modprobe", "-r", "brcmfmac", timeout=30)
    time.sleep(2)
    run("modprobe", "brcmfmac", timeout=30)
    for _ in range(20):                                  # wait for the interface to come back
        if os.path.exists("/sys/class/net/%s" % interface):
            break
        time.sleep(1)
    time.sleep(3)
    power_save_off(interface)
    run("nmcli", "device", "connect", interface, timeout=40)


def take_request(path):
    """True once per request file (it is removed)."""
    try:
        os.remove(path)
        return True
    except FileNotFoundError:
        return False
    except OSError as e:
        print("netwatch: cannot take %s: %s" % (path, e), flush=True)
        return False


def request_dir(path, group):
    """The request file's directory, writable for `group` (the robot's services)."""
    import grp
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    try:
        os.chown(directory, 0, grp.getgrnam(group).gr_gid)
        os.chmod(directory, 0o770)
    except (KeyError, OSError) as e:
        print("netwatch: request directory %s: %s" % (directory, e), flush=True)


def write_status(path, status):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(status, f)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description="PiCrawler Wi-Fi hotspot fallback")
    parser.add_argument("--hotspot", default="picrawler-hotspot", help="NetworkManager profile of the hotspot")
    parser.add_argument("--interface", default="wlan0")
    parser.add_argument("--status", default="/run/picrawler/network.json")
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--boot-grace", type=float, default=45)
    parser.add_argument("--retry", type=float, default=600)

    parser.add_argument("--stuck", type=float, default=60, help="gateway silent this long while connected: reset")
    parser.add_argument("--request", help="file the hotspot button creates (toggle the hotspot)")
    parser.add_argument("--request-group", default="picrawler", help="group that may create the request file")
    args = parser.parse_args()
    if args.request:
        request_dir(args.request, args.request_group)
        take_request(args.request)       # a press from before the start is stale

    watch = Watch(boot_grace_s=args.boot_grace, retry_s=args.retry, stuck_s=args.stuck, start=time.monotonic())
    power_save_off(args.interface)
    while True:
        state, connection = wifi_state(args.interface)
        mode = mode_of(state, connection, args.hotspot)
        stations = station_count(args.interface) if mode == "hotspot" else 0
        gateway_ok = reachable(args.interface) if mode == "client" else None
        if args.request and take_request(args.request):
            action = watch.request(mode, time.monotonic())
            print("netwatch: hotspot button pressed", flush=True)
        else:
            action = watch.decide(mode, stations, time.monotonic(), gateway_ok)
        if action == "leave_hotspot":
            print("netwatch: leaving the hotspot, looking for known Wi-Fi", flush=True)
            run("nmcli", "connection", "down", args.hotspot)
            reset_radio(args.interface)
        elif action == "reset_radio":
            print("netwatch: %s, resetting the radio" % (
                "gateway silent for %ds" % args.stuck if mode == "client" else "no Wi-Fi"), flush=True)
            reset_radio(args.interface)
        elif action == "reload_driver":
            print("netwatch: radio reset did not help, reloading the Wi-Fi driver", flush=True)
            reload_driver(args.interface)
        elif action == "hotspot_up":
            print("netwatch: %s, starting the hotspot" % ("button" if watch.manual else "no known Wi-Fi"), flush=True)
            run("nmcli", "connection", "up", args.hotspot, timeout=40)
        elif action == "probe":
            print("netwatch: hotspot idle, looking for known Wi-Fi", flush=True)
            run("nmcli", "connection", "down", args.hotspot)
            # NetworkManager picks the best known network (the hotspot
            # profile has autoconnect off, so it is never chosen here)
            reset_radio(args.interface)
        write_status(args.status, {
            "mode": mode, "connection": connection, "clients": stations,
            "ip": HOTSPOT_IP if mode == "hotspot" else None, "manual": watch.manual, "ts": time.time(),
        })
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
