"""Device test for milestone M-W1 against the real robot's web UI.

    python3 -m tests.device.web_mw1 [--url https://picrawler.local] [--user admin]
                                    [--viewer-user NAME] [--move]

Standard library only (runs on a laptop without aiohttp). Passwords come
from PICRAWLER_WEB_PASSWORD / PICRAWLER_VIEWER_PASSWORD or a prompt. TLS is
checked against the local CA (deploy/ansible/credentials/ca/ca.crt).

Checks, in the order of the M-W1 acceptance:
  login      CSRF-protected login works, a wrong password is refused,
             pages and API need a session, a POST without CSRF is refused
  live       live page, /api/me, server-sent events with the robot's status
  stream     the MJPEG stream delivers a JPEG frame (warning only when the
             vision service is off)
  log        object log page and /api/log
  stop       the emergency stop is accepted and the body reports not running;
             with --move the crawler first walks (remote control) and the
             time from the stop to "not running" is measured
  viewer     with --viewer-user: no admin pages, admin API refused
Nothing moves without --move. Exit code 1 when a check failed.
"""
import argparse
import getpass
import http.cookiejar
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_CA = os.path.join(os.path.dirname(__file__), "..", "..", "deploy", "ansible", "credentials", "ca", "ca.crt")
CSRF_RE = re.compile(r'name="csrf"\s+value="([^"]+)"')
JPEG_SOI = b"\xff\xd8\xff"
STOP_MAX_S = 1.0          # "stops within one frame" with margin for MQTT and SSE


# --- pure helpers (tests/test_device_web.py) ---

def login_csrf(html):
    """The hidden CSRF token of the login form, or None."""
    m = CSRF_RE.search(html or "")
    return m.group(1) if m else None


class SseParser:
    """Feed bytes, get (event, data) pairs; data is JSON-decoded when it parses."""

    def __init__(self):
        self._buf = b""

    def feed(self, chunk):
        self._buf += chunk
        events = []
        while b"\n\n" in self._buf:
            block, self._buf = self._buf.split(b"\n\n", 1)
            event, data = "message", []
            for line in block.decode("utf-8", "replace").splitlines():
                if line.startswith(":"):
                    continue
                key, _, value = line.partition(":")
                value = value[1:] if value.startswith(" ") else value
                if key == "event":
                    event = value
                elif key == "data":
                    data.append(value)
            if not data:
                continue
            text = "\n".join(data)
            try:
                events.append((event, json.loads(text)))
            except ValueError:
                events.append((event, text))
        return events


def motion_status(snapshot):
    """status of state/motion in the web's status snapshot, or None."""
    motion = (snapshot or {}).get("motion") if isinstance(snapshot, dict) else None
    return motion.get("status") if isinstance(motion, dict) else None


# --- HTTP ---

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Client:
    def __init__(self, base, ctx):
        self.base = base.rstrip("/")
        self.jar = http.cookiejar.CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx),
                                                  urllib.request.HTTPCookieProcessor(self.jar), NoRedirect())
        self.csrf = None

    def request(self, method, path, body=None, form=None, csrf=True, timeout=10, stream=False):
        """(status, headers, body bytes or the open response when stream)."""
        headers, data = {}, None
        if form is not None:
            data = urllib.parse.urlencode(form).encode()
            headers["Content-Type"] = "application/x-www-form-urlencoded"
        elif body is not None:
            data = json.dumps(body).encode()
            headers["Content-Type"] = "application/json"
        if method == "POST" and csrf and self.csrf:
            headers["X-CSRF-Token"] = self.csrf
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        try:
            resp = self.opener.open(req, timeout=timeout)
        except urllib.error.HTTPError as e:      # 3xx (no redirects followed), 4xx, 5xx
            return e.code, e.headers, e.read()
        if stream:
            return resp.status, resp.headers, resp
        with resp:
            return resp.status, resp.headers, resp.read()

    def login(self, user, password):
        """True when the server set a session and redirected to /."""
        status, _, html = self.request("GET", "/login")
        token = login_csrf(html.decode("utf-8", "replace")) if status == 200 else None
        if not token:
            return False
        status, headers, _ = self.request("POST", "/login", form={"csrf": token, "user": user, "password": password},
                                          csrf=False)
        if status != 302 or headers.get("Location") != "/":
            return False
        status, _, body = self.request("GET", "/api/me")
        if status != 200:
            return False
        self.csrf = json.loads(body).get("csrf")
        return True

    def events(self, seconds, want=lambda e, d: False):
        """SSE events for up to `seconds`, stopping early when want(event, data)."""
        status, _, resp = self.request("GET", "/events", stream=True, timeout=seconds + 5)
        if status != 200:
            return []
        parser, got, end = SseParser(), [], time.monotonic() + seconds
        try:
            while time.monotonic() < end:
                chunk = resp.read1(4096)
                if not chunk:
                    break
                for event, data in parser.feed(chunk):
                    got.append((event, data))
                    if want(event, data):
                        return got
        finally:
            resp.close()
        return got


# --- checks ---

class Report:
    def __init__(self):
        self.failed = 0

    def ok(self, name, detail=""):
        print("  ok    %s%s" % (name, ": " + detail if detail else ""), flush=True)

    def warn(self, name, detail):
        print("  warn  %s: %s" % (name, detail), flush=True)

    def fail(self, name, detail):
        self.failed += 1
        print("  FAIL  %s: %s" % (name, detail), flush=True)

    def check(self, name, condition, detail="", failure=""):
        (self.ok(name, detail) if condition else self.fail(name, failure or detail))
        return condition


def check_login(args, ctx, password, r):
    print("login")
    anon = Client(args.url, ctx)
    status, headers, _ = anon.request("GET", "/")
    r.check("page without session goes to /login", status == 302 and headers.get("Location") == "/login",
            failure="status %s, Location %s" % (status, headers.get("Location")))
    status, _, _ = anon.request("GET", "/api/me")
    r.check("API without session refused", status == 401, failure="status %s" % status)
    status, _, _ = anon.request("POST", "/api/stop", body={})
    r.check("stop without session refused", status == 401, failure="status %s" % status)
    r.check("wrong password refused", not Client(args.url, ctx).login(args.user, password + "-wrong"))
    admin = Client(args.url, ctx)
    if not r.check("login as %s" % args.user, admin.login(args.user, password), failure="no session"):
        return None
    saved, admin.csrf = admin.csrf, "wrong"
    status, _, _ = admin.request("POST", "/api/stop", body={})
    admin.csrf = saved
    r.check("POST with a wrong CSRF token refused", status == 403, failure="status %s" % status)
    return admin


def check_live(admin, r):
    print("live")
    for path in ("/", "/log"):
        status, _, body = admin.request("GET", path)
        r.check("page %s" % path, status == 200 and b"<html" in body.lower(), failure="status %s" % status)
    status, _, body = admin.request("GET", "/api/me")
    me = json.loads(body) if status == 200 else {}
    r.check("/api/me", me.get("role") == "admin", "%s, role %s" % (me.get("user"), me.get("role")),
            failure="status %s, %s" % (status, me))
    got = admin.events(8, lambda e, d: e == "status")
    snapshot = next((d for e, d in got if e == "status"), None)
    if r.check("server-sent events with status", isinstance(snapshot, dict), failure="no status event in 8 s"):
        body = snapshot.get("body") or {}
        r.check("body online", body.get("status") == "online", failure="body status %r" % body.get("status"))
        r.ok("motion", "%s" % motion_status(snapshot))
    return snapshot


def check_stream(admin, r):
    print("stream")
    try:
        status, headers, resp = admin.request("GET", "/stream.mjpg", stream=True, timeout=10)
    except OSError as e:
        r.fail("stream", str(e))
        return
    if status == 503:
        r.warn("stream", "vision stream unavailable (vision service off?)")
        return
    if status != 200:
        r.fail("stream", "status %s" % status)
        return
    data, end = b"", time.monotonic() + 8
    try:
        while JPEG_SOI not in data and time.monotonic() < end and len(data) < 2_000_000:
            chunk = resp.read1(65536)
            if not chunk:
                break
            data += chunk
    finally:
        resp.close()
    r.check("stream delivers a JPEG frame", JPEG_SOI in data,
            headers.get("Content-Type", ""), failure="no JPEG in %d bytes" % len(data))


def check_log(admin, r):
    print("log")
    status, _, body = admin.request("GET", "/api/log")
    try:
        rows = json.loads(body) if status == 200 else None
    except ValueError:
        rows = None
    count = len(rows) if isinstance(rows, list) else len((rows or {}).get("rows", [])) if isinstance(rows, dict) else None
    r.check("/api/log", status == 200 and rows is not None, "%s entries" % count, failure="status %s" % status)


def wait_motion(admin, predicate, seconds, since=None):
    """(seconds from `since` (default: now) until predicate(motion status)
    held, last status), or (None, last status). The web pushes the status
    every 0.2 s at most, so that is the resolution."""
    start, last = since if since is not None else time.monotonic(), [None]

    def want(event, data):
        if event != "status":
            return False
        last[0] = motion_status(data)
        return predicate(last[0])

    got = admin.events(seconds, want)
    held = any(e == "status" and predicate(motion_status(d)) for e, d in got)
    return (time.monotonic() - start if held else None), last[0]


def check_stop(admin, args, r):
    print("stop" + (" (the crawler walks!)" if args.move else ""))
    if args.move:
        status, _, _ = admin.request("POST", "/api/remote", body={"x": 0, "y": 0, "action": "stand"})
        r.check("remote: stand", status == 200, failure="status %s" % status)
        time.sleep(3)
        end = time.monotonic() + 2.5
        while time.monotonic() < end:     # hold the stick forward like the remote page does
            admin.request("POST", "/api/remote", body={"x": 0, "y": 0.6, "speed": 60})
            time.sleep(0.2)
        held, last = wait_motion(admin, lambda s: s == "running", 3)
        if not r.check("crawler walks", held is not None, failure="motion %r" % last):
            admin.request("POST", "/api/stop", body={})
            return
    sent = time.monotonic()
    status, _, body = admin.request("POST", "/api/stop", body={})
    r.check("emergency stop accepted", status == 200, failure="status %s %s" % (status, body[:80]))
    took, last = wait_motion(admin, lambda s: s is not None and s != "running", 5, since=sent)
    if took is None:
        r.fail("crawler not running after stop", "motion %r after 5 s" % last)
    elif args.move:
        r.check("stopped within %.1f s" % STOP_MAX_S, took <= STOP_MAX_S, "%.2f s, motion %s" % (took, last),
                failure="%.2f s" % took)
    else:
        r.ok("crawler not running after stop", "motion %s" % last)


def check_viewer(args, ctx, r):
    print("viewer")
    password = os.environ.get("PICRAWLER_VIEWER_PASSWORD") or getpass.getpass("password for %s: " % args.viewer_user)
    viewer = Client(args.url, ctx)
    if not r.check("login as %s" % args.viewer_user, viewer.login(args.viewer_user, password), failure="no session"):
        return
    status, _, body = viewer.request("GET", "/api/me")
    r.check("role viewer", status == 200 and json.loads(body).get("role") == "viewer", failure="status %s" % status)
    for path in ("/admin", "/system", "/mqtt"):
        status, headers, _ = viewer.request("GET", path)
        r.check("no admin page %s" % path, status == 302 and headers.get("Location") == "/",
                failure="status %s" % status)
    for path in ("/api/system", "/api/mqtt/topics", "/api/bluetooth"):
        status, _, _ = viewer.request("GET", path)
        r.check("admin API %s refused" % path, status == 403, failure="status %s" % status)
    status, _, _ = viewer.request("POST", "/api/stop", body={})
    r.check("viewer may still stop", status == 200, failure="status %s" % status)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--url", default="https://picrawler.local")
    p.add_argument("--user", default="admin")
    p.add_argument("--viewer-user", help="also check a viewer account")
    p.add_argument("--ca", default=DEFAULT_CA, help="CA certificate (default: %(default)s)")
    p.add_argument("--insecure", action="store_true", help="skip the TLS check")
    p.add_argument("--move", action="store_true", help="let the crawler walk before the emergency stop")
    args = p.parse_args(argv)

    if args.insecure:
        ctx = ssl._create_unverified_context()
    else:
        ctx = ssl.create_default_context(cafile=args.ca if os.path.isfile(args.ca) else None)
    password = os.environ.get("PICRAWLER_WEB_PASSWORD") or getpass.getpass("password for %s: " % args.user)

    r = Report()
    print("M-W1 device test against %s" % args.url)
    admin = check_login(args, ctx, password, r)
    if admin:
        check_live(admin, r)
        check_stream(admin, r)
        check_log(admin, r)
        check_stop(admin, args, r)
    if args.viewer_user:
        check_viewer(args, ctx, r)
    else:
        print("viewer\n  skip  no --viewer-user (\"viewer cannot access admin pages\" not checked)")
    print("\n%s" % ("all checks passed" if not r.failed else "%d check(s) failed" % r.failed))
    return 1 if r.failed else 0


if __name__ == "__main__":
    sys.exit(main())
