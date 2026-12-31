"""aiohttp application: pages, login, SSE, stream proxy and JSON API."""
import asyncio
import contextlib
import functools
import json
import os
import secrets
import tempfile
import time

from aiohttp import ClientError, ClientSession, ClientTimeout, web

from services.common.mqtt import encode

from .bluetooth import BluetoothError
from .hardware import assess
from .recorder import MjpegParser, Recorder, RecorderError
from .system import SystemActionError
from .utterances import UtteranceError, UtteranceStore

STATIC = os.path.join(os.path.dirname(__file__), "static")
SESSION = web.RequestKey("session", dict) if hasattr(web, "RequestKey") else "session"
COOKIE = "picrawler_session"
LOGIN_CSRF_COOKIE = "picrawler_login_csrf"
LOGIN_CSRF_MAX_AGE_S = 300
PUBLIC_PATHS = ("/login", "/ca.crt")
VISION_MODES = ("detect", "pose", "off")
LANGUAGES = ("de", "en")          # speech languages with a model set (config/language)
BRAINS = ("auto", "functiongemma", "chat", "litert-lm", "claude", "openai-compatible")     # config/brain
GAITS = ("auto", "classic", "policy", "trot", "climb")     # walking gaits of the body (config/gait, services/body/walker.py)
BT_ACTIONS = ("pair", "connect", "disconnect", "remove")
REMOTE_ACTIONS = ("stand", "sit", "fold", "wave", "dance", "push up", "look left", "look right", "look up", "look down",
                  "nod", "shake head", "excited")
SIT_BEFORE_POWEROFF_S = 3.0
SSE_KEEPALIVE_S = 15.0
MAX_JOURNAL_FOLLOWERS = 4         # each one is a journalctl -f process on the Pi
CSP = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
       "connect-src 'self'; frame-ancestors 'none'; form-action 'self'")


class Hub:
    """Fan-out of server-sent events to all connected browsers."""

    def __init__(self):
        self.clients = set()

    def push(self, event, data):
        message = "event: %s\ndata: %s\n\n" % (event, encode(data))
        for queue in list(self.clients):
            if queue.full():
                continue   # a slow browser misses updates instead of blocking everyone
            queue.put_nowait(message)


def json_error(status, message):
    return web.json_response({"error": message}, status=status)


def requires_admin(handler):
    @functools.wraps(handler)
    async def wrapper(self, request):
        if request[SESSION]["role"] != "admin":
            return json_error(403, "admin only")
        return await handler(self, request)
    return wrapper


async def read_json(request):
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        raise web.HTTPBadRequest(text="invalid JSON")
    if not isinstance(body, dict):
        raise web.HTTPBadRequest(text="expected a JSON object")
    return body


class WebApp:

    def __init__(self, cfg, users, sessions, limiter, state, hub, bus, bluetooth, system, store, fake=False,
                 monitor=None, debug_hub=None):
        self.cfg = cfg
        self.http_cfg = cfg.get("http", {})
        self.users = users
        self.sessions = sessions
        self.limiter = limiter
        self.state = state
        self.hub = hub
        self.bus = bus
        self.bluetooth = bluetooth
        self.system = system
        self.demo = None                  # services/web/demo.py DemoPlayer in the mock
        self.metrics = None               # services/web/metrics.py MetricsHistory, set by serve()
        self.store = store
        self.fake = fake
        self.journal_followers = 0
        self.monitor = monitor
        self.debug_hub = debug_hub or Hub()
        self.secure_cookie = bool(self.http_cfg.get("cert"))
        self.vision_stream = self.http_cfg.get("vision_stream", "http://127.0.0.1:8081/stream.mjpg")
        self._tasks = set()
        rec_cfg = cfg.get("recording", {})
        self.recorder = Recorder(rec_cfg.get("dir", "/var/lib/picrawler-web/recordings"), self.camera_frames,
                                 rec_cfg, on_change=lambda status: self.hub.push("recording", status))
        self.utterances = UtteranceStore(cfg.get("speech", {}).get("archive_dir", ""))
        state.on_detections = lambda payload: self.recorder.add_detections(payload)
        state.on_pose = lambda payload: self.recorder.add_pose(payload)
        state.on_gesture = lambda payload: self.recorder.add_gesture(payload)
        state.on_map = lambda payload: self.recorder.add_map(payload)

    def build(self):
        app = web.Application(middlewares=[self.security_headers, self.authenticate], client_max_size=64 * 1024)
        r = app.router
        r.add_get("/login", self.login_page)
        r.add_get("/ca.crt", self.ca_cert)
        r.add_post("/login", self.login)
        r.add_post("/logout", self.logout)
        r.add_get("/", self.page("live.html"))
        r.add_get("/log", self.page("log.html"))
        r.add_get("/admin", self.page("admin.html", admin=True))
        r.add_get("/mqtt", self.page("mqtt.html", admin=True))
        r.add_get("/remote", self.page("remote.html", admin=True))
        r.add_get("/videos", self.page("videos.html", admin=True))
        r.add_get("/system", self.page("system.html", admin=True))
        r.add_get("/speech", self.page("speech.html", admin=True))
        r.add_get("/api/utterances", self.utterance_list)
        r.add_get("/api/utterances/export.zip", self.utterance_export)
        r.add_get("/utterances/{day}/{name}.wav", self.utterance_wav)
        r.add_post("/api/utterances/{day}/{name}/label", self.utterance_label)
        r.add_post("/api/utterances/{day}/{name}/delete", self.utterance_delete)
        r.add_get("/api/speech/mics", self.speech_mics)
        r.add_post("/api/speech/microphone", self.speech_microphone)
        r.add_get("/api/metrics", self.metrics_json)
        r.add_get("/recordings/{name}", self.recording_file)
        r.add_get("/api/recordings", self.recordings)
        r.add_post("/api/recording/start", self.recording_start)
        r.add_post("/api/recording/stop", self.recording_stop)
        r.add_post("/api/recordings/{rec_id}/delete", self.recording_delete)
        r.add_get("/api/recordings/{rec_id}/boxes", self.recording_boxes)
        r.add_get("/api/recordings/{rec_id}/poses", self.recording_poses)
        r.add_get("/api/recordings/{rec_id}/map", self.recording_map)
        r.add_get("/stream.mjpg", self.stream)
        r.add_get("/events", self.events)
        r.add_get("/api/me", self.me)
        r.add_get("/api/log", self.log_json)
        r.add_get("/api/log.csv", self.log_csv)
        r.add_get("/api/log/labels", self.log_labels)
        r.add_post("/api/stop", self.stop)
        r.add_post("/api/vision/mode", self.vision_mode)
        r.add_post("/api/vision/privacy", self.vision_privacy)
        r.add_post("/api/vision/imprint", self.vision_imprint)
        r.add_post("/api/agent/ask", self.agent_ask)
        r.add_post("/api/language", self.language)
        r.add_post("/api/brain", self.brain)
        r.add_post("/api/gait", self.gait)
        r.add_post("/api/remote", self.remote)
        r.add_post("/api/map/scan", self.map_scan)
        r.add_get("/api/bluetooth", self.bt_devices)
        r.add_post("/api/bluetooth/scan", self.bt_scan)
        r.add_post("/api/bluetooth/{action}", self.bt_action)
        r.add_get("/api/mqtt/topics", self.mqtt_topics)
        r.add_get("/api/mqtt/messages", self.mqtt_messages)
        r.add_get("/api/mqtt/events", self.mqtt_events)
        r.add_post("/api/mqtt/clear", self.mqtt_clear)
        r.add_get("/api/display", self.display_frame)
        r.add_get("/api/system", self.system_info)
        r.add_get("/api/system/hardware", self.system_hardware)
        r.add_get("/api/system/journal", self.system_journal)
        r.add_get("/api/system/journal/follow", self.system_journal_follow)
        r.add_post("/api/system/restart", self.system_restart)
        r.add_post("/api/system/unit", self.system_unit)
        r.add_post("/api/system/power", self.system_power)
        r.add_static("/static/", STATIC)
        return app

    # --- middleware ---

    @web.middleware
    async def security_headers(self, request, handler):
        try:
            response = await handler(request)
        except web.HTTPException as e:
            response = e
        if not response.prepared:
            if request.path.startswith("/static/"):
                # revalidate every time (cheap 304 via ETag), so an update of
                # app.js never meets a cached older page script
                response.headers.setdefault("Cache-Control", "no-cache")
            response.headers.setdefault("Content-Security-Policy", CSP)
            response.headers.setdefault("X-Content-Type-Options", "nosniff")
            response.headers.setdefault("Referrer-Policy", "no-referrer")
            response.headers.setdefault("X-Frame-Options", "DENY")
            response.headers.setdefault(
                "Permissions-Policy",
                "camera=(), microphone=(), geolocation=(), usb=(), serial=()")
            if request.scheme == "https" or request.headers.get("X-Forwarded-Proto") == "https":
                response.headers.setdefault(
                    "Strict-Transport-Security", "max-age=31536000; includeSubDomains")
        if isinstance(response, web.HTTPException):
            raise response
        return response

    @web.middleware
    async def authenticate(self, request, handler):
        path = request.path
        if path in PUBLIC_PATHS or path.startswith("/static/"):
            return await handler(request)
        session = self.sessions.get(request.cookies.get(COOKIE))
        if session is None:
            if path.startswith("/api/") or path in ("/events", "/stream.mjpg") or request.method != "GET":
                return json_error(401, "login required")
            raise web.HTTPFound("/login")
        if request.method == "POST" and request.headers.get("X-CSRF-Token") != session["csrf"]:
            return json_error(403, "missing or wrong CSRF token")
        request[SESSION] = session
        return await handler(request)

    # --- login ---

    async def login_page(self, request):
        with open(os.path.join(STATIC, "login.html"), "r", encoding="utf-8") as f:
            html = f.read()
        token = secrets.token_urlsafe(24)
        response = web.Response(text=html.replace("{{LOGIN_CSRF}}", token), content_type="text/html")
        response.set_cookie(LOGIN_CSRF_COOKIE, token, httponly=True, samesite="Strict",
                             secure=self.secure_cookie, max_age=LOGIN_CSRF_MAX_AGE_S, path="/login")
        return response

    async def ca_cert(self, request):
        """The local CA's certificate (public), so phones and laptops can trust
        the robot: iOS offers it as a profile, macOS opens Keychain Access."""
        path = self.http_cfg.get("ca_cert")
        if not path or not os.path.isfile(path):
            raise web.HTTPNotFound(text="no local CA configured")
        return web.FileResponse(path, headers={"Content-Type": "application/x-x509-ca-cert",
                                               "Content-Disposition": 'attachment; filename="picrawler-ca.crt"'})

    async def login(self, request):
        if not self.limiter.allow(request.remote or "?"):
            self.store.add_event("login", "rate limited, ip=%s" % (request.remote or "?"), time.time())
            response = web.HTTPFound("/login?error=rate")
            response.headers["Retry-After"] = str(self.limiter.retry_after(request.remote or "?") or 60)
            raise response
        # Only plain form posts (browser form, iOS app). Multipart is refused before
        # aiohttp parses it: its multipart handling had pre-auth DoS bugs
        # (CVE-2026-111066, CVE-2026-34516), and a login has no files to upload.
        if request.content_type != "application/x-www-form-urlencoded":
            self.store.add_event("login", "refused %s body, ip=%s" % (request.content_type[:60],
                                                                     request.remote or "?"), time.time())
            raise web.HTTPUnsupportedMediaType(text="login expects application/x-www-form-urlencoded")
        form = await request.post()
        login_csrf_cookie = request.cookies.get(LOGIN_CSRF_COOKIE)
        if not login_csrf_cookie or str(form.get("csrf", "")) != login_csrf_cookie:
            self.store.add_event("login", "CSRF mismatch, ip=%s" % (request.remote or "?"), time.time())
            raise web.HTTPFound("/login?error=1")
        user, password = str(form.get("user", "")).strip().lower(), str(form.get("password", ""))
        role = await asyncio.get_running_loop().run_in_executor(None, self.users.check, user, password)
        if role is None:
            self.store.add_event("login", "failed for user=%r, ip=%s" % (user[:64], request.remote or "?"), time.time())
            raise web.HTTPFound("/login?error=1")
        self.store.add_event("login", "ok for user=%s role=%s" % (user, role), time.time())
        token = self.sessions.create(user, role)
        response = web.HTTPFound("/")
        response.set_cookie(COOKIE, token, httponly=True, samesite="Strict", secure=self.secure_cookie, path="/")
        response.del_cookie(LOGIN_CSRF_COOKIE, path="/login")
        raise response

    async def logout(self, request):
        self.sessions.drop(request.cookies.get(COOKIE))
        response = web.json_response({"ok": True})
        response.del_cookie(COOKIE, path="/")
        return response

    async def me(self, request):
        s = request[SESSION]
        return web.json_response({"user": s["user"], "role": s["role"], "csrf": s["csrf"]})

    # --- pages ---

    def page(self, name, admin=False):
        async def handler(request):
            if admin and request[SESSION]["role"] != "admin":
                raise web.HTTPFound("/")
            return web.FileResponse(os.path.join(STATIC, name), headers={"Cache-Control": "no-store"})
        return handler

    # --- live data ---

    async def events(self, request):
        recent = list(reversed(self.store.query(limit=30)))
        initial = [("status", dict(self.state.snapshot, features=self.state.features())), ("history", recent), ("recording", self.recorder.status)]
        if self.state.local_map is not None:
            initial.append(("map", self.state.local_map))
        if self.state.world_map is not None:
            initial.append(("world", self.state.world_map))
        if self.state.room_map is not None:
            initial.append(("room", self.state.room_map))
        if self.state.rooms is not None:
            initial.append(("rooms", self.state.rooms))
        return await self.sse(request, self.hub, initial)

    async def sse(self, request, hub, initial=(), queue_size=200):
        response = web.StreamResponse(headers={
            "Content-Type": "text/event-stream", "Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        await response.prepare(request)
        queue = asyncio.Queue(maxsize=queue_size)
        hub.clients.add(queue)
        try:
            for event, data in initial:
                await response.write(("event: %s\ndata: %s\n\n" % (event, encode(data))).encode())
            while True:
                try:
                    message = await asyncio.wait_for(queue.get(), SSE_KEEPALIVE_S)
                except asyncio.TimeoutError:
                    message = ": keepalive\n\n"
                await response.write(message.encode())
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            hub.clients.discard(queue)
        return response

    async def stream(self, request):
        response = None
        try:
            async with ClientSession(timeout=ClientTimeout(total=None, sock_connect=3)) as client:
                async with client.get(self.vision_stream) as upstream:
                    if upstream.status != 200:
                        return json_error(503, "vision stream unavailable")
                    response = web.StreamResponse(headers={
                        "Content-Type": upstream.headers.get("Content-Type", "multipart/x-mixed-replace"),
                        "Cache-Control": "no-store"})
                    await response.prepare(request)
                    async for chunk in upstream.content.iter_any():
                        await response.write(chunk)
        except (ClientError, OSError, asyncio.TimeoutError):
            # Before streaming started: the vision service is not reachable.
            # After that: the browser went away, nothing to do.
            if response is None:
                if self.fake:
                    return await self._fake_stream(request)
                return json_error(503, "vision stream unavailable")
        return response

    async def _fake_frames(self):
        from services.vision.camera import TESTCARD
        with open(TESTCARD, "rb") as f:
            testcard = f.read()
        while True:
            yield self.demo.frame() if self.demo else testcard
            await asyncio.sleep(1.0 / self.demo.fps if self.demo else 0.2)

    async def _fake_stream(self, request):
        response = web.StreamResponse(headers={"Content-Type": "multipart/x-mixed-replace; boundary=frame"})
        await response.prepare(request)
        try:
            async for frame in self._fake_frames():
                await response.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n"
                                     % (len(frame), frame))
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        return response

    async def camera_frames(self):
        """JPEG frames of the camera stream as the browser gets them (for recordings)."""
        try:
            async with ClientSession(timeout=ClientTimeout(total=None, sock_connect=3, sock_read=10)) as client:
                async with client.get(self.vision_stream) as upstream:
                    if upstream.status != 200:
                        raise ClientError("vision stream answered %d" % upstream.status)
                    parser = MjpegParser()
                    async for chunk in upstream.content.iter_any():
                        for frame in parser.feed(chunk):
                            yield frame
                    return
        except (ClientError, OSError, asyncio.TimeoutError):
            if not self.fake:
                raise
        async for frame in self._fake_frames():
            yield frame

    # --- recordings ---

    @requires_admin
    async def recording_start(self, request):
        blur = (self.state.snapshot.get("vision") or {}).get("blur_faces")
        try:
            return web.json_response(await self.recorder.start(request[SESSION]["user"], blur_faces=blur,
                                                                local_map=self.state.local_map))
        except RecorderError as e:
            return json_error(e.status, str(e))

    @requires_admin
    async def recording_stop(self, request):
        try:
            return web.json_response(await self.recorder.stop("stopped by %s" % request[SESSION]["user"]))
        except RecorderError as e:
            return json_error(e.status, str(e))

    @requires_admin
    async def recordings(self, request):
        return web.json_response({"recordings": self.recorder.list(), "usage": self.recorder.usage(),
                                  "recording": self.recorder.status})

    @requires_admin
    async def recording_delete(self, request):
        try:
            self.recorder.delete(request.match_info["rec_id"])
        except RecorderError as e:
            return json_error(e.status, str(e))
        return web.json_response({"ok": True})

    @requires_admin
    async def recording_boxes(self, request):
        try:
            track = self.recorder.boxes(request.match_info["rec_id"])
        except RecorderError as e:
            return json_error(e.status, str(e))
        return web.json_response({"track": track}, headers={"Cache-Control": "private, max-age=3600"})

    @requires_admin
    async def recording_poses(self, request):
        try:
            track = self.recorder.poses(request.match_info["rec_id"])
        except RecorderError as e:
            return json_error(e.status, str(e))
        return web.json_response({"track": track}, headers={"Cache-Control": "private, max-age=3600"})

    @requires_admin
    async def recording_map(self, request):
        try:
            track = self.recorder.map_track(request.match_info["rec_id"])
        except RecorderError as e:
            return json_error(e.status, str(e))
        return web.json_response({"track": track}, headers={"Cache-Control": "private, max-age=3600"})

    async def recording_file(self, request):
        if request[SESSION]["role"] != "admin":
            return json_error(403, "admin only")
        rec_id, _, ext = request.match_info["name"].rpartition(".")
        path = self.recorder.path(rec_id, ext) if ext in ("mp4", "jpg") else None
        if path is None or not os.path.isfile(path):
            return json_error(404, "no such recording")
        headers = {"Cache-Control": "private, max-age=3600"}
        if ext == "mp4" and request.query.get("download"):
            headers["Content-Disposition"] = 'attachment; filename="picrawler-%s.mp4"' % rec_id
        return web.FileResponse(path, headers=headers)

    # --- speech archive (services/web/utterances.py) ---

    @staticmethod
    def _utt_id(request):
        return "%s/%s" % (request.match_info["day"], request.match_info["name"])

    @requires_admin
    async def utterance_list(self, request):
        q = request.query
        try:
            offset, limit = int(q.get("offset", 0)), int(q.get("limit", 50))
        except ValueError:
            return json_error(400, "offset and limit must be numbers")
        speech = self.state.snapshot["sensors"].get("speech") or {}
        try:
            data = self.utterances.list(q.get("filter", "all"), offset, limit)
        except UtteranceError as e:
            return json_error(e.status, str(e))
        data.update(enabled=self.utterances.enabled, recording=speech.get("recording"),
                    sensor=speech.get("status"))
        return web.json_response(data)

    @requires_admin
    async def utterance_wav(self, request):
        try:
            path = self.utterances.wav_path(self._utt_id(request), request.query.get("mic") or None)
        except UtteranceError as e:
            return json_error(e.status, str(e))
        headers = {"Cache-Control": "private, max-age=3600", "Content-Type": "audio/wav"}
        if request.query.get("download"):
            headers["Content-Disposition"] = 'attachment; filename="utterance-%s%s.wav"' % (
                self._utt_id(request).replace("/", "_"), "-" + request.query["mic"] if request.query.get("mic") else "")
        return web.FileResponse(path, headers=headers)

    @requires_admin
    async def speech_mics(self, request):
        """Microphones of the speech sensor: live levels, the forced/auto mode
        and how each did on the labeled recordings (utterances.mic_stats)."""
        speech = self.state.snapshot["sensors"].get("speech") or {}
        levels = self.state.mic_levels[-1][1] if self.state.mic_levels else {}
        try:
            stats = await asyncio.get_running_loop().run_in_executor(None, self.utterances.mic_stats)
        except UtteranceError as e:
            return json_error(e.status, str(e))
        return web.json_response({"sensor": speech.get("status"), "mode": speech.get("mode", "auto"),
                                  "listening": speech.get("listening", True), "volume": speech.get("volume"),
                                  "level": {k: levels.get(k) for k in ("rms_db", "noise_db", "threshold_db")},
                                  "microphones": speech.get("microphones") or {},
                                  "levels": levels.get("mics") or {}, "stats": stats})

    @requires_admin
    async def speech_microphone(self, request):
        """auto: the speech sensor picks per utterance; a name forces that microphone;
        off: the sensor releases the microphone (for recordings with other tools).
        volume: capture volume of the USB microphones in percent. What the request
        leaves out stays as the sensor reports it. Retained."""
        body = await read_json(request)
        speech = self.state.snapshot["sensors"].get("speech") or {}
        mode, volume = body.get("mode", speech.get("mode", "auto")), body.get("volume", speech.get("volume"))
        if volume is not None and (not isinstance(volume, int) or isinstance(volume, bool) or not 5 <= volume <= 100):
            return json_error(400, "volume must be a whole number from 5 to 100")
        names = list((speech.get("microphones") or {}).keys())
        if mode not in ("auto", "off") and mode not in names:
            return json_error(400, "mode must be auto, off or one of %s" % ", ".join(names or ["(no microphones)"]))
        payload = {"mode": mode, "user": request[SESSION]["user"], "ts": time.time()}
        if volume is not None:
            payload["volume"] = volume
        self.bus.publish("config/microphone", payload, 1, True)
        return web.json_response({"ok": True})

    @requires_admin
    async def utterance_label(self, request):
        body = await read_json(request)
        try:
            label = self.utterances.set_label(self._utt_id(request), body.get("verdict"), body.get("text"),
                                              request[SESSION]["user"])
        except UtteranceError as e:
            return json_error(e.status, str(e))
        return web.json_response({"label": label})

    @requires_admin
    async def utterance_delete(self, request):
        try:
            self.utterances.delete(self._utt_id(request))
        except UtteranceError as e:
            return json_error(e.status, str(e))
        return web.json_response({"ok": True})

    @requires_admin
    async def utterance_export(self, request):
        if not self.utterances.enabled:
            return json_error(404, "the speech archive is off")
        tmp = tempfile.TemporaryFile()
        try:
            count = await asyncio.get_running_loop().run_in_executor(None, self.utterances.export, tmp)
            size = tmp.tell()
            tmp.seek(0)
            response = web.StreamResponse(headers={
                "Content-Type": "application/zip", "Content-Length": str(size),
                "Content-Disposition": 'attachment; filename="picrawler-speech-%s.zip"' % time.strftime("%Y%m%d"),
                "X-Utterances": str(count)})
            await response.prepare(request)
            while True:
                chunk = tmp.read(256 * 1024)
                if not chunk:
                    break
                await response.write(chunk)
            await response.write_eof()
            return response
        finally:
            tmp.close()

    # --- log ---

    def _log_query(self, request):
        q = request.query

        def number(name):
            try:
                return float(q[name]) if q.get(name) else None
            except ValueError:
                raise web.HTTPBadRequest(text="%s must be a number" % name)

        try:
            limit = int(q.get("limit", 500))
        except ValueError:
            raise web.HTTPBadRequest(text="limit must be an integer")
        kind = q.get("kind") if q.get("kind") in ("sighting", "event") else None
        return self.store.query(label=q.get("label") or None, since=number("since"), until=number("until"),
                                min_score=number("min_score"), kind=kind, limit=limit)

    async def log_json(self, request):
        return web.json_response(self._log_query(request))

    async def log_csv(self, request):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        return web.Response(text=self.store.to_csv(self._log_query(request)), content_type="text/csv",
                            headers={"Content-Disposition": 'attachment; filename="picrawler-log-%s.csv"' % stamp})

    async def log_labels(self, request):
        return web.json_response(self.store.labels())

    # --- commands ---

    async def stop(self, request):
        body = await read_json(request)
        self.send_stop(sit=body.get("sit") is True, reason="web:%s" % request[SESSION]["user"])
        return web.json_response({"ok": True})

    def send_stop(self, sit, reason):
        self.bus.publish("cmd/stop", {"id": os.urandom(8).hex(), "sit": sit, "reason": reason[:64],
                                      "ts": time.time()}, 1, False)

    @requires_admin
    async def vision_mode(self, request):
        mode = (await read_json(request)).get("mode")
        if mode not in VISION_MODES:
            return json_error(400, "unknown mode")
        self.bus.publish("vision/mode", {"id": os.urandom(8).hex(), "mode": mode, "ts": time.time()}, 1, False)
        return web.json_response({"ok": True})

    @requires_admin
    async def vision_imprint(self, request):
        """Learn the object in the middle of the picture, or forget one (vision/imprint.py)."""
        body = await read_json(request)
        action, name = body.get("action"), body.get("name")
        if action not in ("learn", "forget"):
            return json_error(400, "action must be learn or forget")
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 32:
            return json_error(400, "a name has 1 to 32 characters")
        self.bus.publish("vision/imprint", {"id": os.urandom(8).hex(), "action": action, "name": name.strip(),
                                            "user": request[SESSION]["user"], "ts": time.time()}, 1, False)
        return web.json_response({"ok": True})

    async def vision_privacy(self, request):
        """Face blurring in the stream: everyone may switch it on, only admins off."""
        blur = (await read_json(request)).get("blur_faces")
        if not isinstance(blur, bool):
            return json_error(400, "blur_faces must be true or false")
        if not blur and request[SESSION]["role"] != "admin":
            return json_error(403, "admin only")
        self.bus.publish("vision/privacy", {"id": os.urandom(8).hex(), "blur_faces": blur,
                                            "user": request[SESSION]["user"], "ts": time.time()}, 1, False)
        return web.json_response({"ok": True})

    @requires_admin
    async def language(self, request):
        """Speech language of agent, recognizer and voice (de/en). Retained, so
        it survives restarts; Ansible only sets the language they start with."""
        language = (await read_json(request)).get("language")
        if language not in LANGUAGES:
            return json_error(400, "language must be one of %s" % ", ".join(LANGUAGES))
        self.bus.publish("config/language", {"language": language, "user": request[SESSION]["user"],
                                             "ts": time.time()}, 1, True)
        return web.json_response({"ok": True})

    @requires_admin
    async def brain(self, request):
        """Which of the agent's brains talks. Retained; agent/status answers
        with brain_mode ("auto" if the chosen one is not loaded)."""
        brain = (await read_json(request)).get("brain")
        if brain not in BRAINS:
            return json_error(400, "brain must be one of %s" % ", ".join(BRAINS))
        self.bus.publish("config/brain", {"brain": brain, "user": request[SESSION]["user"], "ts": time.time()}, 1, True)
        return web.json_response({"ok": True})

    @requires_admin
    async def gait(self, request):
        """Walking gait of the body: SunFounder's frames or the RL policy.
        Retained; the body answers with state/gait (and an event if the
        policy cannot be loaded)."""
        gait = (await read_json(request)).get("gait")
        if gait not in GAITS:
            return json_error(400, "gait must be one of %s" % ", ".join(GAITS))
        self.bus.publish("config/gait", {"gait": gait, "user": request[SESSION]["user"], "ts": time.time()}, 1, True)
        return web.json_response({"ok": True})

    @requires_admin
    async def agent_ask(self, request):
        text = (await read_json(request)).get("text")
        if not isinstance(text, str) or not text.strip():
            return json_error(400, "text required")
        self.bus.publish("agent/ask", {"id": os.urandom(8).hex(), "text": text.strip()[:500],
                                       "user": request[SESSION]["user"], "ts": time.time()}, 1, False)
        return web.json_response({"ok": True})

    @requires_admin
    async def remote(self, request):
        """Stick position from the remote page: a fact for the arbiter.

        The browser sends this repeatedly while a control is held; when it
        stops, the arbiter treats the remote as centered (dead man).
        """
        body = await read_json(request)
        x, y = body.get("x", 0), body.get("y", 0)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and -1 <= v <= 1 for v in (x, y)):
            return json_error(400, "x and y must be numbers in -1..1")
        payload = {"x": round(float(x), 3), "y": round(float(y), 3), "user": request[SESSION]["user"],
                   "ts": time.time()}
        speed = body.get("speed")
        if speed is not None:
            if isinstance(speed, bool) or not isinstance(speed, int) or not 1 <= speed <= 100:
                return json_error(400, "speed must be an integer in 1..100")
            payload["speed"] = speed
        action = body.get("action")
        if action is not None:
            if action not in REMOTE_ACTIONS:
                return json_error(400, "unknown action")
            payload["action"] = action
        self.bus.publish("remote/state", payload, 0, False)
        return web.json_response({"ok": True})

    @requires_admin
    async def map_scan(self, request):
        """Ask the arbiter to look around (the crawler turns on the spot)."""
        self.bus.publish("map/scan", {"id": os.urandom(8).hex(), "user": request[SESSION]["user"],
                                      "ts": time.time()}, 1, False)
        return web.json_response({"ok": True})

    # --- bluetooth ---

    @requires_admin
    async def bt_devices(self, request):
        try:
            devices = await self.bluetooth.devices()
        except (BluetoothError, OSError) as e:
            return json_error(502, str(e))
        return web.json_response({"scanning": self.bluetooth.scanning, "devices": devices})

    @requires_admin
    async def bt_scan(self, request):
        if self.bluetooth.scanning:
            return json_error(409, "a scan is already running")
        seconds = (await read_json(request)).get("seconds", 20)
        if isinstance(seconds, bool) or not isinstance(seconds, int):
            return json_error(400, "seconds must be an integer")
        self._background("scan", None, self.bluetooth.scan(seconds))
        return web.json_response({"ok": True, "scanning": True}, status=202)

    @requires_admin
    async def bt_action(self, request):
        action = request.match_info["action"]
        if action not in BT_ACTIONS:
            return json_error(404, "unknown action")
        mac = (await read_json(request)).get("mac")
        if not isinstance(mac, str):
            return json_error(400, "mac required")
        if action in ("pair", "connect"):
            # can take up to a minute: answer now, report via SSE
            self._background(action, mac, getattr(self.bluetooth, action)(mac))
            return web.json_response({"ok": True, "pending": True}, status=202)
        try:
            result = await getattr(self.bluetooth, action)(mac)
        except (BluetoothError, OSError) as e:
            return json_error(400, str(e))
        return web.json_response(result)

    def _background(self, action, mac, coro):
        async def run():
            try:
                result = await coro
            except (BluetoothError, OSError) as e:
                result = {"ok": False, "error": str(e)}
            result = result or {"ok": True}
            try:
                devices = await self.bluetooth.devices()
            except (BluetoothError, OSError):
                devices = None
            self.hub.push("bluetooth", {"action": action, "mac": mac, "result": result, "devices": devices})

        task = asyncio.ensure_future(run())
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def display_frame(self, request):
        frame = self.state.display_frame
        if frame is None:
            return json_error(404, "no picture from the display service yet")
        return web.json_response(frame)

    # --- MQTT debug (read-only) ---

    @requires_admin
    async def mqtt_topics(self, request):
        return web.json_response({"prefix": self.bus.prefix if hasattr(self.bus, "prefix") else "",
                                  "topics": self.monitor.topic_list() if self.monitor else []})

    @requires_admin
    async def mqtt_messages(self, request):
        if not self.monitor:
            return web.json_response([])
        q = request.query
        try:
            limit = int(q.get("limit", 200))
        except ValueError:
            return json_error(400, "limit must be an integer")
        return web.json_response(self.monitor.messages(q.get("topic", ""), q.get("subtree", "1") != "0", limit))

    @requires_admin
    async def mqtt_events(self, request):
        return await self.sse(request, self.debug_hub, queue_size=1000)

    @requires_admin
    async def mqtt_clear(self, request):
        if self.monitor:
            self.monitor.clear()
        return web.json_response({"ok": True})

    # --- system ---

    @requires_admin
    async def system_info(self, request):
        return web.json_response({"services": await self.system.services(), "info": await self.system.info()})

    @requires_admin
    async def metrics_json(self, request):
        try:
            since = float(request.query["since"]) if "since" in request.query else None
        except ValueError:
            return json_error(400, "since must be a number")
        samples = self.metrics.history(since) if self.metrics else []
        return web.json_response({"period_s": self.metrics.period_s if self.metrics else None, "samples": samples})

    @requires_admin
    async def system_hardware(self, request):
        local = await self.system.hardware(fresh=request.query.get("fresh") == "1")
        return web.json_response({"components": assess(local, self.state.facts, time.time()), "local": local})

    @requires_admin
    async def system_journal(self, request):
        try:
            text = await self.system.journal(request.query.get("unit", ""), request.query.get("lines", 100))
        except (SystemActionError, ValueError) as e:
            return json_error(400, str(e))
        return web.Response(text=text)

    @requires_admin
    async def system_journal_follow(self, request):
        """journalctl -f of one unit as server-sent events (one line per event)."""
        unit = request.query.get("unit", "")
        if unit not in self.system.units:
            return json_error(400, "unit not allowed")
        if self.journal_followers >= MAX_JOURNAL_FOLLOWERS:
            return json_error(429, "too many live logs open")
        self.journal_followers += 1
        response = web.StreamResponse(headers={
            "Content-Type": "text/event-stream", "Cache-Control": "no-store", "X-Accel-Buffering": "no"})
        lines = self.system.follow(unit).__aiter__()
        try:
            await response.prepare(request)
            pending = None
            while True:
                pending = pending or asyncio.ensure_future(lines.__anext__())
                done, _ = await asyncio.wait({pending}, timeout=SSE_KEEPALIVE_S)
                if not done:
                    await response.write(b": keepalive\n\n")
                    continue
                pending = None
                try:
                    line = done.pop().result()
                except StopAsyncIteration:
                    break
                await response.write(("data: %s\n\n" % line.replace("\r", "")).encode())
        except (ConnectionResetError, asyncio.CancelledError):
            pass
        finally:
            if pending is not None:            # stops journalctl (the generator's finally)
                pending.cancel()
                with contextlib.suppress(asyncio.CancelledError, StopAsyncIteration, SystemActionError):
                    await pending
            await lines.aclose()
            self.journal_followers -= 1
        return response

    @requires_admin
    async def system_restart(self, request):
        unit = (await read_json(request)).get("unit")
        try:
            return web.json_response(await self.system.restart(unit))
        except SystemActionError as e:
            return json_error(400, str(e))

    @requires_admin
    async def system_unit(self, request):
        """{"unit", "action": restart|start|stop}: the admin page's service buttons."""
        body = await read_json(request)
        try:
            return web.json_response(await self.system.unit_action(body.get("unit"), body.get("action")))
        except SystemActionError as e:
            return json_error(400, str(e))

    @requires_admin
    async def system_power(self, request):
        action = (await read_json(request)).get("action")
        if action not in ("poweroff", "reboot"):
            return json_error(400, "unknown power action")
        self.send_stop(sit=True, reason="web:%s" % action)
        await asyncio.sleep(SIT_BEFORE_POWEROFF_S)
        try:
            return web.json_response(await self.system.power(action))
        except SystemActionError as e:
            return json_error(500, str(e))
