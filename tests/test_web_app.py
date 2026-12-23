"""HTTP-level tests of the web service. Skipped when aiohttp is not installed."""
import unittest

try:
    from aiohttp.test_utils import AioHTTPTestCase
except ImportError:  # pragma: no cover
    AioHTTPTestCase = None

if AioHTTPTestCase is not None:
    import asyncio
    import json
    import shutil
    import tempfile

    from services.web.recorder import Recorder
    from tests.test_recorder import FakeEncoder, copy_remux

    async def camera():
        while True:
            yield b"\xff\xd8frame\xff\xd9"
            await asyncio.sleep(0.02)

    from services.web.app import Hub, WebApp
    from services.web.auth import RateLimiter, Sessions, Users, hash_password
    from services.web.bluetooth import FakeBluetooth
    from services.web.monitor import MqttMonitor
    from services.web.sightings import SightingTracker
    from services.web.state import LiveState
    from services.web.store import LogStore
    from services.web.system import FakeSystem

    PASSWORDS = {"anna": "admin-pass-123", "gus": "viewer-pass-123"}
    USERS = Users({
        "anna": {"role": "admin", "password_hash": hash_password(PASSWORDS["anna"])},
        "gus": {"role": "viewer", "password_hash": hash_password(PASSWORDS["gus"])},
    })

    class RecordingBus:
        prefix = "crawler/1/"

        def __init__(self):
            self.sent = []

        def publish(self, suffix, payload, qos=0, retain=False):
            self.sent.append((suffix, payload))

    @unittest.skipIf(AioHTTPTestCase is None, "aiohttp not installed")
    class WebAppTest(AioHTTPTestCase):

        async def get_application(self):
            self.bus = RecordingBus()
            self.system = FakeSystem(["picrawler-body.service"])
            store = LogStore(":memory:")
            self.addCleanup(store.close)
            hub = Hub()
            state = LiveState(store, SightingTracker(), hub.push)
            self.monitor = MqttMonitor()
            self.webapp = WebApp({"http": {"vision_stream": "http://127.0.0.1:9/none"}}, USERS, Sessions(),
                                 RateLimiter(limit=3), state, hub, self.bus, FakeBluetooth(delay=0),
                                 self.system, store, monitor=self.monitor)
            self.rec_dir = tempfile.mkdtemp()
            self.addCleanup(shutil.rmtree, self.rec_dir)
            self.webapp.recorder = Recorder(self.rec_dir, camera, {"fps": 20, "min_free_mb": 0},
                                            on_change=lambda status: hub.push("recording", status),
                                            encoder_factory=FakeEncoder, remux=copy_remux)
            return self.webapp.build()

        async def login(self, user):
            self.client.session.cookie_jar.clear()
            login_page = await self.client.get("/login")
            html = await login_page.text()
            token = html.split('name="csrf" value="', 1)[1].split('"', 1)[0]
            resp = await self.client.post("/login", data={"user": user, "password": PASSWORDS[user], "csrf": token},
                                          allow_redirects=False)
            self.assertEqual(resp.status, 302)
            self.assertEqual(resp.headers["Location"], "/")
            me = await (await self.client.get("/api/me")).json()
            return me["csrf"]

        async def post(self, path, body, csrf):
            return await self.client.post(path, json=body, headers={"X-CSRF-Token": csrf} if csrf else {})

        async def test_metrics_history(self):
            from services.web.metrics import FakeSampler, MetricsHistory
            self.webapp.metrics = MetricsHistory(FakeSampler(), period_s=5)
            for _ in range(3):
                await self.webapp.metrics.step()
            await self.login("anna")
            data = await (await self.client.get("/api/metrics")).json()
            self.assertEqual((data["period_s"], len(data["samples"])), (5, 3))
            since = data["samples"][0]["ts"]
            later = await (await self.client.get("/api/metrics?since=%r" % since)).json()
            self.assertEqual(len(later["samples"]), 2)
            self.assertEqual((await self.client.get("/api/metrics?since=x")).status, 400)
            self.assertEqual((await self.client.get("/system")).status, 200)

        async def test_speech_archive_listen_label_export_delete(self):
            import io
            import zipfile
            from services.web.utterances import UtteranceStore, make_demo
            make_demo(self.rec_dir)
            self.webapp.utterances = UtteranceStore(self.rec_dir)
            self.webapp.state.on_message("sensor/speech/status", {"status": "online", "recording": True})
            csrf = await self.login("gus")
            self.assertEqual((await self.client.get("/api/utterances")).status, 403)       # admins only
            self.assertEqual((await self.client.get("/speech", allow_redirects=False)).status, 302)
            csrf = await self.login("anna")
            self.assertEqual((await self.client.get("/speech")).status, 200)
            data = await (await self.client.get("/api/utterances?filter=unlabeled")).json()
            self.assertEqual((data["total"], data["labeled"], data["matching"]), (6, 2, 4))
            self.assertEqual((data["sensor"], data["recording"]), ("online", True))
            first = data["items"][0]
            self.assertIsNone(first["label"])
            wav = await self.client.get("/utterances/%s.wav" % first["id"])
            self.assertEqual((wav.status, wav.content_type), (200, "audio/wav"))
            self.assertEqual((await wav.read())[:4], b"RIFF")
            day, name = first["id"].split("/")
            self.assertEqual((await self.client.get("/utterances/..%%2F%s/%s.wav" % (day, name))).status, 404)
            label_url = "/api/utterances/%s/label" % first["id"]
            self.assertEqual((await self.post(label_url, {"verdict": "fixed", "text": "x"}, None)).status, 403)
            self.assertEqual((await self.post(label_url, {"verdict": "great"}, csrf)).status, 400)
            resp = await self.post(label_url, {"verdict": "fixed", "text": "  krabbler  sitz "}, csrf)
            self.assertEqual((await resp.json())["label"]["text"], "krabbler sitz")
            data = await (await self.client.get("/api/utterances?filter=labeled")).json()
            self.assertEqual(data["matching"], 3)
            export = await self.client.get("/api/utterances/export.zip")
            self.assertEqual((export.status, export.headers["X-Utterances"]), (200, "3"))
            with zipfile.ZipFile(io.BytesIO(await export.read())) as zf:
                manifest = [json.loads(line) for line in zf.read("manifest.jsonl").decode().splitlines()]
                chosen = [n for n in zf.namelist() if n.endswith(".wav") and n.count(".") == 1]
                self.assertEqual(len(chosen), 3)
                tracks = [t for m in manifest for t in m["tracks"].values()]
                self.assertTrue(tracks and all(t in zf.namelist() for t in tracks))
            self.assertIn({"text": "krabbler sitz", "verdict": "fixed"},
                          [{"text": m["text"], "verdict": m["verdict"]} for m in manifest])
            resp = await self.post("/api/utterances/%s/delete" % first["id"], {}, csrf)
            self.assertEqual(resp.status, 200)
            self.assertEqual((await self.client.get("/utterances/%s.wav" % first["id"])).status, 404)
            data = await (await self.client.get("/api/utterances")).json()
            self.assertEqual((data["total"], data["labeled"]), (5, 2))

        async def test_requires_login(self):
            resp = await self.client.get("/", allow_redirects=False)
            self.assertEqual((resp.status, resp.headers["Location"]), (302, "/login"))
            self.assertEqual((await self.client.get("/api/log")).status, 401)
            self.assertEqual((await self.client.post("/api/stop", json={})).status, 401)
            self.assertEqual((await self.client.get("/login")).status, 200)
            self.assertEqual((await self.client.get("/static/app.css")).status, 200)

        async def test_ca_certificate_is_public(self):
            self.assertEqual((await self.client.get("/ca.crt")).status, 404)        # no local CA configured
            ca = self.rec_dir + "/ca.crt"
            with open(ca, "w") as f:
                f.write("-----BEGIN CERTIFICATE-----\nMIIB\n-----END CERTIFICATE-----\n")
            self.webapp.http_cfg["ca_cert"] = ca
            resp = await self.client.get("/ca.crt")
            self.assertEqual((resp.status, resp.content_type), (200, "application/x-x509-ca-cert"))
            self.assertIn("BEGIN CERTIFICATE", await resp.text())

        async def test_wrong_password_and_rate_limit(self):
            async def attempt(password):
                login_page = await self.client.get("/login")
                html = await login_page.text()
                token = html.split('name="csrf" value="', 1)[1].split('"', 1)[0]
                return await self.client.post("/login", data={"user": "anna", "password": password, "csrf": token},
                                               allow_redirects=False)
            for _ in range(3):
                resp = await attempt("x")
                self.assertEqual(resp.headers["Location"], "/login?error=1")
            resp = await attempt(PASSWORDS["anna"])
            self.assertEqual(resp.headers["Location"], "/login?error=rate")

        async def test_viewer_can_stop_but_not_admin(self):
            csrf = await self.login("gus")
            resp = await self.post("/api/stop", {"sit": True}, csrf)
            self.assertEqual(resp.status, 200)
            self.assertEqual(self.bus.sent[-1][0], "cmd/stop")
            self.assertEqual(self.bus.sent[-1][1]["sit"], True)
            for path, body in (("/api/vision/mode", {"mode": "off"}), ("/api/system/restart", {"unit": "picrawler-body.service"}),
                               ("/api/bluetooth/scan", {}), ("/api/agent/ask", {"text": "walk"}),
                               ("/api/mqtt/clear", {}), ("/api/remote", {"x": 0, "y": -1}),
                               ("/api/map/scan", {})):
                self.assertEqual((await self.post(path, body, csrf)).status, 403, path)
            self.assertEqual((await self.client.get("/api/system")).status, 403)
            self.assertEqual((await self.client.get("/api/system/hardware")).status, 403)
            self.assertEqual((await self.client.get("/api/metrics")).status, 403)
            self.assertEqual((await self.client.get("/system", allow_redirects=False)).status, 302)
            self.assertEqual((await self.client.get("/api/mqtt/topics")).status, 403)
            self.assertEqual((await self.client.get("/api/mqtt/messages")).status, 403)
            self.assertEqual((await self.client.get("/mqtt", allow_redirects=False)).status, 302)
            resp = await self.client.get("/admin", allow_redirects=False)
            self.assertEqual(resp.status, 302)

        async def test_face_blur_on_for_everyone_off_for_admins(self):
            csrf = await self.login("gus")
            self.assertEqual((await self.post("/api/vision/privacy", {"blur_faces": True}, csrf)).status, 200)
            self.assertEqual(self.bus.sent[-1][0], "vision/privacy")
            self.assertEqual((self.bus.sent[-1][1]["blur_faces"], self.bus.sent[-1][1]["user"]), (True, "gus"))
            self.assertEqual((await self.post("/api/vision/privacy", {"blur_faces": False}, csrf)).status, 403)
            self.assertEqual(len(self.bus.sent), 1)
            csrf = await self.login("anna")
            self.assertEqual((await self.post("/api/vision/privacy", {"blur_faces": "off"}, csrf)).status, 400)
            self.assertEqual((await self.post("/api/vision/privacy", {"blur_faces": False}, csrf)).status, 200)
            self.assertIs(self.bus.sent[-1][1]["blur_faces"], False)

        async def test_language_switch_is_retained_and_admin_only(self):
            csrf = await self.login("gus")
            self.assertEqual((await self.post("/api/language", {"language": "en"}, csrf)).status, 403)
            csrf = await self.login("anna")
            self.assertEqual((await self.post("/api/language", {"language": "fr"}, csrf)).status, 400)
            self.assertEqual((await self.post("/api/language", {"language": "en"}, csrf)).status, 200)
            self.assertEqual(self.bus.sent[-1][0], "config/language")
            self.assertEqual(self.bus.sent[-1][1]["language"], "en")

        async def test_learned_objects_are_admin_only(self):
            csrf = await self.login("gus")
            body = {"action": "learn", "name": " hammer "}
            self.assertEqual((await self.post("/api/vision/imprint", body, csrf)).status, 403)
            csrf = await self.login("anna")
            for bad in ({"action": "eat", "name": "x"}, {"action": "learn", "name": " "}, {"action": "learn", "name": "x" * 33}):
                self.assertEqual((await self.post("/api/vision/imprint", bad, csrf)).status, 400)
            self.assertEqual((await self.post("/api/vision/imprint", body, csrf)).status, 200)
            self.assertEqual((self.bus.sent[-1][0], self.bus.sent[-1][1]["name"]), ("vision/imprint", "hammer"))

        async def test_brain_switch_is_retained_and_admin_only(self):
            csrf = await self.login("gus")
            self.assertEqual((await self.post("/api/brain", {"brain": "chat"}, csrf)).status, 403)
            csrf = await self.login("anna")
            self.assertEqual((await self.post("/api/brain", {"brain": "hal"}, csrf)).status, 400)
            self.assertEqual((await self.post("/api/brain", {"brain": "chat"}, csrf)).status, 200)
            self.assertEqual((self.bus.sent[-1][0], self.bus.sent[-1][1]["brain"]), ("config/brain", "chat"))

        async def test_gait_switch_is_retained_and_admin_only(self):
            csrf = await self.login("gus")
            self.assertEqual((await self.post("/api/gait", {"gait": "policy"}, csrf)).status, 403)
            csrf = await self.login("anna")
            self.assertEqual((await self.post("/api/gait", {"gait": "fast"}, csrf)).status, 400)
            self.assertEqual((await self.post("/api/gait", {"gait": "policy"}, csrf)).status, 200)
            self.assertEqual(self.bus.sent[-1][0], "config/gait")
            self.assertEqual(self.bus.sent[-1][1]["gait"], "policy")

        async def test_microphone_mode_and_stats(self):
            mics = {"usb": {"ok": True}, "hat": {"ok": True}}
            self.webapp.state.on_message("sensor/speech/status", {"status": "online", "mode": "auto", "microphones": mics})
            csrf = await self.login("gus")
            self.assertEqual((await self.post("/api/speech/microphone", {"mode": "hat"}, csrf)).status, 403)
            csrf = await self.login("anna")
            self.assertEqual((await self.post("/api/speech/microphone", {"mode": "fusion"}, csrf)).status, 400)
            self.assertEqual((await self.post("/api/speech/microphone", {"mode": "hat"}, csrf)).status, 200)
            self.assertEqual(self.bus.sent[-1][:2], ("config/microphone", self.bus.sent[-1][1]))
            self.assertEqual(self.bus.sent[-1][1]["mode"], "hat")
            self.assertEqual((await self.post("/api/speech/microphone", {"mode": "off"}, csrf)).status, 200)
            self.assertEqual(self.bus.sent[-1][1]["mode"], "off")      # release the microphone
            for bad in (0, 101, 50.5, True, "loud"):
                self.assertEqual((await self.post("/api/speech/microphone", {"volume": bad}, csrf)).status, 400, bad)
            self.assertNotIn("volume", self.bus.sent[-1][1])           # unknown: not made up
            self.assertEqual((await self.post("/api/speech/microphone", {"volume": 60}, csrf)).status, 200)
            sent = self.bus.sent[-1][1]
            self.assertEqual((sent["mode"], sent["volume"]), ("auto", 60))     # the mode stays
            data = await (await self.client.get("/api/speech/mics")).json()
            self.assertEqual((data["mode"], sorted(data["microphones"])), ("auto", ["hat", "usb"]))
            self.assertIn("choice", data["stats"])

        async def test_journal_follow(self):
            url = "/api/system/journal/follow?unit=picrawler-body.service"
            await self.login("gus")
            self.assertEqual((await self.client.get(url)).status, 403)
            await self.login("anna")
            self.assertEqual((await self.client.get("/api/system/journal/follow?unit=ssh.service")).status, 400)
            resp = await self.client.get(url)
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers["Content-Type"], "text/event-stream")
            first = await asyncio.wait_for(resp.content.readline(), 5)
            self.assertTrue(first.startswith(b"data: ") and b"picrawler-body.service" in first, first)
            resp.close()
            for _ in range(50):                 # the handler notices the closed connection
                if self.webapp.journal_followers == 0:
                    break
                await asyncio.sleep(0.05)
            self.assertEqual(self.webapp.journal_followers, 0)

        async def test_recordings_admin_only(self):
            csrf = await self.login("gus")
            for path in ("/api/recording/start", "/api/recording/stop", "/api/recordings/20260101-000000/delete"):
                self.assertEqual((await self.post(path, {}, csrf)).status, 403, path)
            self.assertEqual((await self.client.get("/api/recordings")).status, 403)
            self.assertEqual((await self.client.get("/recordings/20260101-000000.mp4")).status, 403)
            self.assertEqual((await self.client.get("/api/recordings/20260101-000000/boxes")).status, 403)
            self.assertEqual((await self.client.get("/api/recordings/20260101-000000/map")).status, 403)
            self.assertEqual((await self.client.get("/api/recordings/20260101-000000/poses")).status, 403)
            self.assertEqual((await self.client.get("/videos", allow_redirects=False)).status, 302)

        async def test_record_watch_delete(self):
            csrf = await self.login("anna")
            self.assertEqual((await self.client.get("/videos")).status, 200)
            self.webapp.state.on_message("map/local", {"status": "done", "grid": ["..", ".#"]}, retain=True)
            resp = await self.post("/api/recording/start", {}, csrf)
            self.assertEqual(resp.status, 200)
            rec_id = (await resp.json())["id"]
            self.assertEqual((await self.post("/api/recording/start", {}, csrf)).status, 409)
            await asyncio.sleep(0.1)
            box = {"label": "cup", "score": 0.7, "box": [0.1, 0.1, 0.2, 0.2]}
            self.webapp.state.on_message("sensor/vision/detections", {"frame_ts": 1, "objects": [box]})
            body = [[0.5, 0.25, 0.9]] * 17
            self.webapp.state.on_message("sensor/vision/pose", {"frame_ts": 1, "keypoints": body})
            self.webapp.state.on_message("sensor/vision/pose", {"frame_ts": 1, "keypoints": []}, retain=True)
            self.webapp.state.on_message("arbiter/gesture", {"gesture": "wave", "action": "wave", "ts": 1})
            self.webapp.state.on_message("arbiter/gesture", {"gesture": "left arm up", "action": None,
                                                             "reason": "body is off", "ts": 2})
            rows = await (await self.client.get("/api/log?label=gesture")).json()
            self.assertEqual(sorted(r["detail"] for r in rows), ["left arm up (no action: body is off)", "wave → wave"])
            await asyncio.sleep(0.1)
            last = (await (await self.post("/api/recording/stop", {}, csrf)).json())["last"]
            self.assertEqual(last["boxes"], 1)
            track = (await (await self.client.get("/api/recordings/%s/boxes" % rec_id)).json())["track"]
            self.assertEqual([e["objects"] for e in track], [[box]])
            track = (await (await self.client.get("/api/recordings/%s/poses" % rec_id)).json())["track"]
            self.assertEqual([e.get("keypoints") or e["gesture"] for e in track], [body, "wave", "left arm up"])
            self.assertEqual({k: v for k, v in track[-1].items() if k != "t"},
                             {"gesture": "left arm up", "reason": "body is off"})
            self.assertEqual((await self.client.get("/api/recordings/nope/poses")).status, 400)
            track = (await (await self.client.get("/api/recordings/%s/map" % rec_id)).json())["track"]
            self.assertEqual([(e["t"], e["map"]["status"]) for e in track], [(0.0, "done")])
            self.assertEqual((await self.client.get("/api/recordings/nope/map")).status, 400)
            self.assertEqual((await self.client.get("/api/recordings/nope/boxes")).status, 400)
            self.assertEqual((await self.client.get("/api/recordings/20260101-000000/boxes")).status, 404)
            self.assertEqual((last["id"], last["reason"]), (rec_id, "stopped by anna"))
            self.assertEqual((await self.post("/api/recording/stop", {}, csrf)).status, 409)
            data = await (await self.client.get("/api/recordings")).json()
            self.assertEqual([v["id"] for v in data["recordings"]], [rec_id])
            resp = await self.client.get("/recordings/%s.mp4?download=1" % rec_id)
            self.assertEqual((resp.status, await resp.read()), (200, b"fragmented"))
            self.assertIn("attachment", resp.headers["Content-Disposition"])
            resp = await self.client.get("/recordings/%s.mp4" % rec_id, headers={"Range": "bytes=0-3"})
            self.assertEqual((resp.status, await resp.read()), (206, b"frag"))
            self.assertEqual((await self.client.get("/recordings/%s.jpg" % rec_id)).status, 200)
            for bad in ("%s.json" % rec_id, "..%2f..%2fetc%2fpasswd.mp4", "nope.mp4"):
                self.assertEqual((await self.client.get("/recordings/" + bad)).status, 404, bad)
            self.assertEqual((await self.post("/api/recordings/%s/delete" % rec_id, {}, csrf)).status, 200)
            self.assertEqual((await self.post("/api/recordings/%s/delete" % rec_id, {}, csrf)).status, 404)

        async def test_csrf_required(self):
            await self.login("anna")
            self.assertEqual((await self.post("/api/stop", {}, None)).status, 403)
            self.assertEqual((await self.post("/api/stop", {}, "forged")).status, 403)
            self.assertEqual(self.bus.sent, [])

        async def test_admin_actions(self):
            csrf = await self.login("anna")
            self.assertEqual((await self.post("/api/vision/mode", {"mode": "pose"}, csrf)).status, 200)
            self.assertEqual(self.bus.sent[-1][1]["mode"], "pose")
            self.assertEqual((await self.post("/api/vision/mode", {"mode": "x"}, csrf)).status, 400)
            self.assertEqual((await self.post("/api/agent/ask", {"text": "such die Katze"}, csrf)).status, 200)
            self.assertEqual(self.bus.sent[-1][0], "agent/ask")
            self.assertEqual(self.bus.sent[-1][1]["user"], "anna")
            self.assertEqual((await self.post("/api/agent/ask", {"text": "  "}, csrf)).status, 400)
            self.assertEqual((await self.post("/api/system/restart", {"unit": "picrawler-body.service"}, csrf)).status, 200)
            self.assertEqual((await self.post("/api/system/restart", {"unit": "ssh.service"}, csrf)).status, 400)
            self.assertEqual(self.system.restarted, ["picrawler-body.service"])
            for action, status in (("stop", 200), ("start", 200), ("kill", 400)):
                self.assertEqual((await self.post("/api/system/unit", {"unit": "picrawler-body.service",
                                                                       "action": action}, csrf)).status, status, action)
            self.assertEqual(self.system.actions[-2:], [("stop", "picrawler-body.service"),
                                                        ("start", "picrawler-body.service")])
            data = await (await self.client.get("/api/bluetooth")).json()
            self.assertEqual(data["devices"][0]["name"], "SteelSeries Nimbus+")
            self.assertEqual((await self.post("/api/bluetooth/pair", {"mac": "not a mac"}, csrf)).status, 202)
            self.assertEqual((await self.post("/api/bluetooth/explode", {"mac": "AA:BB:CC:00:00:01"}, csrf)).status, 404)
            self.assertEqual((await self.post("/api/bluetooth/remove", {"mac": "zz"}, csrf)).status, 400)
            resp = await self.client.post("/api/stop", data="{", headers={"X-CSRF-Token": csrf,
                                                                          "Content-Type": "application/json"})
            self.assertEqual(resp.status, 400)

        async def test_log_api_and_security_headers(self):
            await self.login("gus")
            self.webapp.store.add_event("stop", "obstacle", 1000.0)
            rows = await (await self.client.get("/api/log?kind=event&label=stop")).json()
            self.assertEqual(rows[0]["detail"], "obstacle")
            self.assertEqual((await self.client.get("/api/log?since=abc")).status, 400)
            resp = await self.client.get("/api/log.csv")
            self.assertIn("attachment", resp.headers["Content-Disposition"])
            page = await self.client.get("/")
            self.assertIn("script-src 'self'", page.headers["Content-Security-Policy"])
            self.assertEqual((await self.client.get("/static/app.js")).headers["Cache-Control"], "no-cache")
            self.assertEqual(page.headers["X-Frame-Options"], "DENY")
            self.assertEqual(page.headers["Permissions-Policy"],
                              "camera=(), microphone=(), geolocation=(), usb=(), serial=()")

        async def test_login_requires_matching_csrf_cookie(self):
            login_page = await self.client.get("/login")
            html = await login_page.text()
            token = html.split('name="csrf" value="', 1)[1].split('"', 1)[0]
            # right password, but no matching login-csrf cookie/field -> rejected, not logged in
            resp = await self.client.post("/login", data={"user": "anna", "password": PASSWORDS["anna"],
                                                           "csrf": "not-the-real-token"}, allow_redirects=False)
            self.assertEqual(resp.headers["Location"], "/login?error=1")
            self.assertEqual((await self.client.get("/api/me")).status, 401)
            # correct token from the page we actually fetched -> accepted
            resp = await self.client.post("/login", data={"user": "anna", "password": PASSWORDS["anna"],
                                                           "csrf": token}, allow_redirects=False)
            self.assertEqual(resp.headers["Location"], "/")

        async def test_rate_limited_login_sends_retry_after(self):
            async def attempt():
                login_page = await self.client.get("/login")
                html = await login_page.text()
                token = html.split('name="csrf" value="', 1)[1].split('"', 1)[0]
                return await self.client.post("/login", data={"user": "anna", "password": "x", "csrf": token},
                                               allow_redirects=False)
            for _ in range(5):
                await attempt()
            resp = await attempt()
            self.assertEqual(resp.headers["Location"], "/login?error=rate")
            self.assertTrue(0 < int(resp.headers["Retry-After"]) <= 60)

        async def test_login_attempts_are_logged(self):
            async def attempt(user, password, csrf=None):
                login_page = await self.client.get("/login")
                html = await login_page.text()
                token = csrf if csrf is not None else html.split('name="csrf" value="', 1)[1].split('"', 1)[0]
                return await self.client.post("/login", data={"user": user, "password": password, "csrf": token},
                                               allow_redirects=False)
            await attempt("anna", "wrong-password")
            await attempt("anna", PASSWORDS["anna"], csrf="not-the-real-token")
            await attempt("anna", PASSWORDS["anna"])
            rows = self.webapp.store.query(label="login")
            details = [r["detail"] for r in rows]
            self.assertTrue(any("failed for user='anna'" in d for d in details))
            self.assertTrue(any("CSRF mismatch" in d for d in details))
            self.assertTrue(any("ok for user=anna role=admin" in d for d in details))

        async def test_login_refuses_multipart(self):
            import aiohttp
            login_page = await self.client.get("/login")
            token = (await login_page.text()).split('name="csrf" value="', 1)[1].split('"', 1)[0]
            form = aiohttp.FormData()
            form.add_field("user", "anna")
            form.add_field("password", PASSWORDS["anna"])
            form.add_field("csrf", token)
            form.add_field("file", b"x" * 100, filename="x.bin", content_type="application/octet-stream")
            resp = await self.client.post("/login", data=form, allow_redirects=False)
            self.assertEqual(resp.status, 415)
            self.assertNotIn("picrawler_session", resp.cookies)
            self.assertTrue(any("refused multipart/form-data" in r["detail"]
                                for r in self.webapp.store.query(label="login")))
            # the plain form still works (also what the iOS app sends)
            resp = await self.client.post("/login", data={"user": "anna", "password": PASSWORDS["anna"],
                                                          "csrf": token}, allow_redirects=False)
            self.assertEqual(resp.headers["Location"], "/")

        async def test_display_mirror_api(self):
            await self.login("gus")              # viewers see it on the live page
            self.assertEqual((await self.client.get("/api/display")).status, 404)
            self.webapp.state.on_message("display/frame", {"w": 128, "h": 64, "data": "AA==", "ts": 1.0})
            self.assertEqual((await (await self.client.get("/api/display")).json())["w"], 128)

        async def test_remote_api(self):
            csrf = await self.login("anna")
            self.assertEqual((await self.post("/api/remote", {"x": 0.5, "y": -1, "speed": 60}, csrf)).status, 200)
            topic, payload = self.bus.sent[-1]
            self.assertEqual((topic, payload["x"], payload["y"], payload["speed"], payload["user"]),
                             ("remote/state", 0.5, -1.0, 60, "anna"))
            self.assertEqual((await self.post("/api/remote", {"action": "wave"}, csrf)).status, 200)
            self.assertEqual(self.bus.sent[-1][1]["action"], "wave")
            for bad in ({"x": 2}, {"y": "up"}, {"speed": 0}, {"speed": True}, {"action": "explode"}):
                self.assertEqual((await self.post("/api/remote", bad, csrf)).status, 400, bad)
            self.assertEqual((await self.client.get("/remote")).status, 200)

        async def test_map_scan_api(self):
            csrf = await self.login("anna")
            self.assertEqual((await self.post("/api/map/scan", {}, csrf)).status, 200)
            topic, payload = self.bus.sent[-1]
            self.assertEqual((topic, payload["user"]), ("map/scan", "anna"))

        async def test_mqtt_debug_api(self):
            await self.login("anna")
            self.monitor.record("cmd/stop", b'{"sit": false}', False, 1, 1.0)
            self.monitor.record("sensor/gamepad/state", b'{"x": 0}', False, 0, 2.0)
            data = await (await self.client.get("/api/mqtt/topics")).json()
            self.assertEqual(data["prefix"], "crawler/1/")
            self.assertEqual([t["topic"] for t in data["topics"]], ["cmd/stop", "sensor/gamepad/state"])
            msgs = await (await self.client.get("/api/mqtt/messages?topic=sensor")).json()
            self.assertEqual([m["topic"] for m in msgs], ["sensor/gamepad/state"])
            self.assertEqual((await self.client.get("/api/mqtt/messages?limit=x")).status, 400)
            self.assertEqual((await self.client.get("/mqtt")).status, 200)

        async def test_stream_unavailable_without_vision(self):
            await self.login("gus")
            self.assertEqual((await self.client.get("/stream.mjpg")).status, 503)

        async def test_logout(self):
            csrf = await self.login("gus")
            self.assertEqual((await self.post("/logout", {}, csrf)).status, 200)
            self.assertEqual((await self.client.get("/api/me")).status, 401)

        async def test_hardware_check(self):
            state = self.webapp.state
            state.on_message("status", {"status": "online"})
            state.on_message("state/battery", {"present": True, "voltage": 7.9, "percent": 75, "level": "ok"})
            state.on_message("sensor/ultrasonic/status", {"status": "online"})
            await self.login("anna")
            data = await (await self.client.get("/api/system/hardware?fresh=1")).json()
            parts = {c["name"]: c for c in data["components"]}
            self.assertEqual(parts["Servo board"]["status"], "ok")
            self.assertEqual(parts["Battery"]["detail"], "7.90 V · 75 %")
            self.assertEqual(parts["Ultrasonic"]["status"], "warn")          # online, no readings yet
            self.assertEqual(parts["Camera"]["status"], "warn")              # found, vision offline
            self.assertEqual(data["local"]["tpu_devices"], ["apex_0"])

if __name__ == "__main__":
    unittest.main()
