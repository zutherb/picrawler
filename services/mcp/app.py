"""MCP over Streamable HTTP (aiohttp): POST /mcp, one JSON-RPC message, JSON reply.

Checks before a message reaches the tools, in this order:
  1. Origin: requests from web pages are refused (DNS rebinding); MCP
     clients send no Origin header.
  2. Lockout: an address with too many failed logins gets 429 for a while.
  3. Bearer token of a configured client (auth.py).
  4. Content type, protocol version header, body size (64 KiB), no batches.
  5. Call rate per client (stop is never limited).
No server-to-client stream (GET answers 405) and no session state.
"""
import asyncio
import ipaddress
import json
import ssl
import time

from aiohttp import web

from services.web.auth import RateLimiter

from .protocol import PARSE_ERROR, PROTOCOL_VERSIONS, error

MAX_BODY = 64 * 1024
FAIL_LIMIT, FAIL_WINDOW_S, LOCKOUT_S = 10, 60.0, 300.0


class Lockout:
    """Locks an address out for lockout_s after `limit` failures within window_s."""

    def __init__(self, limit=FAIL_LIMIT, window_s=FAIL_WINDOW_S, lockout_s=LOCKOUT_S, clock=time.monotonic):
        self.limit, self.window_s, self.lockout_s = limit, window_s, lockout_s
        self._clock = clock
        self._failures = {}               # address -> [mono times]
        self._locked = {}                 # address -> mono time the lockout ends

    def locked(self, key):
        until = self._locked.get(key)
        if until is None:
            return False
        if self._clock() >= until:
            del self._locked[key]
            return False
        return True

    def fail(self, key):
        now = self._clock()
        hits = [t for t in self._failures.get(key, []) if now - t < self.window_s] + [now]
        self._failures[key] = hits
        if len(hits) >= self.limit:
            self._locked[key] = now + self.lockout_s
            self._failures.pop(key, None)
            return True
        return False


def check_listen(listen, cert):
    """(host, port); refuses to send tokens in plain text beyond loopback."""
    host, _, port = listen.rpartition(":")
    host = host.strip("[]") or "0.0.0.0"
    loopback = host == "localhost" or (host not in ("0.0.0.0", "::") and ipaddress.ip_address(host).is_loopback)
    if not loopback and not cert:
        raise SystemExit("mcp: refusing to accept bearer tokens over plain HTTP on %s; set http.cert and http.key" % host)
    return host, int(port)


def ssl_context(cert, key):
    ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(cert, key)
    return ctx


class McpApp:

    def __init__(self, server, clients, allowed_origins=(), calls_per_minute=60, lockout=None, log=print,
                 on_event=None):
        self.server = server
        self.clients = clients
        self.allowed_origins = set(allowed_origins)
        self.calls = RateLimiter(limit=calls_per_minute, window_s=60.0)
        self.lockout = lockout or Lockout()
        self.log = log
        self.on_event = on_event or (lambda event: None)     # lockouts, for the event log

    def make_app(self):
        app = web.Application(client_max_size=MAX_BODY)
        app.router.add_post("/mcp", self.post)
        app.router.add_route("*", "/mcp", self.not_allowed)
        return app

    async def not_allowed(self, request):
        return web.Response(status=405, headers={"Allow": "POST"})

    @staticmethod
    def _rpc(payload, status=200):
        return web.json_response(payload, status=status)

    async def post(self, request):
        origin = request.headers.get("Origin")
        if origin is not None and origin not in self.allowed_origins:
            return web.Response(status=403, text="origin not allowed")
        address = request.remote or "?"
        if self.lockout.locked(address):
            return web.Response(status=429, text="too many failed attempts", headers={"Retry-After": "300"})
        client = self.clients.check(request.headers.get("Authorization"))
        if client is None:
            if self.lockout.fail(address):
                self.log("mcp: locked out %s after repeated bad tokens" % address)
                self.on_event({"kind": "lockout", "address": address, "seconds": self.lockout.lockout_s})
            return web.Response(status=401, text="unauthorized", headers={"WWW-Authenticate": 'Bearer realm="picrawler"'})
        name, scope = client
        if request.content_type != "application/json":
            return web.Response(status=415, text="expected application/json")
        version = request.headers.get("MCP-Protocol-Version")
        if version is not None and version not in PROTOCOL_VERSIONS:
            return web.Response(status=400, text="unsupported MCP-Protocol-Version")
        try:
            message = json.loads(await request.read())     # over MAX_BODY: aiohttp answers 413
        except (UnicodeDecodeError, ValueError):
            return self._rpc(error(None, PARSE_ERROR, "invalid JSON"), 400)
        if isinstance(message, list):
            return self._rpc(error(None, -32600, "batches are not supported"), 400)
        if self._limited(message) and not self.calls.allow(name):
            return web.Response(status=429, text="too many calls", headers={"Retry-After": "10"})
        loop = asyncio.get_running_loop()
        reply = await loop.run_in_executor(None, self.server.handle, message, name, scope,
                                           self.clients.grants(name))
        if reply is None:
            return web.Response(status=202)
        return self._rpc(reply)

    @staticmethod
    def _limited(message):
        if not isinstance(message, dict) or message.get("method") != "tools/call":
            return False
        params = message.get("params")
        return not (isinstance(params, dict) and params.get("name") == "stop")
