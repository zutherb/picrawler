"""Plain-HTTP listener that only sends browsers on to HTTPS (http.redirect_listen).

Nothing is served over plain HTTP, not even /ca.crt or the login page: every
request gets a 308 to the same path on the HTTPS port. The target host is
the one the browser asked for (Host header), so it works for picrawler.local,
the hotspot address and the LAN address alike; a malformed Host gets 400.
"""
import re

from aiohttp import web

# hostname, IPv4 or [IPv6], optionally with a port (dropped)
HOST = re.compile(r"^(?P<host>\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.-]{1,253})(?::\d{1,5})?$")


def target(host_header, path_qs, https_port):
    """URL to send the browser to, or None for a host we will not echo back."""
    match = HOST.match(host_header or "")
    if not match:
        return None
    port = "" if https_port == 443 else ":%d" % https_port
    return "https://%s%s%s" % (match.group("host"), port, path_qs if path_qs.startswith("/") else "/")


def redirect_app(https_port):
    async def redirect(request):
        url = target(request.headers.get("Host"), request.rel_url.path_qs, https_port)
        if url is None:
            return web.Response(status=400, text="bad Host header")
        # 308 keeps the method; the page itself is never served here
        return web.Response(status=308, headers={"Location": url, "Cache-Control": "no-store"})

    app = web.Application(client_max_size=1024)
    app.router.add_route("*", "/{tail:.*}", redirect)
    return app
