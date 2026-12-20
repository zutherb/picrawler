"""MCP service: the robot's tools for MCP clients in the LAN.

    python -m services.mcp --config /etc/picrawler/mcp.toml [--fake]

Uses the agent's tools and World: movement goes to the arbiter as
agent/goal (manual control, the obstacle stop and the body's interlock
still win), stop goes to the body as cmd/stop. mcp/status says whether a
movement runs, so the arbiter pauses wander meanwhile. say goes to the voice
service as voice/say, for clients with say = true.
"""
import time

from aiohttp import web

from picrawler import __version__
from services.agent.tools import build_tools
from services.agent.world import World
from services.common import config
from services.common.mqtt import make_bus

from .app import McpApp, check_listen, ssl_context
from .auth import Clients
from .protocol import McpServer
from .say import Say

STATUS_TOPIC = "mcp/status"
EVENT_TOPIC = "mcp/event"
SUBSCRIPTIONS = ("status", "arbiter/status", "arbiter/rejected", "state/motion", "event/#",
                 "sensor/vision/detections", "sensor/ultrasonic/distance", "voice/status")


def main():
    args = config.arg_parser("PiCrawler MCP server").parse_args()
    cfg = config.load(args.config)
    http_cfg = cfg.get("http", {})
    clients = Clients(cfg.get("clients"))
    if not clients:
        raise SystemExit("mcp: no [clients.<name>] configured, nobody could log in")
    host, port = check_listen(http_cfg.get("listen", "127.0.0.1:8090"), http_cfg.get("cert"))

    bus = make_bus(cfg, "picrawler-mcp", STATUS_TOPIC, fake=args.fake)
    world = World(bus.publish)
    say = Say(bus.publish)
    if args.fake:                          # no broker: pretend body, arbiter and voice are there
        world.body_online = world.arbiter_online = say.voice_online = True
    tools = build_tools(world, speed=cfg.get("mcp", {}).get("speed", 60))

    def on_message(suffix, payload, retain=False):
        world.on_message(suffix, payload, retain)
        say.on_message(suffix, payload, retain)

    def on_busy(busy, client):
        bus.publish(STATUS_TOPIC, {"status": "online", "busy": busy, "client": client, "ts": time.time()}, 1, True)

    def on_event(event):
        bus.publish(EVENT_TOPIC, dict(event, ts=time.time()), 1, False)

    server = McpServer(tools + [say.say], __version__, on_busy=on_busy, on_event=on_event)
    mcp = McpApp(server, clients, allowed_origins=http_cfg.get("allowed_origins", []),
                 calls_per_minute=cfg.get("mcp", {}).get("calls_per_minute", 60), on_event=on_event)
    for topic in SUBSCRIPTIONS:
        bus.subscribe(topic, qos=0 if topic.startswith("sensor/") else 1)
    bus.on_message = on_message
    bus.on_connect = lambda: on_busy(server.moving, None)
    bus.start()

    ctx = ssl_context(http_cfg["cert"], http_cfg["key"]) if http_cfg.get("cert") else None
    print("mcp: %d client(s), listening on %s://%s:%d/mcp" % (len(clients), "https" if ctx else "http", host, port))

    try:
        # handles SIGTERM and SIGINT itself
        web.run_app(mcp.make_app(), host=host, port=port, ssl_context=ctx, print=None)
    finally:
        if server.moving:                 # do not leave a movement of ours running
            world.stop("mcp service stopped")
        bus.stop()


if __name__ == "__main__":
    main()
