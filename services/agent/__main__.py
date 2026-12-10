"""Agent service: offline language model with robot tools.

    python -m services.agent --config /etc/picrawler/agent.toml [--fake]

Brains in order of preference, from agent.toml:
  [functiongemma]  fine-tuned FunctionGemma 270M, commands in ~1 s
                   (chat = "next" hands requests without a tool call on)
  [claude]         Claude via the Anthropic API (needs internet and a key)
  [remote]         OpenAI-compatible server in the LAN (optional, e.g. a Mac)
  [litert]         Gemma 4 E2B on the Pi via LiteRT-LM
  keyword parser, always last
--fake uses only the keyword parser.

[missions] (optional): min_battery_percent, min_battery_minutes, max_duration_s, max_steps,
max_retries; missions run on their own thread (agent.mission_loop).

[map3d] (optional): url of a MASt3R reconstruction service in the LAN (a GPU
workstation, not the Pi) and token_file/token for its bearer auth; adds the
scan3d tool. Without a url, scan3d is left out of the tool list.
"""
import signal
import threading

from services.common import config
from services.common.mqtt import make_bus

from .agent import Agent
from .brains import BrainUnavailable, ClaudeBrain, KeywordBrain, LiteRtBrain, OpenAiBrain
from .functiongemma import FunctionGemmaBrain
from .missions import MissionRunner
from .scan3d import Scan3D, read_token
from .tools import build_tools
from .world import World

SUBSCRIPTIONS = ("status", "arbiter/status", "state/motion", "state/battery", "event/rejected", "arbiter/rejected",
                 "event/stop", "sensor/vision/detections", "sensor/ultrasonic/distance", "sensor/gamepad/state",
                 "sensor/speech/text", "agent/ask", "map/frontier", "map/route", "map/rooms")


def make_brains(cfg, tools, fake, language="de"):
    brains = []
    if not fake:
        commands = cfg.get("functiongemma", {})
        if commands.get("model"):
            try:
                brains.append(FunctionGemmaBrain(commands["model"], tools, cache_dir=commands.get("cache_dir"),
                                                 chat=commands.get("chat", "self"),
                                                 min_score=commands.get("min_score", -0.3),
                                                 unsure=commands.get("unsure", "ask")))
                print("agent: loaded %s" % commands["model"])
            except BrainUnavailable as e:
                print("agent: FunctionGemma not available: %s" % e)
        claude = cfg.get("claude", {})
        if claude.get("api_key_file"):
            try:
                with open(claude["api_key_file"], encoding="utf-8") as f:
                    key = f.read().strip()
                brains.append(ClaudeBrain(tools, api_key=key, model=claude.get("model", "claude-opus-5-5"),
                                          effort=claude.get("effort", "low"),
                                          timeout=claude.get("timeout_s", 20)))
                print("agent: Claude %s" % claude.get("model", "claude-opus-5-5"))
            except (OSError, BrainUnavailable) as e:
                print("agent: Claude not available: %s" % e)
        remote = cfg.get("remote", {})
        if remote.get("url"):
            brains.append(OpenAiBrain(remote["url"], remote.get("model", "default"), tools,
                                      timeout=remote.get("timeout_s", 20)))
        litert = cfg.get("litert", {})
        if litert.get("model"):
            try:
                brains.append(LiteRtBrain(litert["model"], tools, cache_dir=litert.get("cache_dir")))
                print("agent: loaded %s" % litert["model"])
            except BrainUnavailable as e:
                print("agent: LiteRT-LM not available, keyword parser only: %s" % e)
    brains.append(KeywordBrain(tools, language))
    return brains


def make_scan3d(cfg, world, speed):
    """Scan3D from [map3d] in the config, or None when no url is set."""
    map3d = cfg.get("map3d", {})
    url = map3d.get("url")
    if not url:
        return None
    return Scan3D(world, url, token=read_token(map3d), snapshot_url=map3d.get("snapshot_url",
                  "http://127.0.0.1:8081/snapshot.jpg"), speed=speed)


def main():
    args = config.arg_parser("PiCrawler agent").parse_args()
    cfg = config.load(args.config)
    agent_cfg = cfg.get("agent", {})

    bus = make_bus(cfg, "picrawler-agent", "agent/status", fake=args.fake)
    language = agent_cfg.get("language", "de")
    world = World(bus.publish)
    missions = cfg.get("missions", {})
    runner = MissionRunner(world.send_goal, world.take_outcome, lambda reason: world.stop(reason[:64]),
                           forget=world.forget, language=language, speed=agent_cfg.get("speed", 60),
                           min_battery_percent=missions.get("min_battery_percent", 20.0),
                           min_battery_minutes=missions.get("min_battery_minutes", 5.0),
                           max_duration_s=missions.get("max_duration_s", 300.0),
                           max_steps=missions.get("max_steps", 40), max_retries=missions.get("max_retries", 3))
    tools = build_tools(world, speed=agent_cfg.get("speed", 60), log=lambda t: print("tool:", t), runner=runner,
                        language=language, scan3d=make_scan3d(cfg, world, agent_cfg.get("speed", 60)))
    brains = make_brains(cfg, tools, args.fake, language)
    keywords = next(b for b in brains if isinstance(b, KeywordBrain))
    agent = Agent(bus.publish, brains, agent_cfg, world=world, runner=runner, fast_path=keywords.mission)
    for topic in SUBSCRIPTIONS:
        bus.subscribe(topic, qos=0 if topic.startswith("sensor/vision") else 1)
    bus.on_message = agent.on_message
    bus.on_connect = agent.status

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    signal.signal(signal.SIGINT, lambda *_: stopping.set())

    bus.start()
    worker = threading.Thread(target=agent.run, daemon=True)
    worker.start()
    ticker = threading.Thread(target=agent.mission_loop, daemon=True)
    ticker.start()
    print("agent: running with %s" % ", ".join(b.name for b in agent.brains))
    stopping.wait()
    runner.cancel("agent stopped")
    agent.stop()
    worker.join(5)
    ticker.join(1)
    for brain in agent.brains:
        close = getattr(brain, "close", None)
        if close:
            close()
    bus.stop()


if __name__ == "__main__":
    main()
