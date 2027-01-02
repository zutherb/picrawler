"""Agent service: offline language model with robot tools.

    python -m services.agent --config /etc/picrawler/agent.toml [--fake]

Brains in order of preference, from agent.toml:
  [functiongemma]  fine-tuned FunctionGemma 270M, commands in ~1 s
                   (chat = "next" hands requests without a tool call on);
                   one model per language: [functiongemma.de] / [functiongemma.en]
                   model, missions, info (a model trained on calculate/current_time/weather)
  [location]       latitude, longitude, name: where the weather tool asks Open-Meteo for;
                   or auto = true: from the public IP (geoip_url, default ipinfo.io)
  [chat]           url, model (default qwen3:1.7b), timeout_s, max_sentences: small talk with a
                   local model (hailo-ollama on the Hailo-10H, chat.py), right after FunctionGemma;
                   never gets tools; started early when the intent classifier sees no command
  [see]            url, model (qwen3-vl:2b), timeout_s: questions about the camera picture and the
                   search missions' second look (see.py); needs services/llm, not hailo-ollama
  [claude]         Claude via the Anthropic API (needs internet and a key)
  [remote]         OpenAI-compatible server in the LAN (optional, e.g. a Mac)
  [litert]         Gemma 4 E2B on the Pi via LiteRT-LM
  keyword parser, always last; without a FunctionGemma for the language it is
                   the intent classifier (intent.py) in front of the keyword rules
  [intent]         model (default: services/agent/intent.npz, "" = keyword rules only),
                   threshold (default 0.6)
--fake uses only the keyword parser (with the intent classifier).

[agent] language is the preset; languages lists what the web UI may switch
to (retained config/language). Shared brains stay loaded, the FunctionGemma
of a language is loaded the first time it is used and kept.

[missions] (optional): policies (true: with the policy gait the learned
policies drive, pilot.py), min_battery_percent, min_battery_minutes, max_duration_s, max_steps,
max_retries; missions run on their own thread (agent.mission_loop).
"""
import signal
import threading

from services.common import config
from services.common.mqtt import make_bus

from .agent import Agent
from .brains import BrainUnavailable, ClaudeBrain, KeywordBrain, LiteRtBrain, OpenAiBrain
from .chat import ChatBrain
from .functiongemma import FunctionGemmaBrain
from .intent import DEFAULT_MODEL, IntentBrain, IntentModel
from .missions import MissionRunner
from .info import GEOIP_URL, Weather
from .see import Eyes, SeeBrain
from .tools import build_tools, default_fetch_snapshot
from .world import World

SUBSCRIPTIONS = ("status", "arbiter/status", "state/motion", "state/battery", "event/rejected", "arbiter/rejected",
                 "event/stop", "sensor/vision/detections", "sensor/ultrasonic/distance", "sensor/gamepad/state",
                 "sensor/speech/text", "sensor/speech/wake", "agent/ask", "map/frontier", "map/route", "map/rooms", "config/language",
                 "config/brain", "sensor/vision/imprint", "sensor/vision/status",
                 "state/gait", "state/drive", "sensor/imu/attitude", "sensor/vision/floor",
                 "sensor/vision/depth")                                          # what the policies see (pilot.py)


def command_models(cfg, language):
    """[functiongemma.<language>] model/missions, or the older single
    [functiongemma] model (then for the preset language only)."""
    commands = cfg.get("functiongemma", {})
    per_language = commands.get(language)
    if isinstance(per_language, dict):
        return per_language
    if commands.get("model") and language == cfg.get("agent", {}).get("language", "de"):
        return commands
    return {}


def command_brain(cfg, tools, language, hand_on=None):
    """The FunctionGemma model of `language`, or None. hand_on(text): an
    unsure or invalid call is handed to the next brain instead of asking back."""
    commands = cfg.get("functiongemma", {})
    model = command_models(cfg, language)
    if not model.get("model"):
        return None
    try:
        brain = FunctionGemmaBrain(model["model"], tools, cache_dir=commands.get("cache_dir"),
                                   chat=commands.get("chat", "self"), min_score=commands.get("min_score", -0.3),
                                   unsure=commands.get("unsure", "ask"), missions=model.get("missions", False),
                                   info=model.get("info", False), language=language, hand_on=hand_on,
                                   tools_in_prompt=model.get("tools_in_prompt", True))
        print("agent: loaded %s" % model["model"])
        return brain
    except BrainUnavailable as e:
        print("agent: FunctionGemma (%s) not available: %s" % (language, e))
        return None


def keyword_brain(cfg, tools, language, command=None):
    """The last brain: keyword rules, with the intent classifier in front when
    no FunctionGemma serves the language (a Pi 4: LiteRT-LM needs AES)."""
    intent = cfg.get("intent", {})
    model = intent.get("model", DEFAULT_MODEL)
    if command is None and model:
        try:
            brain = IntentBrain(tools, model, language, threshold=intent.get("threshold", 0.6))
            print("agent: intent classifier %s (%s)" % (model, language))
            return brain
        except (OSError, ImportError, ValueError, KeyError) as e:
            print("agent: intent classifier not available, keyword rules only: %s" % e)
    return KeywordBrain(tools, language)


def command_check(cfg):
    """fn(text) -> True (a command), False (no command, e.g. small talk) or
    None, from the intent classifier; None without numpy or a model."""
    model_path = cfg.get("intent", {}).get("model", DEFAULT_MODEL)
    if not model_path:
        return lambda text: None
    try:
        model = IntentModel(model_path)
    except (OSError, ImportError, ValueError, KeyError) as e:
        print("agent: no intent classifier for the chat model: %s" % e)
        return lambda text: None

    def is_command(text):
        return model.predict(text, top=1)[0][0] != "none"
    return is_command


def chat_brain(cfg, language, is_command):
    chat = cfg.get("chat", {})
    if not chat.get("url"):
        return None
    return ChatBrain(chat["url"], chat.get("model", "qwen3:1.7b"), language, is_command=is_command,
                     timeout=chat.get("timeout_s", 30), max_sentences=chat.get("max_sentences", 2))


def eyes(cfg, fake):
    """The model that looks at the camera picture, or None."""
    see = cfg.get("see", {})
    if fake or not see.get("url"):
        return None
    url = see.get("snapshot_url", "http://127.0.0.1:8081/snapshot.jpg")
    return Eyes(see["url"], see.get("model", "qwen3-vl:2b"), lambda: default_fetch_snapshot(url),
                timeout=see.get("timeout_s", 30))


def shared_brains(cfg, tools, fake):
    """Brains that answer in the language of the request (Claude, a server, Gemma 4): loaded once."""
    brains = []
    if not fake:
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
    return brains


class Languages:
    """Brains per language, built on first use and kept: [FunctionGemma of the
    language] + [chat model in the language] + shared brains + [keywords of the language]."""

    def __init__(self, cfg, tools, fake):
        self.cfg, self.tools, self.fake = cfg, tools, fake
        self.shared = shared_brains(cfg, tools, fake)
        self.is_command = command_check(cfg) if cfg.get("chat", {}).get("url") and not fake else None
        self._built = {}

    def __call__(self, language):
        if language not in self._built:
            chat = chat_brain(self.cfg, language, self.is_command) if self.is_command else None
            # unsure about something that is no command: let the chat model answer it
            hand_on = (lambda text: self.is_command(text) is False) if chat else None
            command = None if self.fake else command_brain(self.cfg, self.tools, language, hand_on)
            keywords = keyword_brain(self.cfg, self.tools, language, command)
            self._built[language] = ([command] if command else []) + ([chat] if chat else []) + self.shared + [keywords]
        brains = self._built[language]
        return list(brains), brains[-1].mission

    def close(self):
        seen = set()
        for brains in self._built.values():
            for brain in brains:
                close = getattr(brain, "close", None)
                if close and id(brain) not in seen:
                    seen.add(id(brain))
                    close()


def policies():
    """MissionRunner's equip, or None without numpy or learned_locomotion."""
    try:
        from .pilot import Pilots
    except ImportError as e:
        print("agent: missions walk by the rules, no policies (%s)" % e)
        return None
    return Pilots().equip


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
                           max_steps=missions.get("max_steps", 40), max_retries=missions.get("max_retries", 3),
                           send_drive=world.send_drive, equip=policies() if missions.get("policies", True) else None)
    current = {"language": language}
    place = cfg.get("location", {})
    weather = Weather(place.get("latitude"), place.get("longitude"), place.get("name", ""),
                      auto=bool(place.get("auto", False)), geoip_url=place.get("geoip_url", GEOIP_URL))
    look = eyes(cfg, args.fake)
    tools = build_tools(world, speed=agent_cfg.get("speed", 60), log=lambda t: print("tool:", t), runner=runner,
                        language=lambda: current["language"], weather=weather, eyes=look)
    languages = Languages(cfg, tools, args.fake)

    def switch(new):
        built = languages(new)
        current["language"] = new
        return built

    brains, fast_path = languages(language)
    agent = Agent(bus.publish, brains, agent_cfg, world=world, runner=runner, fast_path=fast_path, switch=switch,
                  see=look and SeeBrain(look, lambda: current["language"],
                                        moving=lambda: world.motion.get("status") == "running",
                                        describe=world.describe))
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
    languages.close()
    bus.stop()


if __name__ == "__main__":
    main()
