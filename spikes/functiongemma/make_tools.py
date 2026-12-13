#!/usr/bin/env python3
"""Write work/tools.json: the JSON schemas of the short-docstring tools
(fg_tools.py), as the chat template renders them for training and
evaluation. LiteRT-LM builds the same declarations from the functions.

Since round 5 the mission tools are included (--no-missions: the seven
tools of rounds 1-4). The robot's agent writes the prompt itself
(services/agent/functiongemma.py, DECLARATIONS + MISSION_DECLARATIONS);
this checks that it matches the chat template's rendering character for
character, since a model trained on one prompt does not work with another.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "agent"))

from transformers import AutoTokenizer  # noqa: E402
from transformers.utils import get_json_schema  # noqa: E402

from bench_agent import FakeWorld  # noqa: E402
from fg_tools import short  # noqa: E402
from services.agent import functiongemma  # noqa: E402
from services.agent.missions import MissionRunner  # noqa: E402
from services.agent.tools import build_tools  # noqa: E402


def same_prompt(tools, missions, tokenizer_dir, info=False):
    """The developer turn of the chat template == functiongemma.prefix()."""
    from gen_data import PROMPT
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    rendered = tokenizer.apply_chat_template([{"role": "developer", "content": PROMPT},
                                              {"role": "user", "content": "x"}], tools=tools, tokenize=False)
    ours = functiongemma.prefix(missions=missions, info=info)
    start = rendered.index("<start_of_turn>developer")
    return rendered[start:start + len(ours)] == ours, rendered[start:start + len(ours) + 40], ours


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-missions", action="store_true")
    parser.add_argument("--info", action="store_true", help="with calculate/current_time/weather (de-round6, en-round2)")
    parser.add_argument("--tokenizer", default=os.path.join(HERE, "work", "base"))
    args = parser.parse_args()
    runner = None if args.no_missions else MissionRunner(lambda *a: "x", lambda cmd_id: None, lambda *a: None)
    tools = [get_json_schema(f) for f in short(build_tools(FakeWorld(), runner=runner), info=args.info)]
    ok, rendered, ours = same_prompt(tools, not args.no_missions, args.tokenizer, info=args.info)
    if not ok:
        sys.exit("functiongemma.prefix() differs from the chat template:\n  template: %s\n  ours:     %s"
                 % (rendered, ours))
    out = os.path.join(HERE, "work", "tools.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(tools, open(out, "w"), indent=1)
    print("wrote %s (%d tools), matches functiongemma.prefix()" % (out, len(tools)))
