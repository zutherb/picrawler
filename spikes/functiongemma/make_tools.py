#!/usr/bin/env python3
"""Write work/tools.json: the JSON schemas of the short-docstring tools
(fg_tools.py), as the chat template renders them for training and
evaluation. LiteRT-LM builds the same declarations from the functions."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "agent"))

from transformers.utils import get_json_schema  # noqa: E402

from bench_agent import FakeWorld  # noqa: E402
from fg_tools import short  # noqa: E402
from services.agent.tools import build_tools  # noqa: E402

if __name__ == "__main__":
    out = os.path.join(HERE, "work", "tools.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump([get_json_schema(f) for f in short(build_tools(FakeWorld()))], open(out, "w"), indent=1)
    print("wrote", out)
