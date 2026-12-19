"""CLI: `python -m sawt text` (type Arabic) and `python -m sawt voice --in <wav|folder>`."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from .agent import Agent
from .data import DATA_DIR, Catalog
from .llm import LLMConfigError, OpenAICompatLLM
from .orders import OrderStore
from .panel import render


def load_dotenv(path: Path = Path(".env")) -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def build_agent(llm=None) -> Agent:
    return Agent(llm or OpenAICompatLLM(), Catalog(), OrderStore(os.environ.get("SAWT_ORDERS", DATA_DIR / "orders.json")))


def run_text(args) -> int:
    agent = build_agent()
    print(f"Agent: {agent.greet()}")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if text in ("exit", "quit", "خروج"):
            return 0
        res = agent.turn(text)
        print(f"Agent: {res.reply}")
        if not args.quiet:
            print(render(agent, res.tool_calls))


def run_voice(args) -> int:
    from .speech import make_stt, make_tts, voice_session
    agent = build_agent()
    return voice_session(agent, Path(args.inp), Path(args.out), make_stt(), make_tts(), play=args.play)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(prog="python -m sawt")
    sub = p.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("text", help="interactive text chat in Arabic")
    t.add_argument("--quiet", action="store_true", help="hide the state panel")
    v = sub.add_parser("voice", help="audio in -> STT -> agent -> TTS -> audio out")
    v.add_argument("--in", dest="inp", required=True, help="a .wav file or a folder of turn_XX.wav files")
    v.add_argument("--out", default="out", help="folder for reply_XX audio and transcript.json")
    v.add_argument("--play", action="store_true", help="play each reply with afplay (macOS)")
    args = p.parse_args(argv)
    try:
        return run_text(args) if args.mode == "text" else run_voice(args)
    except LLMConfigError as e:
        print(f"\n[config] {e}", file=sys.stderr)
        return 2
