"""Replay one full Arabic order through the real agent loop and tools with a scripted FakeLLM (no API keys).

The fake only decides which tools to call; every fact in its replies is read from tool results / the state block,
exactly as the system prompt requires of a real model.

    python scripts/demo_scripted.py            # text + state panel
    python scripts/demo_scripted.py --tts out/demo   # also synthesize each reply with the configured TTS
    python scripts/demo_scripted.py --audio-in samples/demo --tts out/demo   # full audio loop, LLM decisions scripted
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sawt.agent import Agent  # noqa: E402
from sawt.data import Catalog  # noqa: E402
from sawt.llm import FakeLLM, call, say, tool_result  # noqa: E402
from sawt.orders import OrderStore  # noqa: E402
from sawt.panel import render  # noqa: E402

USER_TURNS = [
    "السلام عليكم، أبي أطلب توصيل لحي النرجس",
    "أبي ثلاث شاورما دجاج large meal بدون صوص، وشكشوكة",
    "لا لا، الشاورما ثنتين بس. والشكشوكة عادي",
    "ترى غيرت رأيي، وصلوها على العليا عند بيت أهلي",
    "إيه شيلها وزيد مويتين صغار",
    "لا بس كذا",
    "لحظة، خل المويه وحدة بس",
    "تمام، أكد الطلب",
]


def state_of(messages: list[dict]) -> dict:
    return json.loads(messages[1]["content"].removeprefix("STATE "))


def script() -> list:
    t = lambda m, name: tool_result(m, name)  # noqa: E731
    readback = lambda m: say(t(m, "get_quote")["readback_ar"])  # noqa: E731
    return [
        # 1. delivery area first
        call(("set_delivery_location", {"area": "النرجس"})),
        lambda m: say(f"وعليكم السلام، أبشر. التوصيل للنرجس من {state_of(m)['branch']} ورسومه "
                      f"{t(m, 'set_delivery_location')['totals']['delivery_fee']:g} ريال. وش تحب تطلب؟"),
        # 2. code-switched order; shakshuka needs a portion choice
        call(("search_menu", {"query": "شاورما دجاج"}), ("search_menu", {"query": "شكشوكة"})),
        call(("add_item", {"item_id": "sandwiches_07", "qty": 3, "selections": ["large meal", "بدون صوص"]}),
             ("add_item", {"item_id": "breakfast_01", "qty": 1})),
        say("تمام، سجلت ثلاث شاورما دجاج وجبة بدون صوص. الشكشوكة تبيها عادي ولا كبير؟"),
        # 3. quantity correction + answer to the pending question
        call(("update_item", {"line_id": 1, "qty": 2}), ("update_item", {"line_id": 2, "selections": ["عادي"]})),
        say("ولا يهمك، صارت الشاورما ثنتين، والشكشوكة عادي."),
        # 4. location change after items: branch, fee, ETA and availability change
        call(("set_delivery_location", {"area": "العليا", "details": "بيت الأهل"})),
        lambda m: say(f"تم، العليا يخدمها {state_of(m)['branch']} ورسوم التوصيل {state_of(m)['delivery_fee']:g} ريال. "
                      "للأسف الشكشوكة مو متوفرة في هذا الفرع، أشيلها من الطلب؟"),
        # 5. remove flagged line with consent, add water
        call(("remove_item", {"line_id": 2}), ("search_menu", {"query": "مويه"})),
        call(("add_item", {"item_id": "beverages_01", "qty": 2, "selections": ["صغير"]})),
        say("شلتها، وزدت مويتين صغار. تبي شي ثاني؟"),
        # 6. read-back
        call(("get_quote", {})), readback,
        # 7. change after hearing the total -> new quote
        call(("update_item", {"line_id": 3, "qty": 1})), call(("get_quote", {})), readback,
        # 8. confirm (sent twice in one response: the duplicate is ignored)
        lambda m: call(("confirm_order", {"quote_id": state_of(m)["quote_id"]}),
                       ("confirm_order", {"quote_id": state_of(m)["quote_id"]})),
        lambda m: say(f"تم تأكيد طلبك، رقم الطلب {t(m, 'confirm_order')['order_id']}، ويوصلك خلال "
                      f"{t(m, 'confirm_order')['eta_minutes']} دقيقة تقريبًا. بالعافية!"),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts", metavar="DIR", help="also write reply_XX audio with the configured TTS")
    ap.add_argument("--orders", default="out/demo_orders.json")
    ap.add_argument("--audio-in", metavar="DIR", help="transcribe turn_XX.wav with the configured STT and feed the transcript")
    args = ap.parse_args()
    agent = Agent(FakeLLM(script()), Catalog(), OrderStore(args.orders), session_id="demo")
    tts = None
    if args.tts:
        from sawt.speech import make_tts
        tts = make_tts()
        Path(args.tts).mkdir(parents=True, exist_ok=True)
    stt = None
    if args.audio_in:
        from sawt.speech import make_stt
        stt = make_stt()
        print(f"STT={stt.name}  (LLM decisions are scripted; tools, state, STT and TTS are real)")
    print(f"Agent: {agent.greet()}")
    if tts:
        print(f"  audio: {tts.synthesize(agent.history[-1]['content'], Path(args.tts) / 'reply_00')}")
    for i, text in enumerate(USER_TURNS, 1):
        if stt:
            t0 = time.perf_counter()
            heard = stt.transcribe(Path(args.audio_in) / f"turn_{i:02d}.wav").strip()
            print(f"\nSTT heard ({time.perf_counter() - t0:.1f}s): {heard}")
            text = heard
        res = agent.turn(text)
        print(f"\nCaller [{i}]: {text}\nAgent: {res.reply}")
        print(render(agent, res.tool_calls))
        if tts:
            print(f"  audio: {tts.synthesize(res.reply, Path(args.tts) / f'reply_{i:02d}')}")
    return 0 if agent.state.confirmed_order_id else 1


if __name__ == "__main__":
    sys.exit(main())
