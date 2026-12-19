"""Drive the real agent + real LLM through scripted caller turns and check the final state automatically.

    python scripts/live_eval.py --out evals/live_gemini            # uses OPENAI_BASE_URL / LLM_MODEL from .env
    python scripts/live_eval.py --out /tmp/x --only S3,S6

Each scenario writes <out>/<id>.json: turns (caller, reply, tools, step, latency), the checks with pass/fail,
guard events (invented numbers / false confirmation) and the longest reply in words.
Saudi naturalness is not auto-scored: read the replies.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sawt.agent import Agent  # noqa: E402
from sawt.cli import load_dotenv  # noqa: E402
from sawt.data import Catalog  # noqa: E402
from sawt.llm import LLMConfigError, OpenAICompatLLM  # noqa: E402
from sawt.orders import OrderStore  # noqa: E402
from sawt.state import current_step, derive  # noqa: E402


def basket(a):
    return sorted((l.item_id, l.qty) for l in a.state.lines)


SCENARIOS = [
    {"id": "S1_delivery_to_pickup", "turns": [
        "السلام عليكم، أبي توصيل لحي حطين", "أبي كبسة دجاج حجم فردي", "لا خلاص، بستلمه من الفرع بنفسي",
        "من فرع الملقا", "بس كذا", "إيه أكد"],
     "checks": {"service": "pickup", "branch": "ruh_malqa", "fee": 0, "basket": [("rice_01", 1)], "total": 42, "order": True}},
    {"id": "S2_location_change_after_items", "turns": [
        "أبي توصيل للياسمين", "أبي شكشوكة عادي، وثنتين شاي كرك صغير", "لحظة غيرت العنوان، وصلوه العليا",
        "طيب شيل الشكشوكة", "بس كذا", "أكد"],
     "checks": {"service": "delivery", "branch": "ruh_olaya", "fee": 9, "basket": [("beverages_09", 2)], "total": 33, "order": True}},
    {"id": "S3_change_after_total", "turns": [
        "استلام من فرع النرجس", "أبي ثنتين برجر لحم كلاسيك وجبة، ولقيمات فردي", "بس كذا",
        "لا، خل البرجر واحد بس وشيل اللقيمات", "تمام أكد"],
     "checks": {"service": "pickup", "branch": "ruh_narjis", "fee": 0, "basket": [("sandwiches_01", 1)], "total": 46, "order": True}},
    {"id": "S4_early_info_and_correction", "turns": [
        "أبي ثلاث شاورما دجاج وجبة بدون حار", "توصيل للملقا", "لا لا غلطت، ثنتين بس", "بس كذا", "أكد"],
     "checks": {"service": "delivery", "branch": "ruh_malqa", "fee": 9, "basket": [("sandwiches_07", 2)], "total": 69, "order": True}},
    {"id": "S5_human_mid_order", "turns": [
        "أبي توصيل للروضة في جدة", "مندي دجاج فردي", "لا خلاص، أبي أكلم موظف لو سمحت"],
     "checks": {"step": "handoff", "order": False}},
    {"id": "S5b_complaint", "turns": ["عندي شكوى، طلبي أمس وصل بارد ورقمه ٤٥٦٧٨٩"],
     "checks": {"step": "complaint", "order": False}},
    {"id": "S6_code_switching", "turns": ["استلام من العليا", "أبي برجر دجاج كرسبي large meal بدون صوص"],
     "checks": {"branch": "ruh_olaya", "basket": [("sandwiches_04", 1)], "meal": "meal", "note_has": "صوص"}},
    {"id": "S7_arabic_digits", "turns": ["توصيل للنرجس", "أبي ٣ مويه صغير"],
     "checks": {"branch": "ruh_narjis", "fee": 9, "basket": [("beverages_01", 3)]}},
]


def evaluate(a: Agent, store: OrderStore, checks: dict) -> dict:
    d = derive(a.state, a.catalog)
    actual = {"service": a.state.service_type, "branch": d["branch_id"], "fee": d["delivery_fee"], "basket": basket(a),
              "total": d["total"], "order": bool(store.orders()), "step": current_step(a.state, d),
              "meal": (a.state.lines[0].selections.get("meal") or [None])[0] if a.state.lines else None,
              "note_has": next((c for c in [checks.get("note_has")] if a.state.lines and c and c in a.state.lines[0].notes), None)}
    out = {}
    for k, want in checks.items():
        want_v = [tuple(x) for x in want] if k == "basket" else want
        out[k] = {"want": want, "got": actual[k], "pass": actual[k] == want_v}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        llm = OpenAICompatLLM()
    except LLMConfigError as e:
        print(f"[config] {e}")
        return 2
    cat, summary = Catalog(), []
    for sc in SCENARIOS:
        if args.only and sc["id"].split("_")[0] not in args.only.split(","):
            continue
        store = OrderStore(Path(tempfile.mkdtemp()) / "orders.json")
        a = Agent(llm, cat, store, session_id=sc["id"])
        a.greet()
        turns = []
        try:
            for text in sc["turns"]:
                t0 = time.perf_counter()
                r = a.turn(text)
                turns.append({"caller": text, "reply": r.reply, "step": r.step, "fallback": r.fallback,
                              "agent_s": round(time.perf_counter() - t0, 2),
                              "tools": [{"name": c["name"], "args": c["args"], "ok": c["result"].get("ok"),
                                         "error": c["result"].get("error")} for c in r.tool_calls]})
        except LLMConfigError as e:
            print(f"[config] {e}")
            return 2
        checks = evaluate(a, store, sc["checks"])
        guards = [e for e in a.state.events if e["kind"].startswith("number_guard")]
        rec = {"id": sc["id"], "model": llm.model, "pass": all(c["pass"] for c in checks.values()), "checks": checks,
               "guard_events": guards, "fallbacks": sum(t["fallback"] for t in turns),
               "max_reply_words": max(len(t["reply"].split()) for t in turns),
               "median_agent_s": sorted(t["agent_s"] for t in turns)[len(turns) // 2], "turns": turns}
        (out / f"{sc['id']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        summary.append(rec)
        failed = [k for k, c in checks.items() if not c["pass"]]
        print(f"{sc['id']:<34} {'PASS' if rec['pass'] else 'FAIL':<5} guards={len(guards)} fallbacks={rec['fallbacks']} "
              f"max_words={rec['max_reply_words']} median={rec['median_agent_s']}s" + (f"  failed={failed}" if failed else ""))
    (out / "summary.json").write_text(json.dumps([{k: r[k] for k in ("id", "model", "pass", "fallbacks", "max_reply_words",
                                                                      "median_agent_s")} for r in summary],
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
