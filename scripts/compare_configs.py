"""Replay the expected-outcome suite against two agent configs and show what improved and what regressed.

    python scripts/compare_configs.py configs/agent.v1.json configs/agent.v2.json

Cases are deterministic tool-call sequences (evals/cases.json); ["confirm", {}] confirms the latest quote.
This covers the tool/state layer of a change. LLM-level replays need recorded calls and a model (see PRODUCT.md).
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sawt.data import Catalog  # noqa: E402
from sawt.orders import OrderStore  # noqa: E402
from sawt.state import OrderState, current_step, derive  # noqa: E402
from sawt.tools import Tools, load_config  # noqa: E402


def run_case(case: dict, config: dict, cat: Catalog) -> tuple[bool, list[str]]:
    store = OrderStore(Path(tempfile.mkdtemp()) / "orders.json")
    t = Tools(OrderState(case["id"]), cat, store, config)
    offers, last_quote, quote_ok = [], None, None
    for name, args in case["calls"]:
        if name == "confirm":
            t.call("confirm_order", {"quote_id": last_quote or "none"})
            continue
        res = t.call(name, args)
        if name == "get_quote":
            quote_ok = res["ok"]
            last_quote = res.get("quote_id")
            if res.get("addon_offer"):
                offers.append(res["addon_offer"]["item_id"])
    d = derive(t.s, cat)
    actual = {"step": current_step(t.s, d), "total": d["total"], "order_created": bool(store.orders()),
              "offers": len(offers), "offer_item": offers[0] if offers else None, "quote_ok": quote_ok}
    fails = [f"{k}: expected {v!r}, got {actual[k]!r}" for k, v in case["expect"].items() if actual[k] != v]
    return not fails, fails


def main(base: str, cand: str) -> int:
    cat = Catalog()
    cases = json.loads((ROOT / "evals/cases.json").read_text(encoding="utf-8"))
    a, b = load_config(base), load_config(cand)
    rows, regressed = [], 0
    for c in cases:
        pa, _ = run_case(c, a, cat)
        pb, why = run_case(c, b, cat)
        verdict = {(False, True): "IMPROVED", (True, False): "REGRESSED"}.get((pa, pb), "same")
        regressed += verdict == "REGRESSED"
        rows.append(f"{c['id']:<40} {'pass' if pa else 'FAIL':<5} {'pass' if pb else 'FAIL':<5} {verdict}"
                    + (f"   ({'; '.join(why)})" if not pb else ""))
    print(f"{'case':<40} {a['version']:<5} {b['version']:<5} verdict\n" + "\n".join(rows))
    passed = sum(run_case(c, b, cat)[0] for c in cases)
    print(f"\n{b['version']}: {passed}/{len(cases)} pass, {regressed} regressed -> {'PROMOTE' if regressed == 0 and passed == len(cases) else 'BLOCK'}")
    return 1 if regressed else 0


if __name__ == "__main__":
    sys.exit(main(*(sys.argv[1:3] if len(sys.argv) >= 3 else ["configs/agent.v1.json", "configs/agent.v2.json"])))
