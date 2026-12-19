"""Plain-text state panel printed after every turn (for the demo video and debugging)."""
from __future__ import annotations

import json

from .state import current_step, derive


def _short(v, n=90) -> str:
    s = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
    return s if len(s) <= n else s[: n - 1] + "…"


def render(agent, tool_calls: list[dict] | None = None) -> str:
    s, cat = agent.state, agent.catalog
    d = derive(s, cat)
    rows = [f"step: {current_step(s, d)}   service: {s.service_type or '-'}   area: {d['zone_ar'] or '-'}"
            f"   branch: {d['branch_ar'] or '-'}",
            f"fee: {d['delivery_fee']:g} SAR   ETA: {d['eta_minutes'] or '-'} min   quote: "
            f"{s.quoted_hash if d['quote_valid'] else ('stale' if s.quoted_hash else '-')}   order: {s.confirmed_order_id or '-'}"]
    for l in d["lines"]:
        opts = "، ".join(o["ar"] for o in l["options"])
        flag = f"  ⚠ {','.join(l['issues'])}" if l["issues"] else ""
        note = f"  [{l['notes']}]" if l["notes"] else ""
        rows.append(f"  #{l['line_id']} {l['qty']} x {l['name_ar']} ({opts}) @ {l['unit_price']:g} = {l['line_total']:g}{note}{flag}")
    if not d["lines"]:
        rows.append("  (basket empty)")
    rows.append(f"subtotal: {d['subtotal']:g}   total: {d['total']:g} SAR")
    if s.handoff or s.complaint:
        rows.append(f"handoff: {s.handoff or '-'}   complaint: {s.complaint['id'] if s.complaint else '-'}")
    for tc in tool_calls or []:
        r = tc["result"]
        status = "dup-ignored" if r.get("duplicate_call_ignored") else ("ok" if r.get("ok") else f"ERR {r.get('error')}")
        rows.append(f"  → {tc['name']}({_short(tc['args'], 70)}) {status}")
    width = 78
    return "\n".join(["┌" + "─" * width] + ["│ " + r for r in rows] + ["└" + "─" * width])
