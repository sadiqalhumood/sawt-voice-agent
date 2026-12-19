"""Order state (only what the caller said) and the pure functions that derive everything else.

Nothing derived (branch, fee, ETA, prices, totals, issues, current step) is ever stored, so a change
to an earlier answer can never leave stale values behind.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field

from .data import Catalog

# Groups the agent must ask about; other required groups get a 0-price default that is read back.
ASK_GROUPS = {"portion", "size", "meal"}


@dataclass
class Line:
    line_id: int
    item_id: str
    qty: int
    selections: dict[str, list[str]] = field(default_factory=dict)
    notes: str = ""
    defaulted: list[str] = field(default_factory=list)  # groups we filled with a default (read back to caller)


@dataclass
class OrderState:
    session_id: str
    intent: str | None = None            # order | info | complaint
    service_type: str | None = None      # delivery | pickup
    zone_id: str | None = None
    address_note: str = ""
    pickup_branch_id: str | None = None
    lines: list[Line] = field(default_factory=list)
    next_line_id: int = 1
    quoted_hash: str | None = None
    confirmed_order_id: str | None = None
    handoff: str | None = None           # reason, when the caller asked for a human
    complaint: dict | None = None
    offers_made: list[str] = field(default_factory=list)  # add-on offers already made (never repeated)
    events: list[dict] = field(default_factory=list)

    def log(self, kind: str, **data) -> None:
        self.events.append({"t": round(time.time(), 3), "kind": kind, **data})

    def line(self, line_id: int) -> Line | None:
        return next((l for l in self.lines if l.line_id == line_id), None)

    def to_dict(self) -> dict:
        return asdict(self)


def snapshot_hash(s: OrderState) -> str:
    """Hash of everything the read-back covers. A quote is only valid while this is unchanged."""
    payload = {
        "service": s.service_type, "zone": s.zone_id, "branch": s.pickup_branch_id, "address": s.address_note,
        "lines": [[l.line_id, l.item_id, l.qty, {g: sorted(v) for g, v in sorted(l.selections.items())}, l.notes]
                  for l in s.lines],
    }
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:10]


def branch_id(s: OrderState, cat: Catalog) -> str | None:
    if s.service_type == "delivery" and s.zone_id:
        return cat.zones[s.zone_id]["branch_id"]
    if s.service_type == "pickup":
        return s.pickup_branch_id
    return None


def price_line(line: Line, cat: Catalog, branch: str | None) -> dict:
    item = cat.items[line.item_id]
    unit = item.base_price
    chosen, issues = [], []
    for gid, opt_ids in line.selections.items():
        g = item.groups[gid]
        for oid in opt_ids:
            o = g.options[oid]
            unit += o.delta
            chosen.append({"group": gid, "id": oid, "ar": o.name_ar, "delta": o.delta})
    for gid, g in item.groups.items():
        if len(line.selections.get(gid, [])) < g.min:
            issues.append(f"needs_choice:{gid}")
    if branch and not item.available[branch]:
        issues.append(f"unavailable_at:{branch}")
    return {"line_id": line.line_id, "item_id": item.id, "name_ar": item.name_ar, "qty": line.qty,
            "options": chosen, "notes": line.notes, "defaulted": line.defaulted,
            "unit_price": unit, "line_total": unit * line.qty, "issues": issues}


def derive(s: OrderState, cat: Catalog) -> dict:
    """Single source of every derived fact. Called fresh whenever needed; never cached in state."""
    b = branch_id(s, cat)
    zone = cat.zones.get(s.zone_id) if s.zone_id else None
    fee = float(zone["fee"]) if (s.service_type == "delivery" and zone) else 0.0
    eta = None
    if b:
        eta = cat.branches[b]["prep_minutes"] + (zone["travel_minutes"] if s.service_type == "delivery" and zone else 0)
    lines = [price_line(l, cat, b) for l in s.lines]
    subtotal = sum(l["line_total"] for l in lines)
    blockers = []
    if s.service_type is None:
        blockers.append("service_type_missing")
    elif s.service_type == "delivery" and not s.zone_id:
        blockers.append("delivery_area_missing")
    elif s.service_type == "pickup" and not s.pickup_branch_id:
        blockers.append("pickup_branch_missing")
    if not lines:
        blockers.append("basket_empty")
    for l in lines:
        blockers += [f"line{l['line_id']}:{i}" for i in l["issues"]]
    h = snapshot_hash(s)
    return {"branch_id": b, "branch_ar": cat.branches[b]["name_ar"] if b else None, "zone_ar": zone["name_ar"] if zone else None,
            "delivery_fee": fee, "eta_minutes": eta, "lines": lines, "subtotal": subtotal, "total": subtotal + fee,
            "blockers": blockers, "hash": h, "quote_valid": s.quoted_hash == h}


def current_step(s: OrderState, d: dict) -> str:
    """The journey step is a pure function of state (+ derived facts)."""
    if s.handoff:
        return "handoff"
    if s.complaint:
        return "complaint"
    if s.confirmed_order_id:
        return "done"
    if s.service_type is None:
        if s.intent is None and not s.lines:
            return "greeting"
        return "info" if s.intent == "info" and not s.lines else "service"
    if s.service_type == "delivery" and not s.zone_id:
        return "location"
    if s.service_type == "pickup" and not s.pickup_branch_id:
        return "branch"
    if not s.lines:
        return "ordering"
    if any(l["issues"] for l in d["lines"]):
        return "fix_items"
    if d["quote_valid"]:
        return "await_confirmation"
    if s.quoted_hash:
        return "review"  # something changed after the read-back: a fresh read-back is required
    return "ordering"


GUIDANCE = {
    "greeting": "رحّب بالعميل واسأل: توصيل ولا استلام من الفرع؟ (أو استفسار/شكوى).",
    "info": "جاوب على سؤاله باستخدام search_menu/get_item_details، ثم اعرض عليه يطلب.",
    "service": "اسأل: توصيل ولا استلام؟ ثم set_service_type. احتفظ بأي أصناف ذكرها.",
    "location": "اسأل عن الحي للتوصيل ثم set_delivery_location.",
    "branch": "اسأل أي فرع يناسبه للاستلام ثم set_pickup_branch.",
    "ordering": "ساعده يختار من المنيو (search_menu ثم add_item). لما يقول خلاص، استدعِ get_quote واقرأ الطلب والمجموع.",
    "fix_items": "فيه أصناف تحتاج تعديل (خيار ناقص أو غير متوفر بالفرع). اسأله واستخدم update_item أو remove_item. لا تحذف بدون موافقته.",
    "review": "الطلب تغيّر بعد القراءة. استدعِ get_quote واقرأ الطلب الجديد والمجموع قبل التأكيد.",
    "await_confirmation": "قرأت الطلب. إذا أكّد العميل بوضوح استدعِ confirm_order بنفس quote_id. إذا غيّر شي عدّل ثم اقرأ من جديد.",
    "done": "الطلب مؤكد. أعطه رقم الطلب والوقت المتوقع وودّعه. أي تعديل يحتاج موظف (request_human).",
    "complaint": "الشكوى مسجلة. طمّنه أن الفريق بيتواصل معه وأعطه رقم الشكوى.",
    "handoff": "قل له إنك بتحوله لموظف الحين. لا تكمل الطلب.",
}


def summary(s: OrderState, d: dict, step: str) -> dict:
    """Compact state block given to the LLM each round (the source of truth, not the chat history)."""
    return {
        "step": step, "guidance": GUIDANCE[step], "intent": s.intent, "service_type": s.service_type,
        "zone": d["zone_ar"], "address_note": s.address_note or None, "branch": d["branch_ar"],
        "delivery_fee": d["delivery_fee"], "eta_minutes": d["eta_minutes"],
        "basket": [{"line_id": l["line_id"], "item_id": l["item_id"], "name": l["name_ar"], "qty": l["qty"],
                    "options": [o["ar"] for o in l["options"]], "notes": l["notes"] or None,
                    "line_total": l["line_total"], "issues": l["issues"] or None} for l in d["lines"]],
        "total": d["total"], "blockers": d["blockers"], "quote_id": s.quoted_hash if d["quote_valid"] else None,
        "order_id": s.confirmed_order_id, "offers_made": s.offers_made or None,
    }
