"""Deterministic tools. They own every fact; the LLM only chooses which to call.

Every mutating tool returns compact JSON with fresh derived totals and what changed.
"""
from __future__ import annotations

import difflib
import json
import os
import time
from pathlib import Path
from typing import Any

from .arabic import normalize, to_western_digits
from .data import Catalog, Item, OptionGroup
from .orders import OrderStore
from .state import ASK_GROUPS, Line, OrderState, current_step, derive, price_line

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_config(path: str | Path | None = None) -> dict:
    """Versioned agent config (feature flags + prompt addendum). SAWT_CONFIG selects it; default is v1."""
    path = path or os.environ.get("SAWT_CONFIG") or CONFIG_DIR / "agent.v1.json"
    return json.loads(Path(path).read_text(encoding="utf-8"))

# Spoken/code-switched option words, scoped per option group: group -> {normalized alias: option_id}
OPTION_ALIASES: dict[str, dict[str, str]] = {
    "size": {"لارج": "large", "large": "large", "كبير": "large", "big": "large", "بيق": "large",
             "ميديم": "medium", "medium": "medium", "وسط": "medium", "سمول": "small", "small": "small",
             "صغير": "small", "صغار": "small", "كبار": "large", "ريجولر": "regular", "regular": "regular", "عادي": "regular", "normal": "regular"},
    "portion": {"لارج": "large", "large": "large", "كبير": "large", "big": "large", "ريجولر": "regular",
                "regular": "regular", "عادي": "regular", "normal": "regular", "سنقل": "single", "single": "single", "فردي": "single",
                "عائلي": "family", "فاميلي": "family", "family": "family", "دبل": "double", "double": "double",
                "مشاركه": "sharing", "sharing": "sharing"},
    "meal": {"ميل": "meal", "meal": "meal", "وجبه": "meal", "كومبو": "meal", "combo": "meal", "large meal": "meal",
             "ساندويتش بس": "sandwich", "ساندويتش فقط": "sandwich", "بس ساندويتش": "sandwich",
             "sandwich only": "sandwich", "سادة": "sandwich", "بدون وجبه": "sandwich"},
    "spice_level": {"بدون حار": "not_spicy", "مو حار": "not_spicy", "not spicy": "not_spicy", "no spicy": "not_spicy",
                    "حار": "hot", "spicy": "hot", "سبايسي": "hot", "hot": "hot", "حار خفيف": "mild", "mild": "mild",
                    "خفيف": "mild", "حار وسط": "medium"},
    "dressing": {"بدون صوص": "none", "no sauce": "none", "no dressing": "none", "بدون صلصه": "none",
                 "الصوص على جنب": "side", "صوص على جنب": "side", "on the side": "side"},
    "ice": {"بدون ثلج": "none", "no ice": "none", "ثلج خفيف": "light", "شوي ثلج": "light"},
    "sweetness": {"بدون سكر": "none", "no sugar": "none", "نص سكر": "half", "half sugar": "half",
                  "سكر زياده": "extra", "extra sugar": "extra"},
}
for _g in ("extras", "toppings"):
    OPTION_ALIASES[_g] = {"جبن زياده": "cheese", "extra cheese": "cheese", "جبنه": "cheese", "مشروم": "mushroom"}

# When the caller's word maps to an option this item doesn't have, try the equivalent basic size.
OPTION_SYNONYMS = {"regular": ["single", "small"], "single": ["regular", "small"], "small": ["regular", "single"]}

MUTATING = {"set_intent", "set_service_type", "set_delivery_location", "set_pickup_branch", "add_item",
            "update_item", "remove_item", "confirm_order", "log_complaint", "request_human"}


def _match_level(value: str, g: OptionGroup) -> tuple[int, str] | None:
    """How well a spoken value matches an option in this group (lower is better)."""
    v = normalize(value)
    aliases = OPTION_ALIASES.get(g.id, {})
    for oid, o in g.options.items():
        if v == oid or v == oid.replace("_", " "):
            return 0, oid
    for oid, o in g.options.items():
        if v in (normalize(o.name_ar), normalize(o.name_en)):
            return 1, oid
    if v in aliases:
        for oid in [aliases[v], *OPTION_SYNONYMS.get(aliases[v], [])]:
            if oid in g.options:
                return 2, oid
    names = {normalize(o.name_ar): oid for oid, o in g.options.items()}
    names.update({normalize(o.name_en): oid for oid, o in g.options.items()})
    close = difflib.get_close_matches(v, list(names), n=1, cutoff=0.82)
    if close:
        return 3, names[close[0]]
    return None


def resolve_selections(item: Item, raw: Any) -> tuple[dict[str, list[str]], list[str], list[str]]:
    """Resolve caller words to option ids, scoped to this item's groups.

    raw is {group: value | [values]} or a flat list of values. Returns (selections, errors, leftovers);
    leftovers are flat-list words that match no option (kept as notes, e.g. 'بدون صوص' on a burger).
    """
    sel: dict[str, list[str]] = {}
    errors: list[str] = []
    leftovers: list[str] = []
    if raw in (None, "", {}, []):
        return sel, errors, leftovers
    if isinstance(raw, str):
        raw = [raw]
    if isinstance(raw, dict):
        for gid, values in raw.items():
            g = item.groups.get(gid)
            if g is None:
                errors.append(f"'{item.name_ar}' has no option group '{gid}'. Groups: {list(item.groups)}")
                continue
            for v in values if isinstance(values, list) else [values]:
                m = _match_level(str(v), g)
                if m is None:
                    errors.append(f"'{v}' is not an option of {gid}. Options: {[o.name_ar for o in g.options.values()]}")
                elif m[1] not in sel.setdefault(gid, []):
                    sel[gid].append(m[1])
    else:
        grouped = {}
        for v in raw:
            if isinstance(v, str) and "=" in v:
                gid, val = (x.strip() for x in v.split("=", 1))
                grouped.setdefault(gid, []).append(val)
        if grouped:
            sel, errors, _ = resolve_selections(item, grouped)
        for v in raw:
            if isinstance(v, str) and "=" in v:
                continue
            hits = [(m[0], gid, m[1]) for gid, g in item.groups.items() if (m := _match_level(str(v), g))]
            if not hits:
                leftovers.append(str(v))
                continue
            hits.sort()
            best = [h for h in hits if h[0] == hits[0][0]]
            if len(best) > 1:
                asked = [h for h in best if h[1] in ASK_GROUPS]
                best = asked if len(asked) == 1 else best
            if len(best) > 1:
                errors.append(f"'{v}' is ambiguous between groups {[h[1] for h in best]}; pass selections as {{group: value}}")
                continue
            _, gid, oid = best[0]
            if oid not in sel.setdefault(gid, []):
                sel[gid].append(oid)
    for gid, ids in sel.items():
        g = item.groups[gid]
        if len(ids) > g.max:
            errors.append(f"{gid}: at most {g.max} choice(s), got {len(ids)}")
    return sel, errors, leftovers


def caller_said(g: OptionGroup, option_id: str, caller_text: str) -> bool:
    """True if the caller's words contain this option (Arabic/English name, id or a spoken alias of it)."""
    text = f" {normalize(caller_text)} "
    o = g.options[option_id]
    words = {normalize(o.name_ar), normalize(o.name_en), option_id.replace("_", " ")}
    words |= {a for a, oid in OPTION_ALIASES.get(g.id, {}).items()
              if oid == option_id or option_id in OPTION_SYNONYMS.get(oid, [])}
    return any(w and f" {w} " in text or (len(w) > 3 and w in text) for w in words)


def options_brief(g: OptionGroup) -> list[str]:
    return [f"{o.name_ar} ({o.name_en}) +{o.delta:g}" if o.delta else f"{o.name_ar} ({o.name_en})" for o in g.options.values()]


class Tools:
    def __init__(self, state: OrderState, catalog: Catalog, store: OrderStore, config: dict | None = None):
        self.s, self.cat, self.store = state, catalog, store
        self.caller_text: str | None = None  # set by the agent each turn; None = no check (direct/tool-level use)
        self.config = config or load_config()

    # ------------------------------------------------------------ plumbing
    def _snap(self) -> dict:
        d = derive(self.s, self.cat)
        return {"step": current_step(self.s, d), "branch": d["branch_id"], "fee": d["delivery_fee"],
                "eta": d["eta_minutes"], "total": d["total"],
                "flagged": {l["line_id"]: l["issues"] for l in d["lines"] if l["issues"]}}

    def _result(self, before: dict, **payload) -> dict:
        after = self._snap()
        changes = {k: [before[k], after[k]] for k in ("branch", "fee", "eta", "total") if before[k] != after[k]}
        newly = {lid: iss for lid, iss in after["flagged"].items() if before["flagged"].get(lid) != iss}
        if newly:
            changes["lines_flagged"] = newly
        out = {"ok": True, **payload, "changes": changes or None, "step": after["step"],
               "totals": {"branch": after["branch"], "delivery_fee": after["fee"], "eta_minutes": after["eta"],
                          "total": after["total"]}}
        return out

    def _unconfirmed_choice(self, item: Item, sel: dict[str, list[str]]) -> dict | None:
        """Must-ask options (size/portion/meal) are accepted only if the caller actually said them recently."""
        if self.caller_text is None:
            return None
        for gid, ids in sel.items():
            if gid in ASK_GROUPS and not all(caller_said(item.groups[gid], oid, self.caller_text) for oid in ids):
                return {"ok": False, "error": "choice_not_said_by_caller", "group": gid,
                        "hint": "the caller has not chosen this; ask them", "options": options_brief(item.groups[gid])}
        return None

    def _closed(self) -> dict | None:
        if self.s.confirmed_order_id:
            return {"ok": False, "error": "order_already_confirmed", "order_id": self.s.confirmed_order_id,
                    "hint": "changes after confirmation need a human: request_human"}
        if self.s.handoff:
            return {"ok": False, "error": "call_handed_to_human"}
        return None

    def call(self, name: str, args: dict) -> dict:
        fn = getattr(self, f"t_{name}", None)
        if fn is None or name not in SCHEMAS:
            return {"ok": False, "error": f"unknown tool '{name}'"}
        args = {k: v for k, v in (args or {}).items() if v is not None} if isinstance(args, dict) else args
        err = validate_args(name, args)
        if err:
            return {"ok": False, "error": f"invalid arguments: {err}"}
        if name in MUTATING and name not in ("log_complaint", "request_human") and (c := self._closed()):
            return c
        res = fn(**args)
        self.s.log("tool", name=name, args=args, ok=res.get("ok"))
        return res

    # ------------------------------------------------------------ journey
    def t_set_intent(self, intent: str) -> dict:
        before = self._snap()
        self.s.intent = intent
        return self._result(before, intent=intent)

    def t_set_service_type(self, service_type: str) -> dict:
        before = self._snap()
        s, cleared, suggestion = self.s, [], None
        if service_type == "pickup":
            if s.zone_id:
                suggestion = self.cat.zones[s.zone_id]["branch_id"]
                cleared += ["delivery_area", "address_note", "delivery_fee"]
            s.zone_id, s.address_note = None, ""
        else:
            if s.pickup_branch_id:
                cleared.append("pickup_branch")
            s.pickup_branch_id = None
        s.service_type = service_type
        s.intent = s.intent or "order"
        out = self._result(before, service_type=service_type, cleared=cleared or None)
        if suggestion:
            b = self.cat.branches[suggestion]
            out["suggested_branch"] = {"id": b["id"], "name": b["name_ar"], "why": "nearest to the area the caller gave"}
        return out

    def _served_areas(self) -> dict:
        by_city: dict[str, list[str]] = {}
        for z in self.cat.zones.values():
            by_city.setdefault(z["city"], []).append(z["name_ar"])
        return by_city

    def t_set_delivery_location(self, area: str, details: str = "") -> dict:
        if self.s.service_type == "pickup":
            return {"ok": False, "error": "service_type is pickup; call set_service_type('delivery') first if the caller now wants delivery"}
        zid = self.cat.resolve_zone(area)
        if zid is None:
            return {"ok": False, "error": "area_not_served", "area": area, "served_areas": self._served_areas()}
        before = self._snap()
        self.s.service_type, self.s.intent = "delivery", self.s.intent or "order"
        self.s.zone_id, self.s.address_note = zid, details.strip()
        z = self.cat.zones[zid]
        return self._result(before, zone={"id": zid, "name": z["name_ar"]}, address_note=self.s.address_note or None)

    def t_set_pickup_branch(self, branch: str) -> dict:
        if self.s.service_type == "delivery":
            return {"ok": False, "error": "service_type is delivery; call set_service_type('pickup') first"}
        bid = self.cat.resolve_branch(branch)
        if bid is None:
            return {"ok": False, "error": "unknown_branch",
                    "branches": [b["name_ar"] for b in self.cat.branches.values()]}
        before = self._snap()
        self.s.service_type, self.s.intent = "pickup", self.s.intent or "order"
        self.s.pickup_branch_id = bid
        return self._result(before, branch={"id": bid, "name": self.cat.branches[bid]["name_ar"]})

    # ------------------------------------------------------------ menu
    def t_search_menu(self, query: str, limit: int = 5) -> dict:
        b = derive(self.s, self.cat)["branch_id"]
        hits = self.cat.search(query, max(1, min(limit, 8)))
        return {"ok": True, "branch": b, "results": [
            {"item_id": it.id, "name": it.name_ar, "name_en": it.name_en, "category": it.category_ar,
             "base_price": it.base_price, "available_here": it.available[b] if b else None,
             "must_ask": {g.id: options_brief(g) for g in it.groups.values() if g.required and g.id in ASK_GROUPS} or None}
            for _, it in hits]}

    def t_get_item_details(self, item_id: str) -> dict:
        it = self.cat.items.get(item_id)
        if it is None:
            return {"ok": False, "error": f"unknown item_id '{item_id}'; use search_menu"}
        b = derive(self.s, self.cat)["branch_id"]
        return {"ok": True, "item_id": it.id, "name": it.name_ar, "name_en": it.name_en, "base_price": it.base_price,
                "available_here": it.available[b] if b else None,
                "available_branches": [self.cat.branches[x]["name_ar"] for x, ok in it.available.items() if ok],
                "option_groups": [{"group": g.id, "name": g.name_ar, "required": g.required, "min": g.min, "max": g.max,
                                   "must_ask": g.required and g.id in ASK_GROUPS, "options": options_brief(g)}
                                  for g in it.groups.values()]}

    # ------------------------------------------------------------ basket
    def _apply_defaults(self, item: Item, line: Line) -> dict:
        """Fill required non-ask groups with the first 0-price option; report ask-groups still missing."""
        ask = {}
        for gid, g in item.groups.items():
            if not g.required or line.selections.get(gid):
                continue
            if gid in ASK_GROUPS:
                ask[gid] = options_brief(g)
                continue
            default = next((o for o in g.options.values() if o.delta == 0), next(iter(g.options.values())))
            line.selections[gid] = [default.id]
            if gid not in line.defaulted:
                line.defaulted.append(gid)
        return ask

    def t_add_item(self, item_id: str, qty: int = 1, selections: Any = None, notes: str = "") -> dict:
        item = self.cat.items.get(item_id)
        if item is None:
            return {"ok": False, "error": f"unknown item_id '{item_id}'; use search_menu"}
        if not 1 <= qty <= 50:
            return {"ok": False, "error": "qty must be 1..50"}
        b = derive(self.s, self.cat)["branch_id"]
        if b and not item.available[b]:
            alts = [x["name"] for x in self.t_search_menu(item.category_ar)["results"] if x["available_here"]][:3]
            return {"ok": False, "error": "unavailable_at_branch", "item": item.name_ar,
                    "branch": self.cat.branches[b]["name_ar"], "alternatives": alts}
        sel, errors, leftovers = resolve_selections(item, selections)
        if errors:
            return {"ok": False, "error": "invalid_selections", "details": errors}
        if (unsaid := self._unconfirmed_choice(item, sel)):
            return unsaid
        before = self._snap()
        note = " ".join(x for x in [notes.strip(), *leftovers] if x)
        line = Line(self.s.next_line_id, item.id, qty, sel, note)
        ask = self._apply_defaults(item, line)
        self.s.next_line_id += 1
        self.s.lines.append(line)
        self.s.intent = self.s.intent or "order"
        out = self._result(before, line_id=line.line_id, item=item.name_ar, qty=qty,
                           defaulted={g: line.selections[g] for g in line.defaulted} or None,
                           kept_as_note=leftovers or None)
        if ask:
            out["ask_caller"] = ask
        return out

    def t_update_item(self, line_id: int, qty: int | None = None, selections: Any = None, notes: str | None = None) -> dict:
        line = self.s.line(line_id)
        if line is None:
            return {"ok": False, "error": f"no line {line_id}", "lines": [l.line_id for l in self.s.lines]}
        if qty == 0:
            return self.t_remove_item(line_id)
        if qty is not None and not 1 <= qty <= 50:
            return {"ok": False, "error": "qty must be 0..50"}
        item = self.cat.items[line.item_id]
        sel, errors, leftovers = resolve_selections(item, selections)
        if errors:
            return {"ok": False, "error": "invalid_selections", "details": errors}
        if (unsaid := self._unconfirmed_choice(item, sel)):
            return unsaid
        before = self._snap()
        if qty is not None:
            line.qty = qty
        for gid, ids in sel.items():
            line.selections[gid] = ids
            if gid in line.defaulted:
                line.defaulted.remove(gid)
        if notes is not None or leftovers:
            line.notes = " ".join(x for x in [(notes if notes is not None else line.notes).strip(), *leftovers] if x)
        ask = self._apply_defaults(item, line)
        out = self._result(before, line_id=line_id, item=item.name_ar, qty=line.qty)
        if ask:
            out["ask_caller"] = ask
        return out

    def t_remove_item(self, line_id: int) -> dict:
        line = self.s.line(line_id)
        if line is None:
            return {"ok": False, "error": f"no line {line_id}", "lines": [l.line_id for l in self.s.lines]}
        before = self._snap()
        self.s.lines.remove(line)
        return self._result(before, removed_line=line_id, item=self.cat.items[line.item_id].name_ar)

    # ------------------------------------------------------------ checkout
    def t_get_quote(self) -> dict:
        d = derive(self.s, self.cat)
        if d["blockers"]:
            return {"ok": False, "error": "cannot_quote_yet", "blockers": d["blockers"]}
        self.s.quoted_hash = d["hash"]
        self.s.log("quote", hash=d["hash"], total=d["total"])
        parts = []
        for l in d["lines"]:
            # Read back what the caller chose and anything that costs extra; silent 0-price defaults stay out.
            opts = "، ".join(o["ar"] for o in l["options"] if o["group"] not in l["defaulted"] or o["delta"])
            parts.append(f"{l['qty']} {l['name_ar']}" + (f" ({opts})" if opts else "") +
                         (f" - ملاحظة: {l['notes']}" if l["notes"] else "") + f" بـ {l['line_total']:g} ريال")
        where = (f"توصيل إلى {d['zone_ar']} من {d['branch_ar']}، رسوم التوصيل {d['delivery_fee']:g} ريال"
                 if self.s.service_type == "delivery" else f"استلام من {d['branch_ar']}")
        readback = f"طلبك: {'، و'.join(parts)}. {where}. المجموع {d['total']:g} ريال شامل الضريبة، والوقت المتوقع {d['eta_minutes']} دقيقة. أأكد الطلب؟"
        defaulted = [f"{l['name_ar']}: " + "، ".join(o["ar"] for o in l["options"] if o["group"] in l["defaulted"])
                     for l in d["lines"] if l["defaulted"]]
        out = {"ok": True, "quote_id": d["hash"], "readback_ar": readback, "subtotal": d["subtotal"],
               "delivery_fee": d["delivery_fee"], "total": d["total"], "eta_minutes": d["eta_minutes"],
               "defaults_applied": defaulted or None}
        offer = self._family_addon(d)
        if offer:
            out["addon_offer"] = offer
            self.s.offers_made.append("family_addon")  # recorded when made: it can never be offered twice
            self.s.log("offer", feature="family_addon", item_id=offer["item_id"])
        return out

    def _family_addon(self, d: dict) -> dict | None:
        f = self.config.get("features", {}).get("family_addon", {})
        if not f.get("enabled") or "family_addon" in self.s.offers_made or self.s.complaint or self.s.handoff:
            return None
        fo = f.get("family_option", {})
        is_family = any(l.item_id in f.get("family_item_ids", []) or fo.get("option") in l.selections.get(fo.get("group"), [])
                        for l in self.s.lines)
        in_basket = {l.item_id for l in self.s.lines}
        if not is_family:
            return None
        for c in f.get("candidates", []):
            item = self.cat.items[c["item_id"]]
            if c["item_id"] in in_basket or not item.available[d["branch_id"]]:
                continue
            sel, _, _ = resolve_selections(item, c.get("selections"))
            price = price_line(Line(0, item.id, c.get("qty", 1), sel), self.cat, d["branch_id"])["line_total"]
            return {"item_id": item.id, "name": item.name_ar, "selections": c.get("selections"), "qty": c.get("qty", 1),
                    "price": price, "say_ar": f"تحب تضيف {item.name_ar} للعائلة بـ {price:g} ريال؟"}
        return None

    def t_confirm_order(self, quote_id: str) -> dict:
        d = derive(self.s, self.cat)
        if self.s.complaint:
            return {"ok": False, "error": "complaint_open_no_order"}
        if quote_id != self.s.quoted_hash or quote_id != d["hash"]:
            return {"ok": False, "error": "quote_outdated",
                    "hint": "the order changed after the read-back (or the id is wrong): call get_quote and read it back again"}
        if d["blockers"]:
            return {"ok": False, "error": "cannot_confirm", "blockers": d["blockers"]}
        key = f"{self.s.session_id}:{d['hash']}"
        record = {"session_id": self.s.session_id, "created": round(time.time()), "service_type": self.s.service_type,
                  "branch_id": d["branch_id"], "zone_id": self.s.zone_id, "address_note": self.s.address_note,
                  "lines": d["lines"], "delivery_fee": d["delivery_fee"], "total": d["total"], "eta_minutes": d["eta_minutes"]}
        oid, created = self.store.create_order(key, record)
        self.s.confirmed_order_id = oid
        self.s.log("order_confirmed", order_id=oid, created=created)
        return {"ok": True, "order_id": oid, "duplicate": not created, "total": d["total"],
                "eta_minutes": d["eta_minutes"], "step": "done"}

    def t_log_complaint(self, summary: str, order_ref: str = "") -> dict:
        if self.s.complaint:
            return {"ok": True, "complaint_id": self.s.complaint["id"], "duplicate": True}
        cid = self.store.create_complaint({"session_id": self.s.session_id, "summary": summary,
                                           "order_ref": to_western_digits(order_ref), "created": round(time.time())})
        self.s.complaint = {"id": cid, "summary": summary}
        self.s.intent = "complaint"
        return {"ok": True, "complaint_id": cid, "step": "complaint", "no_order_created": not self.s.confirmed_order_id}

    def t_request_human(self, reason: str) -> dict:
        self.s.handoff = reason or "caller_request"
        return {"ok": True, "handoff": True, "step": "handoff", "no_order_created": not self.s.confirmed_order_id}


# ---------------------------------------------------------------- schemas (OpenAI tool format) + validation
_SEL = {"type": "array", "items": {"type": "string"},
        "description": "Caller's option words, e.g. ['large','meal','بدون حار']. To target a group write 'group=value' (e.g. 'size=كبير')."}
SCHEMAS: dict[str, dict] = {
    "set_intent": {"description": "Record why the caller is calling.",
                   "properties": {"intent": {"type": "string", "enum": ["order", "info", "complaint"]}}, "required": ["intent"]},
    "set_service_type": {"description": "Delivery or pickup. Switching clears the other mode's data.",
                         "properties": {"service_type": {"type": "string", "enum": ["delivery", "pickup"]}}, "required": ["service_type"]},
    "set_delivery_location": {"description": "Set delivery neighborhood (Arabic or English, any spelling) and optional address details.",
                              "properties": {"area": {"type": "string"}, "details": {"type": "string"}}, "required": ["area"]},
    "set_pickup_branch": {"description": "Set the pickup branch by name.",
                          "properties": {"branch": {"type": "string"}}, "required": ["branch"]},
    "search_menu": {"description": "Search the menu (Arabic/English/dialect). Returns item_id, price, availability at the current branch.",
                    "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["query"]},
    "get_item_details": {"description": "Option groups, prices and branch availability for one item.",
                         "properties": {"item_id": {"type": "string"}}, "required": ["item_id"]},
    "add_item": {"description": "Add an item to the basket. Use item_id from search_menu.",
                 "properties": {"item_id": {"type": "string"}, "qty": {"type": "integer"}, "selections": _SEL,
                                "notes": {"type": "string"}}, "required": ["item_id"]},
    "update_item": {"description": "Change a basket line: qty (0 removes), selections (replaces those groups), notes.",
                    "properties": {"line_id": {"type": "integer"}, "qty": {"type": "integer"}, "selections": _SEL,
                                   "notes": {"type": "string"}}, "required": ["line_id"]},
    "remove_item": {"description": "Remove a basket line.", "properties": {"line_id": {"type": "integer"}}, "required": ["line_id"]},
    "get_quote": {"description": "Price the order and get the read-back text and quote_id. Call before asking for confirmation.",
                  "properties": {}, "required": []},
    "confirm_order": {"description": "Place the order after the caller clearly confirms the latest read-back.",
                      "properties": {"quote_id": {"type": "string"}}, "required": ["quote_id"]},
    "log_complaint": {"description": "Log a complaint (no order is created).",
                      "properties": {"summary": {"type": "string"}, "order_ref": {"type": "string"}}, "required": ["summary"]},
    "request_human": {"description": "Transfer the call to a human agent.",
                      "properties": {"reason": {"type": "string"}}, "required": ["reason"]},
}

_PY = {"string": str, "integer": int, "object": dict, "array": list}


def validate_args(name: str, args: Any) -> str | None:
    schema = SCHEMAS[name]
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    props = schema["properties"]
    for r in schema["required"]:
        if r not in args:
            return f"missing required '{r}'"
    for k, v in args.items():
        if k not in props:
            return f"unexpected argument '{k}'"
        p = props[k]
        types = ["array", "object"] if p is _SEL else [p["type"]]
        if v is None and k not in schema["required"]:
            continue
        if not any(isinstance(v, _PY[t]) and not (t == "integer" and isinstance(v, bool)) for t in types):
            return f"'{k}' must be {' or '.join(types)}"
        if "enum" in p and v not in p["enum"]:
            return f"'{k}' must be one of {p['enum']}"
    return None


def openai_tools() -> list[dict]:
    return [{"type": "function", "function": {"name": n, "description": s["description"],
             "parameters": {"type": "object", "properties": s["properties"], "required": s["required"]}}}
            for n, s in SCHEMAS.items()]
