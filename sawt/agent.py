"""Agent loop: the LLM interprets the caller and picks tools; tools and derived state own every fact."""
from __future__ import annotations

import copy
import json
import re
import uuid
from dataclasses import dataclass, field

from .arabic import normalize_transcript, to_western_digits
from .data import Catalog
from .llm import LLMConfigError, LLMError
from .orders import OrderStore
from .state import OrderState, current_step, derive, summary
from .tools import MUTATING, Tools, load_config, openai_tools

RESTAURANT = "مطعم سفرة"
GREETING = f"هلا والله، معك {RESTAURANT}. تبي توصيل ولا استلام من الفرع؟"
FALLBACK = "المعذرة، ما وضح الصوت عندي. ممكن تعيدها لو سمحت؟"
MAX_SEARCHES_PER_TURN = 4
SAFE_REPLY = "تمام. تبي تضيف شي ثاني ولا أقرأ لك الطلب؟"
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


_CONFIRM_CLAIM = re.compile(r"تم\s*تأكيد|أكدت\s*(?:لك\s*)?الطلب|أؤكد\s*(?:لك\s*)?الطلب|طلبك\s*(?:تم\s*)?تأكد|رقم\s*(?:ال)?طلب(?:ك)?\s*(?:هو\s*)?\d")


def claims_confirmation(reply: str) -> bool:
    """The reply tells the caller the order is placed (only allowed after confirm_order succeeded)."""
    return bool(_CONFIRM_CLAIM.search(to_western_digits(reply)))


def unsupported_numbers(reply: str, evidence: str) -> list[str]:
    """Numbers the model said that appear nowhere in the state block, tool results or caller text (likely invented)."""
    known = {float(n) for n in _NUMBER.findall(to_western_digits(evidence))}
    return [n for n in _NUMBER.findall(to_western_digits(reply)) if float(n) not in known]

SYSTEM_PROMPT = f"""You are the phone ordering agent of {RESTAURANT} (branches in Riyadh and Jeddah).
Reply ONLY in natural Saudi Arabic, 1-2 short spoken sentences, plain text (no markdown, asterisks, lists or emojis).

Rules:
- Facts (items, prices, options, availability, branch, fee, ETA, totals, order IDs) come ONLY from tool results or the STATE block. Never invent or compute them yourself.
- The STATE block is the source of truth. Follow its step and guidance, but the caller may give information in any order: record everything they say with tools immediately.
- Find items with search_menu (one search per item), then add_item with the item_id. Make independent calls in the same round.
- search_menu results show must_ask choices (size/portion/meal). Never pick a must_ask option for the caller: if they did not say it, add the item and ask (add_item returns ask_caller).
- Transcripts come from speech recognition and may contain mis-heard words. If part of a request is unclear, record what is clear and ask about the rest; do not browse the menu to guess. Pass the caller's option words in selections (e.g. ["large","meal","بدون حار"]).
- Corrections change the existing line (update_item / remove_item with its line_id); never add a duplicate line for a correction.
- If a line is flagged unavailable, tell the caller and ask whether to remove or replace it. Never remove items without the caller's consent.
- When the caller is done ordering, call get_quote and read back its readback_ar. Mention defaults_applied only if the caller asks about options.
- Call confirm_order only after a clear yes to the latest read-back, with that quote_id. Any change after the read-back needs a new get_quote and read-back.
- Complaint -> log_complaint. Caller asks for a human/employee -> request_human. Both end the ordering.
- If a tool returns ok=false, fix the call or ask the caller; never mention internal errors or tool names.
- Write prices as digits followed by ريال; the voice layer pronounces them.
- Never say the order is confirmed or give an order number unless confirm_order returned ok=true in this conversation."""


@dataclass
class TurnResult:
    reply: str
    tool_calls: list[dict] = field(default_factory=list)  # {"name", "args", "result"}
    step: str = ""
    fallback: bool = False


class Agent:
    def __init__(self, llm, catalog: Catalog, store: OrderStore, session_id: str | None = None,
                 max_rounds: int = 5, timeout: float = 20.0, retries: int = 1, history_messages: int = 10,
                 config: dict | None = None):
        self.llm, self.catalog, self.store = llm, catalog, store
        self.state = OrderState(session_id or uuid.uuid4().hex[:8])
        self.config = config or load_config()
        self.tools = Tools(self.state, catalog, store, self.config)
        self.system_prompt = SYSTEM_PROMPT + ("\n- " + self.config["prompt_addendum"] if self.config.get("prompt_addendum") else "")
        self.max_rounds, self.timeout, self.retries, self.history_messages = max_rounds, timeout, retries, history_messages
        self.history: list[dict] = []  # user/assistant texts only; the state block carries the facts
        self.tool_specs = openai_tools()

    def greet(self) -> str:
        self.history.append({"role": "assistant", "content": GREETING})
        return GREETING

    def state_block(self) -> str:
        d = derive(self.state, self.catalog)
        return "STATE " + json.dumps(summary(self.state, d, current_step(self.state, d)), ensure_ascii=False)

    def _llm(self, messages: list[dict], tools: list[dict] | None) -> dict:
        last: Exception | None = None
        for _ in range(1 + self.retries):
            try:
                resp = self.llm.complete(messages, tools, self.timeout)
                if not isinstance(resp, dict) or "tool_calls" not in resp:
                    raise LLMError("malformed response")
                if not resp["tool_calls"] and not (resp.get("content") or "").strip():
                    raise LLMError("empty reply")  # invalid output: retry, then fall back
                return resp
            except LLMConfigError:
                raise
            except Exception as e:  # timeouts, HTTP errors, malformed output: retry once
                last = e
        raise LLMError(str(last))

    def _rebind(self, state: OrderState) -> None:
        self.state = state
        self.tools.s = state

    def turn(self, user_text: str) -> TurnResult:
        user_text = normalize_transcript(user_text)
        if not user_text:
            return TurnResult(FALLBACK, step=self.step(), fallback=True)
        checkpoint = copy.deepcopy(self.state)  # a failed turn changes nothing
        recent = [m["content"] for m in self.history if m["role"] == "user"][-1:]
        self.tools.caller_text = " ".join(recent + [user_text])  # evidence for must-ask choices
        user_msg = {"role": "user", "content": user_text}
        scratch: list[dict] = []
        seen: dict[str, dict] = {}
        made: list[dict] = []
        reply = None
        try:
            for rnd in range(self.max_rounds + 1):
                last_round = rnd == self.max_rounds
                messages = ([{"role": "system", "content": self.system_prompt}, {"role": "system", "content": self.state_block()}]
                            + self.history[-self.history_messages:] + [user_msg]
                            + [{k: v for k, v in m.items() if k != "guard"} for m in scratch])
                resp = self._llm(messages, None if last_round else self.tool_specs)
                if not resp["tool_calls"] or last_round:
                    reply = (resp.get("content") or "").strip()
                    evidence = " ".join([self.state_block(), user_text]
                                        + [m["content"] for m in self.history if m["role"] == "user"]
                                        + [m["content"] for m in scratch if m["role"] == "tool"])
                    bad = unsupported_numbers(reply, evidence)
                    if not self.state.confirmed_order_id and claims_confirmation(reply):
                        bad = bad + ["<confirmation claimed but no order exists>"]
                    if bad and not last_round and not any(m.get("guard") for m in scratch):
                        self.state.log("number_guard", numbers=bad)
                        scratch += [{"role": "assistant", "content": reply},
                                    {"role": "user", "guard": True, "content": f"[system check] Your reply contains unsupported facts {bad}: numbers "
                                     "must come from the STATE block or tool results, and the order is confirmed only after confirm_order "
                                     "returns ok. Call the right tool, or reply without those facts."}]
                        continue
                    if bad:
                        self.state.log("number_guard_replaced", numbers=bad)
                        reply = SAFE_REPLY
                    break
                scratch.append({"role": "assistant", "content": resp.get("content") or None, "tool_calls": [
                    {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]},
                     **({"extra_content": tc["extra_content"]} if tc.get("extra_content") else {})}
                    for tc in resp["tool_calls"]]})
                for tc in resp["tool_calls"]:
                    result, args = self._run_tool(tc, seen)
                    made.append({"name": tc["name"], "args": args, "result": result})
                    scratch.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result, ensure_ascii=False)})
        except LLMError as e:
            self._rebind(checkpoint)
            self.state.log("llm_fallback", error=str(e)[:200])
            return TurnResult(FALLBACK, made, self.step(), fallback=True)
        reply = reply or FALLBACK
        self.history += [user_msg, {"role": "assistant", "content": reply}]
        self.history = self.history[-self.history_messages:]
        return TurnResult(reply, made, self.step())

    def _run_tool(self, tc: dict, seen: dict[str, dict]) -> tuple[dict, dict | str]:
        try:
            args = json.loads(tc["arguments"] or "{}")
        except (json.JSONDecodeError, TypeError) as e:
            return {"ok": False, "error": f"arguments are not valid JSON: {e}"}, tc["arguments"]
        key = tc["name"] + json.dumps(args, sort_keys=True, ensure_ascii=False)
        if tc["name"] == "search_menu":
            seen["#searches"] = seen.get("#searches", 0) + 1
            if seen["#searches"] > MAX_SEARCHES_PER_TURN:
                return {"ok": False, "error": "too_many_searches",
                        "hint": "stop searching; add what is clear and ask the caller to repeat the unclear part"}, args
        if tc["name"] in MUTATING and key in seen:
            return {"ok": True, "duplicate_call_ignored": True, "previous_result": seen[key]}, args
        result = self.tools.call(tc["name"], args)
        if tc["name"] in MUTATING:
            seen[key] = result
        return result, args

    def step(self) -> str:
        return current_step(self.state, derive(self.state, self.catalog))
