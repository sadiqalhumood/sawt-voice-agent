"""Agent loop reliability with a FakeLLM: bad JSON, unknown tools, timeouts, duplicates, round limits, context."""
import json

from sawt.agent import FALLBACK, Agent
from sawt.llm import FakeLLM, LLMError, call, say


def make(catalog, store, script, **kw):
    return Agent(FakeLLM(script), catalog, store, session_id="s1", **kw)


def test_invalid_json_and_unknown_tool_go_back_to_model(catalog, store):
    a = make(catalog, store, [
        call(("add_item", '{"item_id": "rice_01", "qty": '), ("teleport", {"to": "mars"})),
        call(("add_item", {"item_id": "rice_01", "qty": 1, "selections": ["single"]})),
        say("تم"),
    ])
    res = a.turn("أبي كبسة دجاج فردي")
    errors = [tc["result"].get("error", "") for tc in res.tool_calls]
    assert "not valid JSON" in errors[0] and "unknown tool" in errors[1]
    assert res.reply == "تم" and len(a.state.lines) == 1
    # the model saw both errors as tool results
    tool_msgs = [m for m in a.llm.calls[1] if m["role"] == "tool"]
    assert len(tool_msgs) == 2 and all(json.loads(m["content"])["ok"] is False for m in tool_msgs)


def test_schema_violation_returned_as_tool_error(catalog, store):
    a = make(catalog, store, [call(("set_service_type", {"service_type": "drone"})), say("توصيل ولا استلام؟")])
    res = a.turn("أبي بالدرون")
    assert "must be one of" in res.tool_calls[0]["result"]["error"] and a.state.service_type is None


def test_timeout_twice_falls_back_and_changes_nothing(catalog, store):
    a = make(catalog, store, [
        call(("set_pickup_branch", {"branch": "النرجس"})),   # round 1 mutates...
        TimeoutError("20s"), TimeoutError("20s"),           # ...then round 2 times out twice
    ])
    res = a.turn("استلام من النرجس")
    assert res.fallback and res.reply == FALLBACK
    assert a.state.pickup_branch_id is None and a.state.service_type is None  # turn rolled back
    assert a.history == []


def test_timeout_once_then_retry_succeeds(catalog, store):
    a = make(catalog, store, [LLMError("503"), say("هلا! توصيل ولا استلام؟")])
    assert a.turn("السلام عليكم").reply == "هلا! توصيل ولا استلام؟"


def test_duplicate_mutating_call_in_one_turn_is_ignored(catalog, store):
    add = ("add_item", {"item_id": "beverages_01", "qty": 1, "selections": ["small"]})
    a = make(catalog, store, [call(add, add), call(add), say("تم")])
    res = a.turn("مويه صغيرة")
    assert len(a.state.lines) == 1
    assert [bool(tc["result"].get("duplicate_call_ignored")) for tc in res.tool_calls] == [False, True, True]
    # a new user turn may legitimately add the same thing again
    a.llm.script = [call(add), say("زدت وحدة")]
    a.turn("وحدة ثانية بعد")
    assert len(a.state.lines) == 2


def test_max_five_tool_rounds_then_forced_reply(catalog, store):
    loop = [call(("search_menu", {"query": f"q{i}"})) for i in range(5)]
    a = make(catalog, store, loop + [say("وش تحب تطلب؟")])
    res = a.turn("وش عندكم")
    assert len(res.tool_calls) == 5 and res.reply == "وش تحب تطلب؟"
    assert a.llm.calls[-1] is not None and len(a.llm.calls) == 6


def test_history_is_trimmed_and_menu_never_in_prompt(catalog, store):
    a = make(catalog, store, [say(f"رد {i}") for i in range(12)])
    for i in range(12):
        a.turn(f"كلام {i}")
    assert len(a.history) == 10
    prompt = json.dumps(a.llm.calls[-1], ensure_ascii=False)
    assert "كنافة" not in prompt and "STATE" in prompt
    assert len(prompt) < 6000


def test_empty_transcript_does_not_call_llm(catalog, store):
    a = make(catalog, store, [])
    assert a.turn("   ").fallback and a.llm.calls == []


def test_scripted_demo_completes_one_order(tmp_path):
    import subprocess
    import sys
    r = subprocess.run([sys.executable, "scripts/demo_scripted.py", "--orders", str(tmp_path / "o.json")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    orders = json.loads((tmp_path / "o.json").read_text())["orders"]
    (order,) = orders.values()
    assert order["total"] == 2 * (18 + 12) + 5 + 9 and order["branch_id"] == "ruh_olaya"
    assert "dup-ignored" in r.stdout


def test_invented_price_is_caught_and_corrected(catalog, store):
    a = make(catalog, store, [say("الكبسة بـ 7 ريال"), say("الكبسة موجودة، تبي حجم عادي ولا كبير؟")])
    res = a.turn("بكم الكبسة؟")
    assert res.reply.startswith("الكبسة موجودة")
    assert "[system check]" in a.llm.calls[1][-1]["content"]


def test_invented_price_twice_is_replaced_with_safe_reply(catalog, store):
    from sawt.agent import SAFE_REPLY
    a = make(catalog, store, [say("بـ 7 ريال"), say("قلت لك 7 ريال")])
    assert a.turn("بكم الكبسة؟").reply == SAFE_REPLY


def test_numbers_from_tools_are_allowed(catalog, store):
    a = make(catalog, store, [call(("set_delivery_location", {"area": "حطين"})), say("رسوم التوصيل 12 ريال، والوقت 40 دقيقة")])
    assert a.turn("وصلوه حطين").reply.startswith("رسوم التوصيل 12")


def test_confirmation_claim_without_order_is_blocked(catalog, store):
    from sawt.agent import SAFE_REPLY
    a = make(catalog, store, [say("تم تأكيد طلبك، بالعافية"), say("أبشر، أكدت لك الطلب")])
    assert a.turn("أكد").reply == SAFE_REPLY and a.state.confirmed_order_id is None


def test_provider_extra_content_is_echoed_back(catalog, store):
    """Gemini 3 rejects follow-up calls unless each tool call's thought_signature is sent back."""
    resp = call(("search_menu", {"query": "كبسة"}))
    resp["tool_calls"][0]["extra_content"] = {"google": {"thought_signature": "sig123"}}
    a = make(catalog, store, [resp, say("عندنا كبسة دجاج")])
    a.turn("عندكم كبسة؟")
    echoed = [m for m in a.llm.calls[1] if m.get("tool_calls")][0]["tool_calls"][0]
    assert echoed["extra_content"]["google"]["thought_signature"] == "sig123"


def test_search_loop_is_capped_per_turn(catalog, store):
    a = make(catalog, store, [call(*[("search_menu", {"query": q}) for q in ["a", "b", "c", "d", "e"]]), say("وش قصدك؟")])
    res = a.turn("أبي اللرد ضميل")
    assert res.tool_calls[-1]["result"]["error"] == "too_many_searches"
    assert all(tc["result"]["ok"] for tc in res.tool_calls[:4])


def test_model_cannot_pick_must_ask_option_the_caller_never_said(catalog, store):
    pick = ("add_item", {"item_id": "sandwiches_07", "qty": 2, "selections": ["sandwich"]})
    a = make(catalog, store, [call(pick), say("تبيها ساندويتش ولا وجبة؟")])
    res = a.turn("بس كذا")
    assert res.tool_calls[0]["result"]["error"] == "choice_not_said_by_caller" and a.state.lines == []
    a.llm.script = [call(("add_item", {"item_id": "sandwiches_07", "qty": 2, "selections": ["وجبة"]})), say("تم")]
    a.turn("ثنتين شاورما وجبة")
    assert a.state.lines[0].selections["meal"] == ["meal"]
    a.llm.script = [call(("add_item", {"item_id": "rice_01", "selections": ["single"]})), say("تم")]
    a.turn("وكبسة دجاج عادي")  # 'عادي' -> the item's basic size (single)
    assert a.state.lines[1].selections["portion"] == ["single"]
