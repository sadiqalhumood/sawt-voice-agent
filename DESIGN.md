# Design

## Architecture in one paragraph

A **hybrid**: one LLM agent inside a deterministic shell. A pure state machine and 13 tools own every fact
(menu, options, availability, branch, fee, ETA, prices, totals, order IDs). The LLM does three things only:
understand the caller, choose tool calls, and phrase a short Saudi Arabic reply.

```
audio ─► STT ─► normalize digits ─► Agent.turn() ─────────────────────────────► speakable() ─► TTS ─► audio
                                     │  system prompt (rules, no menu)
                                     │  STATE block (step + guidance + compact order)   ◄── derive(state)
                                     │  last 10 user/assistant texts
                                     └► LLM ⇄ tools (≤5 rounds) ─► OrderState mutations
```

| File | Role |
|---|---|
| `sawt/state.py` | `OrderState` (caller facts only), `snapshot_hash`, `derive()`, `current_step()`, the STATE block |
| `sawt/tools.py` | the 13 tools, option resolution, JSON-schema validation |
| `sawt/agent.py` | the turn loop: retries, fallback, duplicate suppression, history trimming |
| `sawt/data.py` | menu CSV, branches, zones, Arabic search |
| `sawt/arabic.py` | normalization, dialect aliases, spoken numbers |
| `sawt/speech.py` | STT/TTS adapters and the voice loop |

## Journey and states

`current_step(state)` is a pure function evaluated top to bottom, so the caller can enter information in any order
and the step always reflects what is still missing.

```mermaid
stateDiagram-v2
    [*] --> greeting
    greeting --> service: intent known / items mentioned
    greeting --> info: question only
    info --> service
    service --> location: delivery
    service --> branch: pickup
    location --> ordering: area resolved → branch, fee, ETA derived
    branch --> ordering
    ordering --> fix_items: a line needs a size or is unavailable at the branch
    fix_items --> ordering: update_item / remove_item
    ordering --> await_confirmation: get_quote (quote_id = snapshot hash)
    await_confirmation --> review: any change after the read-back
    review --> await_confirmation: get_quote again
    await_confirmation --> done: confirm_order(quote_id) with a matching hash
    location --> location: area changed (branch/fee/ETA re-derived, lines re-checked)
    note right of done: complaint and handoff are reachable from every state and end ordering
```

Order of the checks: handoff → complaint → done → service missing → location/branch missing → basket empty →
line issues (`fix_items`) → valid quote (`await_confirmation`) → stale quote (`review`) → `ordering`.

## Architecture questions

**One agent, many agents, state machine, graph or hybrid?** Hybrid. One LLM agent; journey control is a
deterministic state machine computed from state. Several agents would add hand-off points where context gets lost,
and the journey is small enough for one agent with a clear STATE block.

**What controls movement between steps?** Nothing moves the step directly. Tools change caller facts, and
`current_step()` recomputes the step from them. The LLM receives the step plus one line of guidance each round. It
cannot skip ahead: `get_quote` refuses while there are blockers, and `confirm_order` refuses unless the quote matches.

**What data moves between steps, and what stays behind?** Only `OrderState` persists: intent, service type, zone,
address note, pickup branch, lines `{line_id, item_id, qty, selections, notes, defaulted}`, quoted hash,
order ID, handoff, complaint and an event log. Tool results and LLM chatter stay in the turn that produced them.
Chat history keeps the last 10 user/assistant texts, with no tool traffic.

**How is stale data prevented after the caller changes an earlier answer?** Derived values are never stored.
Branch, fee, ETA, unit prices, totals, availability issues and the step are recomputed by `derive()` on every use,
so changing the area from النرجس to العليا instantly changes branch, fee and ETA, and flags lines unavailable at the
new branch (they are flagged, never silently deleted). Switching delivery→pickup clears the zone and address, and
pickup→delivery clears the branch. Every journey and basket mutation returns a `changes` diff (branch/fee/eta/total/lines_flagged)
so the model can tell the caller what changed.

**How are duplicate tool calls and duplicate orders prevented?**
- Within one user turn, an identical mutating call (same name and arguments) is not executed again. The model gets
  the previous result marked `duplicate_call_ignored`.
- `get_quote` stores `quoted_hash = snapshot_hash(service, zone, branch, address, lines)`. `confirm_order(quote_id)`
  succeeds only if `quote_id == quoted_hash == current hash`, so the caller confirmed exactly what was read back, and
  any later change forces a new read-back.
- Order creation is idempotent on `session_id:hash`: a retry returns the same 6-digit order ID and writes nothing
  (`test_duplicate_confirm_returns_same_id_and_one_order`). After confirmation, edits are refused.

## Context and reliability

**How is the 100+ item menu kept out of the prompt?** The menu is never in the prompt. The model reaches it only
through `search_menu` (top 5 matches with price and availability at the current branch) and `get_item_details`
(option groups for one item). Search normalizes Arabic (diacritics, أإآ→ا, ى→ي, ة→ه, Arabic-Indic digits),
maps Saudi spellings (برقر→برجر, ببسي→غازي, مويه→مياه, شاورمه→شاورما) and matches English names. A test checks
that no menu item name appears in the prompt and that the prompt stays under 6,000 characters.

**How are history and context size managed?** Each LLM call gets: the system prompt (rules only), a fresh STATE
block, the last 10 user/assistant texts, the current user text, and this turn's tool calls and results. The STATE
block is the source of truth, so dropping old turns loses no order data. The prompt size is roughly constant per
call; it does not grow with the length of the call.

**What happens when a model returns invalid output or times out?**
- Tool-call arguments that are not valid JSON, fail schema validation, or name an unknown tool are not executed.
  The error goes back to the model as the tool result so it can correct itself.
- Domain errors (unknown option, too many choices, unavailable item, unknown area) come back with the valid choices.
- Each LLM call has a 20 s timeout and 1 retry. If both fail, the turn is rolled back to its checkpoint and the
  caller hears a fixed Arabic line ("المعذرة، ما وضح الصوت عندي. ممكن تعيدها لو سمحت؟"). State is unchanged.
- An empty model reply with no tool calls counts as invalid output (retry, then fallback).
- **Number guard**: every number in a reply must appear in the STATE block, this turn's tool results or the caller's
  words. Otherwise the model gets one correction round, and if it still invents a number the reply is replaced with a
  neutral line ("تمام. تبي تضيف شي ثاني ولا أقرأ لك الطلب؟"). This was added after a local 3B model invented
  prices.
- **Confirmation guard**: a reply that says the order is confirmed ("تم تأكيد…", "رقم الطلب 123…") while no order
  exists gets the same correction round, then the neutral line. Added after qwen2.5:3b said "أؤكد الطلب" without
  calling `confirm_order`.
- **Must-ask guard**: `add_item`/`update_item` accept a size/portion/meal option only if the caller's last two
  utterances contain it (name, English name or a spoken alias). Otherwise the tool returns
  `choice_not_said_by_caller` and the model has to ask. Added after Gemini picked "ساندويتش فقط" for a caller who
  never chose.
- **Search cap**: more than 4 `search_menu` calls in one turn returns `too_many_searches` ("ask the caller"). Added
  after a mis-heard "large meal" sent Gemini into a 10-search loop.
- Provider data on tool calls (Gemini 3 `thought_signature` in `extra_content`) is echoed back verbatim. Without it,
  Gemini rejects every follow-up request with HTTP 400.
- After 5 tool rounds the model is called once without tools, which forces a spoken reply.
- An empty transcript never reaches the LLM.

**Deterministic vs LLM decisions**

| Deterministic (code) | LLM |
|---|---|
| step, branch from zone, fee, ETA, availability | what the caller means (intent, corrections, short answers) |
| option resolution (لارج/large/كبير, ميل/وجبة, بدون حار), min/max rules, defaults | which tool to call, and with which item_id or line_id |
| prices, totals, read-back text (caller-chosen and paid options only; silent defaults omitted), quote hash | phrasing the Arabic reply |
| order creation and idempotency, complaint/handoff gating | when to ask a clarifying question |
| spoken numbers (125 → مية وخمسة وعشرين), digit-by-digit IDs | |
| number and confirmation guards on replies, must-ask guard, search cap, offer-once for the add-on (`offers_made`) | |

## Measured with a real LLM (Gemini `gemini-3.8-flash`, `reasoning_effort=low`)

- `scripts/live_eval.py`: **8/8 scenarios pass** (5 required situations + complaint + code-switching + Arabic
  digits), 0 fallbacks, 1 guard correction. Results in `evals/live_gemini/`.
- LLM + tools time per text turn: median 4.6 s, p90 9.1 s, max 13.8 s (sequential tool rounds).
- Voice run before the TTS switch (`samples/demo`, local Whisper + Majed on an M1): STT ≈1.6 s, LLM 3.7–19.5 s (mean 7.6 s), TTS ≈1.4 s, total
  median 8.9 s per turn. Correct for a demo, too slow for a phone call. Streaming and fewer tool rounds are the fix.
- TTS is now Gemini `gemini-3.1-flash-tts-preview` (voice Charon, Saudi style prompt, `say` fallback): about 4.5–11 s per
  reply, non-streaming, vs ≈1.4 s for Majed. Much better voice, but adds ~5 s per turn until streamed.

## What I'd improve before real customers

1. **Real-call evaluation**: a few hundred recorded Saudi calls (8 kHz phone audio, noise, code-switching), scored
   on transcript WER, tool-call accuracy and order correctness. Current tests use typed text and one synthetic voice.
2. **Latency**: 4–10 s per turn with Gemini comes from sequential tool rounds. Fold search + details + add into fewer
   calls, stream the first sentence to TTS, and cache item lookups.
3. **Streaming and barge-in**: streaming STT/TTS with voice activity detection so the caller can interrupt. Today
   each turn is a complete file.
4. **Number understanding**: deterministic parsing of spoken quantities (ثنتين، ثلاث حبات) before the LLM, plus
   confirmation for large quantities.
5. **Persistence and concurrency**: SQLite or Postgres instead of a JSON file, plus a real POS integration.
6. **Safety**: PII handling for addresses, rate limits, and an operator dashboard for handoffs and complaints.
