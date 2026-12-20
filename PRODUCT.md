# Product: shipping agent changes safely

**Request**: "If a caller orders a family meal, offer one relevant add-on before checkout. Do not repeat the offer
after they decline."

**Principle**: a behavior change is a new **agent version**, not a prompt edit. It is tested against conversations
that already work, rolled out gradually, watched, and can be undone in one click.

## 1. Workflow, request to production

```mermaid
flowchart LR
    A[Ops request<br/>family add-on] --> B[Draft version v2<br/>config + flag + prompt addendum]
    B --> C[Add test conversations<br/>expected outcomes]
    C --> D[Replay suite<br/>v1 vs v2 diff]
    D -->|any regression| B
    D -->|all pass| E[Review & approve<br/>ops + eng]
    E --> F[Shadow<br/>v2 runs silently on live calls]
    F --> G[Canary 5% → 25% → 100%<br/>guardrail metrics]
    G -->|guardrail breached| R[One-click rollback<br/>pointer back to v1]
    G --> H[Done: v2 is baseline]
```

1. **Request**: ops writes the rule in plain language plus acceptance examples: "family meal → offer once", "declined
   → never again", "no family meal → no offer".
2. **Draft a version**: copy the current config to `agent.v2.json` and change only what the rule needs. Logic that
   must hold always goes in code behind a flag; wording goes in a prompt addendum. Here the "never repeat" guarantee
   is code: `get_quote` makes the offer and records it in `offers_made`, so a second offer is impossible whatever the
   model says. The prompt addendum only tells the model how to say it.
3. **Tests**: add conversations with expected outcomes, both positive and guard cases.
4. **Replay and diff** against the current version on all existing conversations. Any regression blocks the
   release.
5. **Approve**: the reviewer sees the diff report and listens to sample audio of new replies.
6. **Shadow**: v2 runs on live transcripts in parallel and its decisions are logged, never spoken.
7. **Canary**: 5% → 25% → 100% of calls, each stage gated on guardrail metrics.
8. **Rollback**: production points at a version ID. Rollback moves the pointer back, and calls in progress keep the
   version they started with.

## 2. What is versioned, and how tests are managed

| Artifact | Where (in this repo) | Versioned how |
|---|---|---|
| Agent config: feature flags, prompt addendum, model name | `configs/agent.v1.json`, `configs/agent.v2.json` | Immutable file per version; production points at one ID (`SAWT_CONFIG`) |
| System prompt and tool schemas | `sawt/agent.py`, `sawt/tools.py` | Git; hash recorded per version |
| Test conversations with expected outcomes | `evals/cases.json` (tool level), `tests/test_journeys.py` | Git; every incident becomes a new case |
| Results per run | `scripts/compare_configs.py` output | Stored per version pair |

A **test conversation** is a list of caller turns or tool calls plus **expected outcomes**, not expected wording:
final step, total, order created or not, number of offers, offered item. Wording is judged separately: an LLM judge
plus human spot checks for Arabic naturalness. That keeps tests stable when phrasing changes.

Two suites:
- **Deterministic (tool/state level)**: runs in seconds on every change. Built here: `scripts/compare_configs.py`.
- **Conversational (LLM level)**: recorded or synthetic Saudi calls replayed through the full agent with a real
  model, about 3 runs per case because the model is probabilistic. A case passes only if it passes in all 3 runs.
  The report shows pass rates, not single pass/fail.

## 3. Showing what improved and what regressed

Actual output today (`python scripts/compare_configs.py configs/agent.v1.json configs/agent.v2.json`):

```
case                                     v1    v2    verdict
J1-delivery-to-pickup                    pass  pass  same
J2-location-change-flags-item            pass  pass  same
J3-change-after-total                    pass  pass  same
J5-human-mid-order                       pass  pass  same
F1-family-meal-gets-one-offer            FAIL  pass  IMPROVED
F2-declined-offer-not-repeated           FAIL  pass  IMPROVED
F3-offer-respects-branch-availability    FAIL  pass  IMPROVED
F4-no-offer-without-family-meal          pass  pass  same

v2: 8/8 pass, 0 regressed -> PROMOTE
```

The product version of this report is the wireframe below. All numbers in it (212 conversations, 98.9%, 2.1 s,
judge scores, etc.) are **illustrative mock-up values**, not measured results:

```
┌─ Release: agent v2 "family add-on"  vs  v1 (prod) ───────────────────────────── [Approve] [Reject] ─┐
│ Suite: 212 conversations × 3 runs        IMPROVED 18   REGRESSED 1   SAME 193                       │
│ Guardrails: order accuracy 98.9% (v1 99.0%)  avg turns +0.4  p95 latency 2.1s (v1 2.0s)  ✓          │
├──────────────────────────────────────────────────────────────────────────────────────────────────────┤
│ ▼ REGRESSED (1)                                                                                      │
│   J7 "pickup + family meal + complaint"   v1 3/3 → v2 1/3   offer made after complaint ⚠             │
│      turn 5  caller: "عندي شكوى"   v1 → log_complaint ✓   v2 → get_quote ✗        [▶ audio] [diff]   │
│ ▼ IMPROVED (18)   F1 family meal gets one offer 0/3 → 3/3 …                                          │
│ ▼ Arabic quality  judge score 4.5 → 4.4   12 new replies need listening        [▶ listen queue]      │
└──────────────────────────────────────────────────────────────────────────────────────────────────────┘
 Rollout: [ shadow ✓ ]──[ 5% ● live 2h ]──[ 25% ]──[ 100% ]     Rollback: [⟲ back to v1]
```

Every regressed row links to the turn where behavior split, the tool calls of each version side by side, and audio.

## 4. Monitoring in production (per version)

- **Guardrails** (auto-rollback on breach for 15 minutes): order accuracy against POS corrections, rate of confirm
  attempts rejected as `quote_outdated`, fallback ("please repeat") rate, human-handoff rate, p95 turn latency.
- **Feature metrics**: offer rate on family orders (target ≈ 100%), **repeat offers per call (must be 0)**,
  acceptance rate, add-on revenue per family order, and the drop-off rate after an offer (callers hanging up).
- All metrics are split by version, so canary and control compare directly.

## 5. What I'd build first, and how I'd measure it

**First**: the regression replay and diff (section 3) with version pointers and one-click rollback. Without it,
every other change is a guess. The deterministic half is in this repo. The next step is the LLM-level replay of
recorded calls with 3 runs per case and a judge for Arabic quality.

**Success metrics for the tool itself**
- 0 production incidents caused by changes that passed the suite (escaped regressions).
- Lead time from request to 100% rollout under 3 days, with ops creating versions without engineering for
  prompt or flag changes.
- Rollback in under 1 minute; every incident adds a test case within 24 hours.

**Success metrics for this feature**: ≥ 95% of family orders get exactly one offer, 0 repeats, acceptance ≥ 15%,
no drop in order accuracy or completion rate compared with v1 during the canary.
