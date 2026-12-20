# Status (updated 2026-12-19, after live Gemini runs)

## Works and verified on this Mac (M1, 8 GB; these items need no hosted keys)

- `pytest -q`: **63 passed**. Covers the 5 required situations, duplicate confirm (same ID, one stored order),
  option validation, price math on all 1,728 CSV rows, Arabic number words, dialect search, the agent loop with a
  FakeLLM (bad JSON, unknown tool, schema violation, timeout → fallback with rollback, duplicate call ignored,
  5-round cap, invented-number and false-confirmation guards), short read-back, voice-loop plumbing, and the
  family add-on flag.
- `python scripts/demo_scripted.py --audio-in samples/demo --tts out/demo`: a full 8-turn order from audio in to
  audio out. Real Whisper STT, real tools and state, real TTS (Majed without a key; Gemini TTS when a Gemini key is set); only the LLM decisions are scripted.
  Shows branch change, a flagged item, a quantity correction after the total, the duplicate confirm being ignored,
  and a 6-digit order ID.
- Local STT: whisper-large-v3-turbo via mlx-whisper on synthetic Saudi phrases: **WER 18.5%, CER 10.8%, median
  1.49 s** (`evals/stt_whisper_turbo_m1.txt`).
- `python scripts/compare_configs.py`: v1 vs v2 gives 3 IMPROVED, 0 REGRESSED, PROMOTE.
- Real LLM HTTP path: `python -m sawt text` and `python -m sawt voice` both ran end to end against **Ollama
  qwen2.5:3b** (installed during this session). Tool calling works over the wire, but the 3B model skips tools
  and invents prices, so it never completed an order. The number guard caught the invented prices. With Whisper and
  Ollama both loaded on 8 GB, STT slowed to 11–13 s per turn (memory pressure).
- Without a key, `python -m sawt text` exits with a clear config message (exit 2).

## Hosted LLM: Gemini `gemini-3.8-flash` (`LLM_REASONING_EFFORT=low`)

| Scenario | Result |
|---|---|
| S1 delivery → pickup after address | PASS |
| S2 area change after items (شكشوكة flagged at Olaya, fee 11→9, ETA 38→35) | PASS |
| S3 change/remove after hearing the total (new quote) | PASS |
| S4 items before service type + quantity correction | PASS (1 number-guard correction) |
| S5 human request mid-order, no order | PASS |
| S5b complaint, no order | PASS |
| S6 "large meal بدون صوص" (meal + note) | PASS |
| S7 Arabic digits "٣ مويه صغير" | PASS |

- Results are in `evals/live_gemini/` (one JSON per scenario plus `voice_demo.json`). No price or total came from
  anywhere but tools: the number guard fired once (S4, a quantity said before `add_item` ran) and was corrected.
  The replies are natural Saudi ("أبشر، ضفت لك…", "يا غالي"), mostly 10–35 words, and longest at the read-back.
- Fixes found by these runs:
  1. The Gemini 3 `thought_signature` must be echoed back: every turn failed with HTTP 400 until it was.
  2. A search loop on a mis-heard word: capped at 4 searches per turn.
  3. The model picked a meal/sandwich choice the caller never made: the must-ask guard now refuses it.
  4. `**bold**` in replies: stripped before TTS.
  5. Must-ask choices are now included in search results.
- Latency, LLM + tools per text turn: median 4.6 s, p90 9.1 s, max 13.8 s. The default effort level was ~15%
  slower; `minimal` is rejected.
- Voice (`python -m sawt voice --in samples/demo --out out/voice`), per turn on the M1:

| Turn | STT | LLM + tools | TTS | Total |
|---|---|---|---|---|
| 1 | 3.27 | 3.81 | 1.05 | 8.13 |
| 2 | 1.66 | 8.64 | 1.06 | 11.36 |
| 3 | 1.59 | 19.52 | 1.08 | 22.19 |
| 4 | 1.60 | 4.65 | 1.16 | 7.41 |
| 5 | 1.60 | 10.17 | 1.85 | 13.62 |
| 6 | 1.59 | 3.74 | 1.25 | 6.58 |
| 7 | 1.64 | 4.98 | 2.27 | 8.89 |
| 8 | 1.67 | 4.95 | 1.42 | 8.04 |

  Order 829517 was created with total 104 SAR, which matches the state. **Caveat:** Whisper dropped "ثنتين" in turn 3,
  so the order has 3 shawarma instead of 2. The agent read back 3 and the scripted caller confirmed. The read-back is
  the safety net; a real caller would correct it. An earlier voice run, with "large meal" mis-heard, correctly ended
  with **no** order: the agent kept asking "ساندويتش ولا وجبة؟" because the guard blocked it from choosing.
- TTS switched to Gemini `gemini-3.1-flash-tts-preview` (default voice Charon; samples in `out/tts_samples/`): 6.1–6.8 s
  per reply (about 4.5–11 s, non-streamed) vs ≈1.4 s for Majed; Whisper round-trip of all 3 voices was exact. Falls back to `say` on any error.
- Baseline with local qwen2.5:3b (`evals/live_ollama_qwen2.5-3b/`, before these fixes): 0/8.

## Not tested (needs keys or other hardware)

- Other hosted LLMs (OpenAI / Groq / OpenRouter): same code path as Gemini, not run.
- `STT_PROVIDER=openai` (multipart upload), `TTS_PROVIDER=openai`, `TTS_PROVIDER=elevenlabs`: written, never run.
- `faster-whisper` (non-Apple machines): written, never run.
- Real human Saudi speech: all test audio in `samples/demo` and `samples/stt_eval` is the synthetic Majed voice.

## Commands for tomorrow

```bash
cd ~/.t3/projects/sawt-assessment && source .venv/bin/activate
pytest -q
python scripts/demo_scripted.py --audio-in samples/demo --tts out/demo     # no keys
cp .env.example .env    # set OPENAI_API_KEY (+ OPENAI_BASE_URL/LLM_MODEL for Gemini etc.)
python -m sawt text     # try: "أبي توصيل للنرجس" / "ثنتين شاورما دجاج large meal بدون حار" / "غيرت رأيي، العليا" / "بس كذا" / "أكد"
python scripts/live_eval.py --out evals/live_gemini      # 8 scenarios on Gemini, pass/fail per file (~2 min)
python -m sawt voice --in samples/demo --out out/voice --play
SAWT_CONFIG=configs/agent.v2.json python -m sawt text    # order "وجبة دجاج عائلية" to see the one-time add-on
```

Record your own Arabic turns (better than the synthetic voice): QuickTime → New Audio Recording, one file per
turn, then convert with the built-in `afconvert` (Homebrew ffmpeg on this Mac is broken):

```bash
mkdir -p samples/me && afconvert -f WAVE -d LEI16@16000 -c 1 ~/Desktop/t1.m4a samples/me/turn_01.wav   # repeat per turn
python -m sawt voice --in samples/me --out out/me --play
```

If the first hosted-model run shows problems, check `out/voice/transcript.json` (tools and ok flags per turn) first.

## Video plan (10 min)

1. **Demo (≈4 min)**: `python -m sawt voice --in samples/me --play` with a hosted LLM. Point at the state panel:
   step, branch selection, fee/ETA change when you switch area, the flagged item, a basket edit after the total,
   the new quote, the order ID read digit by digit. If no key, use the scripted audio demo and say the LLM is
   scripted. Then 1 min on DESIGN.md: the derived state, the quote hash, the number guard.
2. **Models (≈3 min)**: EVALUATION.md table. Jais-ASR (22.85% leaderboard WER, vendor-reported; Cohere
   Transcribe 2 as the alternative), Qwen3.5-35B-A3B (HELM Arabic, 3B active), Habibi-TTS SAU (license caveat). Show the measured Whisper numbers and the failure
   cases ("large meal" → "لورب ضميل", مويتين → ميتين) as the reason for the bake-off.
3. **Product (≈3 min)**: PRODUCT.md flow and wireframe, then run `python scripts/compare_configs.py` live and show
   `configs/agent.v2.json` and the `offers_made` guarantee.

## Known gaps

- Fixed: the read-back now lists only caller-chosen and paid options (silent defaults go to `defaults_applied`).
- Fixed: a reply claiming confirmation without a real order is caught by the confirmation guard.
- Latency is the main gap: 4–20 s of LLM time per turn on Gemini (sequential tool rounds). See DESIGN improvements.
- The `caffeinate` started at the beginning was stopped at the end of the session.
