# Status (updated 2026-12-19, after the hosted-LLM attempt)

## Works and verified on this Mac (M1, 8 GB, no API keys)

- `pytest -q`: **57 passed**. Covers the 5 required situations, duplicate confirm (same ID, one stored order),
  option validation, price math on all 1,728 CSV rows, Arabic number words, dialect search, the agent loop with a
  FakeLLM (bad JSON, unknown tool, schema violation, timeout → fallback with rollback, duplicate call ignored,
  5-round cap, invented-number and false-confirmation guards), short read-back, voice-loop plumbing, and the
  family add-on flag.
- `python scripts/demo_scripted.py --audio-in samples/demo --tts out/demo`: a full 8-turn order from audio in to
  audio out. Real Whisper STT, real tools and state, real Majed TTS; only the LLM decisions are scripted.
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

## Hosted LLM (Gemini): blocked by billing

- `.env` had the Gemini lines only as comments, so the active `OPENAI_BASE_URL`/`LLM_MODEL` pointed at OpenAI. I set
  the two active lines to the Gemini endpoint and `gemini-3.8-flash` (the newest stable Flash listed by the API).
  The key was not touched or printed.
- Every Gemini model (3.8/3.7/3.5-flash, flash-latest, 2.5-flash, 3.1-flash-lite) returns **HTTP 402 "prepayment
  credits are depleted"**. That has to be fixed in AI Studio billing. The agent now reports 402 as a config error.
- So **no scenario has run on a strong model yet**. `scripts/live_eval.py` is ready: 8 scenarios (the 5 required
  situations plus complaint, code-switching "large meal بدون صوص" and Arabic digits), with automatic checks of branch,
  fee, basket, total, order created, guard events, reply length and latency. It writes one JSON per scenario with
  pass/fail.
- Baseline with local **qwen2.5:3b** (`evals/live_ollama_qwen2.5-3b/`): **0/8 pass**. It often skips tools.
  The guards fired 4 times in S2 and no false order was ever created. Median agent time was 1.0–4.2 s per turn.

## Not tested (needs keys or other hardware)

- A strong hosted LLM (OpenAI / Gemini / Groq / OpenRouter): blocked by Gemini billing (above); same code path as Ollama.
- `STT_PROVIDER=openai` (multipart upload), `TTS_PROVIDER=openai`, `TTS_PROVIDER=elevenlabs`: written, never run.
- `faster-whisper` (non-Apple machines): written, never run.
- Real human Saudi speech: all audio so far is the synthetic Majed voice.

## Commands for tomorrow

```bash
cd ~/.t3/projects/sawt-assessment && source .venv/bin/activate
pytest -q
python scripts/demo_scripted.py --audio-in samples/demo --tts out/demo     # no keys
cp .env.example .env    # set OPENAI_API_KEY (+ OPENAI_BASE_URL/LLM_MODEL for Gemini etc.)
python -m sawt text     # try: "أبي توصيل للنرجس" / "ثنتين شاورما دجاج large meal بدون حار" / "غيرت رأيي، العليا" / "بس كذا" / "أكد"
python scripts/live_eval.py --out evals/live_gemini      # after Gemini credits are fixed: 8 scenarios, pass/fail per file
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
2. **Models (≈3 min)**: EVALUATION.md table. Cohere Transcribe Arabic (SADA 37.47 vs Whisper), Qwen3-30B-A3B
   (HELM Arabic, 3B active), Habibi-TTS SAU (license caveat). Show the measured Whisper numbers and the failure
   cases ("large meal" → "لورب ضميل", مويتين → ميتين) as the reason for the bake-off.
3. **Product (≈3 min)**: PRODUCT.md flow and wireframe, then run `python scripts/compare_configs.py` live and show
   `configs/agent.v2.json` and the `offers_made` guarantee.

## Known gaps

- Fixed: the read-back now lists only caller-chosen and paid options (silent defaults go to `defaults_applied`).
- Fixed: a reply claiming confirmation without a real order is caught by the confirmation guard.
- Not yet measured: Saudi naturalness and reply length on a strong model, and voice latency with a hosted LLM.
- The `caffeinate` started at the beginning was stopped at the end of the session.
