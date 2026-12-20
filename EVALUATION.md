# Arabic model evaluation (open-source / open-weight)

The working pipeline runs **whisper-large-v3-turbo (local, open-source) + Gemini 3.8 Flash (hosted LLM) + Gemini TTS
(`gemini-3.1-flash-tts-preview`, voice Charon)**, with macOS `say -v Majed` as the offline TTS fallback. I chose it
to fit an 8 GB M1 and a weekend. The picks below are what I would build towards for Saudi phone
orders. I have **not** run the three picks; the only measured numbers are my local Whisper runs and the Gemini
runs, labeled as such.

## Summary

| Layer | Pick | License | Why in one line |
|---|---|---|---|
| STT | `IFM/Jais-ASR` (~5.7B, bf16 ~11.4 GB) | Apache-2.0 | Vendor-reported 22.85% WER / 8.37% CER on the Open Universal Arabic ASR leaderboard, 19 countries' dialects, keeps code-switched English in Latin script |
| LLM | `Qwen/Qwen3.5-35B-A3B` (thinking off) | Apache-2.0 | Qwen is the strongest open-weight family on HELM Arabic, native tool calling, only ~3B parameters active per token |
| TTS | `SWivid/Habibi-TTS`, SAU checkpoint (F5-TTS based) | CC-BY-NC-SA-4.0 (SAU); Apache-2.0 for MSA/EGY/IRQ/MAR/ALG | The only open TTS with a Saudi-dialect checkpoint and published multi-dialect evaluation |

## STT: Jais-ASR

- **Model**: `IFM/Jais-ASR`, released with Jais 3 (Oct 2026), built on Jais-3-4B, ~5.7B params (Hugging Face shows
  6B), bf16 ~11.4 GB. Apache-2.0. Quantized variants (FP8) are in the Jais Speech collection.
  [model card](https://huggingface.co/IFM/Jais-ASR)
- **Why it fits**: Saudi phone orders are short, dialectal and code-switched. It covers MSA plus dialects of 19
  countries, and with `code_switch=True` it keeps English spans in Latin script, which is the "أبي large meal" case
  Whisper fails on (see measured errors below).
- **Evidence** (vendor-reported on the model card): lowest macro-average in its comparison on the Open Universal
  Arabic ASR leaderboard, **22.85% WER / 8.37% CER**, vs 25.87 / 11.80 for `cohere-transcribe-arabic-07-2026` and
  36.86 WER for Whisper-large-v3. Caveat: its table does not include Cohere Transcribe 2, which Cohere reports at
  20.00 WER on the same leaderboard. Both numbers are self-reported.
- **Context, older pick**: Cohere Transcribe Arabic reported the best SADA (Saudi) number at release (WER 37.47 /
  CER 23.53), and the leaderboard paper found Whisper-large-v3 at 51.45% on SADA clean audio
  ([arXiv 2412.13788](https://arxiv.org/abs/2412.13788)). Cohere's own docs now say Transcribe 2 and Nano outperform it
  on Arabic ([docs](https://docs.cohere.com/docs/transcribe-arabic)).
- **Rankings depend on the dialect**: an independent production paper,
  [Sada-ASR, arXiv 2611.19512](https://arxiv.org/abs/2611.19512), shows per-dialect margins that differ a lot (it wins
  by 2.19 points on Saudi but loses on Lebanese). So the bake-off on our own Saudi calls decides, not leaderboard
  averages.
- **How I'd test it**
  - Data: the SADA test split (Saudi TV, many dialects) plus 300+ of our own 8 kHz call recordings: Najdi, Hijazi
    and Southern speakers, menu items, neighborhoods, Arabic and Western numbers, code-switching, kitchen/street noise.
  - Metrics: normalized WER/CER (`scripts/eval_stt.py` normalization), **entity accuracy** (item, qty, area, order
    ID exactly right), p50/p95 latency and real-time factor on the target GPU.
  - Pass: entity accuracy ≥ 95%, WER ≤ 25% on our calls, no worse than the incumbent on any slice, p95 < 500 ms for
    a 3 s utterance.
  - Edge cases: "مويتين" vs "ميتين" (two waters vs two hundred), حار/حار وسط, 6-digit IDs, very short answers
    (إيه، لا، بس), silence, barge-in.
- **Alternative**: **Cohere Transcribe 2** (`cohere-transcribe-2.0`, 2B, Apache-2.0). It has word timestamps
  (useful for barge-in and end-pointing) and is much faster (Cohere reports more than 8,700× real time). Tradeoff:
  less public detail on Saudi dialect and code-switching. `openai/whisper-large-v3-turbo` (MIT), the model I run
  locally, is the baseline: easy to deploy, but about 11–14 points worse average WER.
- **Measured locally** (whisper-large-v3-turbo, mlx-whisper, M1 8 GB, `scripts/eval_stt.py samples/stt_eval`):
  **WER 18.5%, CER 10.8%, median 1.49 s** per utterance (10 utterances). These are synthetic MSA-accented Majed
  voices, not real callers. Errors were all on dialect and code-switching: "large meal" → "لورب ضميل",
  "برجر" → "بوردر", "مويتين" → "ميتين". These are exactly the cases the bake-off has to cover.

## LLM: Qwen3.5-35B-A3B

- **Model**: `Qwen/Qwen3.5-35B-A3B` (Feb 2026), MoE with 35B total and ~3B active parameters, Apache-2.0, native
  tool calling (vLLM `--tool-call-parser qwen3_coder`). Thinking is on by default; I'd disable it for latency with
  `chat_template_kwargs: {"enable_thinking": false}`. The agent code needs no changes: set `OPENAI_BASE_URL`.
  [model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
- **Why it fits**: in this design the LLM doesn't need menu knowledge. It needs (1) to understand Saudi dialect and
  code-switching, (2) accurate tool calls with the right `line_id` or `item_id`, and (3) short, natural Saudi replies.
  The small active parameter count keeps turn latency voice-friendly.
- **Evidence**: on Stanford's HELM Arabic, the best open-weights model was the Qwen3 family (Qwen3-235B-A22B, mean
  0.786), and Qwen3-Next-80B-A3B was also in the top 10. Arabic-specific open models (Jais 2024, ALLaM, AceGPT,
  SILMA) scored lower in HELM Arabic and HELM Arabic Enterprise.
  [HELM Arabic](https://crfm.stanford.edu/2025/12/18/helm-arabic.html) ·
  [HELM Arabic Enterprise](https://crfm.stanford.edu/2026/05/26/helm-arabic-enterprise.html).
  Caveat: HELM tests knowledge and QA in MSA, not Saudi dialect or tool use, and the score is for an older, larger
  Qwen3 sibling, not Qwen3.5-35B-A3B.
  I found no public benchmark for Arabic tool calling, so the test below is the real evidence.
- **How I'd test it**
  - Data: 200 recorded or transcribed Saudi order conversations, replayed turn by turn with expected tool calls and
    final orders. Seeds come from `evals/cases.json` and the 5 journeys in `tests/test_journeys.py`. Add STT-noised
    variants of each transcript.
  - Metrics: tool-call exact match (name + args), **final order correctness** (items, options, qty, branch, total),
    invalid tool JSON rate, rule violations (confirm without a valid quote, an invented price), turns per order,
    Saudi naturalness rated 1–5 by 3 Saudi raters, time to first token and tokens/s.
  - Pass: ≥ 97% correct final orders, 0 confirmations without a read-back (the code also enforces this), < 1%
    invalid tool calls, naturalness ≥ 4/5, p95 LLM time per turn < 1.2 s.
  - Edge cases: corrections ("لا لا ثنتين بس"), early info, area change after items, complaints mid-order, English
    option words, numbers as words vs digits.
- **Alternative**: **Jais 3** (MBZUAI/Inception, Oct 2026; 0.9B–375B, dense 7B/32B, trained for tool and MCP use,
  dialect coverage) [arXiv 2611.10224](https://arxiv.org/abs/2611.10224). It may be stronger on Gulf dialect and
  Arabic tone. Tradeoff: so far the agentic and dialect claims are mostly developer-reported, and [one independent
  write-up](https://magica.com/news/jais-3-open-models-arabic-agents) found Qwen ahead on the 7B-class agentic average. I'd run both through the same suite and decide on the
  numbers. Gemma 4 31B (top open multilingual model on HELM Arabic Enterprise, 0.738) is the third candidate.
- **Hardware**: all 35B weights must be in memory even though only 3B are active: bf16 ~70 GB (one 80 GB A100/H100,
  short context), FP8 ~35 GB (one L40S 48 GB or A100), 4-bit ~20 GB (one 24 GB L4/A10G). Per-token compute is that of
  a 3B model, so decoding is fast. It does not fit this 8 GB M1; locally `qwen2.5:3b` via Ollama only smoke-tests the
  HTTP path.

## TTS: Habibi-TTS (Saudi checkpoint)

- **Model**: `SWivid/Habibi-TTS`, a flow-matching model fine-tuned from F5-TTS, with per-dialect checkpoints
  including **SAU**, trained with SADA. Code MIT. Weights: SAU, UAE and Unified are **CC-BY-NC-SA-4.0** (SADA/Mixat
  restriction). MSA, EGY, IRQ, MAR and ALG are Apache-2.0.
  [paper, arXiv 2601.13802](https://arxiv.org/abs/2601.13802) · [code](https://github.com/SWivid/Habibi-TTS) ·
  [weights](https://huggingface.co/SWivid/Habibi-TTS)
- **Why it fits**: a caller who hears an MSA newsreader voice loses trust. It is the only open model I found with a
  Saudi-dialect checkpoint, a multi-dialect benchmark, and zero-shot voice cloning from a short reference, so it can
  match a brand voice.
- **Evidence**: the authors report intelligibility, speaker similarity and naturalness close to ElevenLabs Eleven v3
  (alpha) in automatic and human evaluation, over 12+ dialects. This is author-reported.
- **How I'd test it**
  - Data: 300 agent sentences from real read-backs: menu items (شكشوكة، مضغوط، مرقوق), prices (مية وخمسة وعشرين
    ريال), quantities, neighborhoods, 6-digit IDs read digit by digit, English loanwords.
  - Metrics: round-trip CER (TTS → the chosen STT) on those sentences, **number and ID exact-match** through that
    round trip, MOS and dialect authenticity from Saudi raters, real-time factor and time to first audio.
  - Pass: round-trip entity accuracy ≥ 98%, MOS ≥ 4.0, judged Saudi by ≥ 80% of raters, time to first audio
    < 300 ms with streaming.
- **Alternative and the license tradeoff**: the SAU checkpoint is non-commercial. For production, I'd fine-tune the
  Apache-2.0 **Habibi MSA** checkpoint (or F5-TTS) on licensed Saudi studio recordings. That costs about a week of
  data work but removes the license risk. XTTS-v2 fine-tunes exist for Arabic but are MSA-only, and the Coqui model
  license is also non-commercial.
- **Measured locally**: macOS `say -v Majed` (offline) is intelligible but MSA-sounding and robotic. Prices and IDs
  are fixed by `speakable()` (`125 ريال` → `مية وخمسة وعشرين ريال`, IDs digit by digit) before any TTS, and
  `tests/test_rules.py` covers it.

## Latency budget I'd target (per turn)

| Stage | Today (M1 8 GB, measured) | Target (GPU, picks above) |
|---|---|---|
| STT | ≈1.6 s per turn, 3.3 s first turn (Whisper turbo, MLX, whole file) | < 0.5 s (streaming, VAD end-pointing) |
| LLM | Gemini `gemini-3.8-flash` (low effort), LLM + tools per turn: median 4.6 s, p90 9.1 s, max 13.8 s (text); voice run mean 7.6 s, range 3.7–19.5 s | < 1.2 s p95 (3B-active MoE, ≤ 2 tool rounds typical) |
| TTS | Gemini TTS, non-streamed: about 4.5–11 s per reply; Majed fallback (`say`) ≈1.4 s | < 0.3 s to first audio (streaming) |

## With real GPU compute (next step)

1. Serve `IFM/Jais-ASR`, `Qwen/Qwen3.5-35B-A3B` (thinking off) and Habibi-TTS SAU with vLLM on a GPU server
   (e.g. one A100 80GB; FP8 weights leave room for all three).
2. Point the existing `OPENAI_BASE_URL` (and `STT_BASE_URL` with `STT_PROVIDER=openai`) at it. No code change.
3. Rerun `scripts/live_eval.py` (8 scenarios) and `scripts/eval_stt.py` on the same audio.
4. Compare pass rate, guard corrections and per-stage latency against the Gemini + Whisper numbers above.
