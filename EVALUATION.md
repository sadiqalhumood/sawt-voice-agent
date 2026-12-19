# Arabic model evaluation (open-source / open-weight)

The working pipeline runs **whisper-large-v3-turbo (local) + any OpenAI-compatible LLM + macOS Majed**, because
it has to run on an 8 GB M1 with no API keys. The picks below are what I would build towards for Saudi phone
orders. I have **not** run the three picks; the only measured numbers are my local Whisper runs, labeled as such.

## Summary

| Layer | Pick | License | Why in one line |
|---|---|---|---|
| STT | `CohereLabs/cohere-transcribe-arabic-07-2026` (2B) | Apache-2.0 (gated download) | Lowest average WER of open models on the Open Universal Arabic ASR leaderboard, best published SADA (Saudi) number |
| LLM | `Qwen/Qwen3-30B-A3B-Instruct-2507` | Apache-2.0 | The Qwen3 family is the strongest open-weight family on HELM Arabic, has reliable native tool calling, and only 3B parameters are active per token |
| TTS | `SWivid/Habibi-TTS`, SAU checkpoint (F5-TTS based) | CC-BY-NC-SA-4.0 (SAU); Apache-2.0 for MSA/EGY/IRQ/MAR/ALG | The only open TTS with a Saudi-dialect checkpoint and published multi-dialect evaluation |

## STT: Cohere Transcribe Arabic (07-2026)

- **Model**: `CohereLabs/cohere-transcribe-arabic-07-2026`, 2B params, Conformer encoder with a light Transformer
  decoder, BF16. Runs in `transformers>=5.4` and vLLM. Apache-2.0, gated on Hugging Face.
- **Why it fits**: Saudi phone orders are short, dialectal and noisy. It reports the best Saudi (SADA) WER among
  open models I could find, and a newer leaderboard average than Whisper.
- **Evidence** (vendor-reported on the model card, leaderboard snapshot 2026-07-07): average WER 25.87 / CER 11.80
  vs Whisper-large-v3 36.86; **SADA WER 37.47** / CER 23.53. The leaderboard paper itself found Whisper-large-v3 at
  51.45% WER on SADA clean audio, behind a Conformer-CTC model (37.83%), so Conformer-style models doing better on
  Saudi speech is consistent.
  [model card](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026) ·
  [leaderboard paper, arXiv 2412.13788](https://arxiv.org/abs/2412.13788) ·
  [leaderboard code](https://github.com/Natural-Language-Processing-Elm/open_universal_arabic_asr_leaderboard) ·
  [Cohere release post](https://huggingface.co/blog/CohereLabs/cohere-transcribe-arabic-07-2026-release)
- **Known weaknesses** (model card): weak on code-switched audio (أبي large meal), no timestamps, needs VAD. The model
  card also says Cohere Transcribe 2.0 beats it on Arabic. I'd include 2.0 in the bake-off.
- **How I'd test it**
  - Data: the SADA test split (Saudi TV, many dialects) plus 300+ of our own 8 kHz call recordings: Najdi, Hijazi
    and Southern speakers, menu items, neighborhoods, Arabic and Western numbers, code-switching, kitchen/street noise.
  - Metrics: normalized WER/CER (`scripts/eval_stt.py` normalization), **entity accuracy** (item, qty, area, order
    ID exactly right), p50/p95 latency and real-time factor on the target GPU.
  - Pass: entity accuracy ≥ 95%, WER ≤ 25% on our calls, no worse than the incumbent on any slice, p95 < 500 ms for
    a 3 s utterance.
  - Edge cases: "مويتين" vs "ميتين" (two waters vs two hundred), حار/حار وسط, 6-digit IDs, very short answers
    (إيه، لا، بس), silence, barge-in.
- **Alternative**: `openai/whisper-large-v3-turbo` (MIT), the model I run. It's easy to deploy everywhere (MLX,
  faster-whisper, whisper.cpp) and takes a vocabulary prompt. Tradeoff: about 11 points worse average WER on the
  leaderboard and much worse on Saudi audio.
- **Measured locally** (whisper-large-v3-turbo, mlx-whisper, M1 8 GB, `scripts/eval_stt.py samples/stt_eval`):
  **WER 18.5%, CER 10.8%, median 1.49 s** per utterance (10 utterances). These are synthetic MSA-accented Majed
  voices, not real callers. Errors were all on dialect and code-switching: "large meal" → "لورب ضميل",
  "برجر" → "بوردر", "مويتين" → "ميتين". These are exactly the cases the bake-off has to cover.

## LLM: Qwen3-30B-A3B-Instruct-2507

- **Model**: `Qwen/Qwen3-30B-A3B-Instruct-2507`, MoE with 30B total and ~3B active parameters, Apache-2.0,
  native OpenAI-style tool calling (vLLM/SGLang/Ollama). The agent code needs no changes: set `OPENAI_BASE_URL`.
- **Why it fits**: in this design the LLM doesn't need menu knowledge. It needs (1) to understand Saudi dialect and
  code-switching, (2) accurate tool calls with the right `line_id` or `item_id`, and (3) short, natural Saudi replies.
  The small active parameter count keeps turn latency voice-friendly.
- **Evidence**: on Stanford's HELM Arabic, the best open-weights model was the Qwen3 family (Qwen3-235B-A22B, mean
  0.786), and Qwen3-Next-80B-A3B was also in the top 10. Arabic-specific open models (Jais 2024, ALLaM, AceGPT,
  SILMA) scored lower in HELM Arabic and HELM Arabic Enterprise.
  [HELM Arabic](https://crfm.stanford.edu/2025/12/18/helm-arabic.html) ·
  [HELM Arabic Enterprise](https://crfm.stanford.edu/2026/05/26/helm-arabic-enterprise.html).
  Caveat: HELM tests knowledge and QA in MSA, not Saudi dialect or tool use, and the score is for the 235B sibling.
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
- **Hardware**: 4-bit fits in about 20 GB (one 24 GB L4/A10G); FP8 fits on one L40S/A100. It does not fit this 8 GB
  M1, so locally I'd use `qwen2.5:3b` via Ollama only for smoke-testing the HTTP path.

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
| STT | 1.4–2.9 s per turn (Whisper turbo, MLX, whole file) | < 0.5 s (streaming, VAD end-pointing) |
| LLM | depends on provider; not measured without keys | < 1.2 s p95 (3B-active MoE, ≤ 2 tool rounds typical) |
| TTS | `say`, whole file (`python -m sawt voice` prints `tts_s` per turn) | < 0.3 s to first audio (streaming) |
