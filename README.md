<img src="assets/icon.svg" width="64" height="64" alt="">

# Sawt take-home: Arabic voice ordering agent

A Saudi-Arabic phone agent for a fictional 4-branch restaurant (مطعم سفرة) with 144 dishes, 1,728 option rows and
14 delivery zones. Arabic audio → STT → LLM + deterministic tools → TTS → Arabic audio.

- [DESIGN.md](DESIGN.md): architecture, journey and state diagram, answers to the design questions
- [EVALUATION.md](EVALUATION.md): open-source STT / LLM / TTS picks, evidence and test plans
- [PRODUCT.md](PRODUCT.md): shipping the "family meal add-on" change safely
- [docs/DECISIONS.md](docs/DECISIONS.md): one line per design decision · [docs/CHALLENGE.md](docs/CHALLENGE.md): the brief

## Setup (macOS, Apple Silicon; Python 3.11+)

```bash
uv venv -p 3.12 .venv
uv pip install -p .venv pytest            # the core package has no runtime dependencies
uv pip install -p .venv mlx-whisper       # local STT on Apple Silicon (other machines: faster-whisper)
source .venv/bin/activate
```

The menu CSV is at `data/menu.csv`. `data/branches.json` and `data/zones.json` are mock data.

## Run

```bash
pytest -q                                         # 63 tests, no network, no models

# No LLM key needed (TTS uses Gemini if a Gemini key is set, else offline Majed):
python scripts/demo_scripted.py                   # one full order through the real agent loop; LLM decisions scripted
python scripts/make_sample_audio.py               # (re)generate samples/ with macOS `say -v Majed`
python scripts/demo_scripted.py --audio-in samples/demo --tts out/demo   # audio in -> Whisper -> tools -> TTS audio out
python scripts/eval_stt.py samples/stt_eval       # WER/CER + latency of the local STT
python scripts/compare_configs.py configs/agent.v1.json configs/agent.v2.json   # release diff for the add-on
python scripts/tts_samples.py --voices Kore,Charon,Achird --check   # needs a Gemini key: voice samples in out/tts_samples/
python scripts/live_eval.py --out evals/live_gemini   # needs an LLM: 8 scripted Saudi scenarios, auto-checked final state

# With an LLM (copy .env.example to .env and set OPENAI_API_KEY, or use a local Ollama model):
python -m sawt text                               # type Arabic, see the state panel after each turn
python -m sawt voice --in samples/demo --out out/voice --play       # folder of turn_XX.wav (or one .wav)
SAWT_CONFIG=configs/agent.v2.json python -m sawt text                # family add-on enabled
```

The voice mode writes `out/voice/reply_XX.wav` and `out/voice/transcript.json`. For every turn it prints the
transcript, the reply, the text as spoken, per-stage latency, and a state panel: step, service, area, branch,
fee, ETA, basket with prices, total, quote, order ID, and the tool calls made.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | none | LLM key (not needed for a `localhost` base URL) |
| `OPENAI_BASE_URL` | `https://api.openai.com/v1` | any OpenAI-compatible endpoint: OpenAI, Gemini, Groq, OpenRouter, Ollama |
| `LLM_MODEL` | `gpt-4o-mini` | chat model with tool calling (Gemini: `gemini-3.8-flash`) |
| `LLM_REASONING_EFFORT` | unset | optional `reasoning_effort` (Gemini 3: `low`) |
| `STT_PROVIDER` | `auto` | `auto` (mlx-whisper on Apple Silicon, else faster-whisper), `mlx`, `faster-whisper`, `openai` |
| `STT_MODEL` | per provider | e.g. `mlx-community/whisper-large-v3-turbo`, `gpt-4o-transcribe`, `whisper-1` |
| `STT_BASE_URL`, `STT_API_KEY` | LLM values | separate endpoint/key for `STT_PROVIDER=openai` |
| `TTS_PROVIDER` | `gemini` if a Gemini key is set, else `say` | `gemini`, `say` (offline macOS voice; also the fallback on any Gemini TTS error), `openai`, `elevenlabs` |
| `GEMINI_TTS_MODEL`, `GEMINI_TTS_VOICE` | `gemini-3.1-flash-tts-preview` / `Charon` | Gemini native TTS model and prebuilt voice (`GEMINI_TTS_STYLE` overrides the style prompt) |
| `TTS_VOICE`, `TTS_MODEL` | `Majed` / per provider | voice and model for `say` / `openai` / `elevenlabs` |
| `TTS_API_KEY`, `TTS_BASE_URL` | OpenAI values | separate endpoint/key for `TTS_PROVIDER=openai` |
| `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID` | none | for `TTS_PROVIDER=elevenlabs` |
| `SAWT_CONFIG` | `configs/agent.v1.json` | versioned agent config (feature flags + prompt addendum) |
| `SAWT_ORDERS` | `data/orders.json` | mock order and complaint store |

Without an LLM key, `python -m sawt text|voice` exits with a clear configuration message (exit code 2).

## Layout

```
sawt/        state.py (state + derived facts) · tools.py · agent.py · llm.py · data.py · arabic.py · speech.py · panel.py · cli.py
data/        menu.csv · branches.json · zones.json
configs/     agent.v1.json · agent.v2.json
evals/       cases.json (expected-outcome suite) · stt_whisper_turbo_m1.txt
samples/     demo/turn_XX.wav (8-turn order) · stt_eval/*.wav + refs.json (synthetic Majed voice)
scripts/     demo_scripted.py · make_sample_audio.py · eval_stt.py · compare_configs.py
tests/       test_journeys.py (5 required situations) · test_rules.py · test_agent.py · test_voice.py · test_family_addon.py
```
