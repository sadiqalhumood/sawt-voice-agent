"""Speech adapters chosen by env vars, and the voice session loop.

STT_PROVIDER: auto (default: local mlx-whisper on Apple Silicon, else faster-whisper) | mlx | faster-whisper | openai
TTS_PROVIDER: gemini (default when a Gemini key is set) | say (offline macOS voice Majed) | openai | elevenlabs
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
import urllib.request
import uuid
from pathlib import Path

from .arabic import normalize_transcript, speakable
from .panel import render

# Vocabulary hint for Whisper-style models: menu words and neighborhoods callers say often.
STT_PROMPT = "مكالمة طلب من مطعم: شاورما، برجر، كبسة، مندي، شكشوكة، مويه، ببسي، وجبة، لارج، توصيل، استلام، النرجس، العليا، الملقا، الياسمين."


# ---------------------------------------------------------------- STT
def load_wav_16k(path: Path):
    """Read a PCM WAV into float32 mono 16 kHz with the stdlib + numpy (no ffmpeg needed)."""
    import wave

    import numpy as np
    with wave.open(str(path), "rb") as w:
        sr, ch, width, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(n)
    if width != 2:
        raise ValueError(f"{path}: expected 16-bit PCM WAV")
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        t_new = np.arange(0, len(audio) * 16000 // sr) * (sr / 16000)
        audio = np.interp(t_new, np.arange(len(audio)), audio).astype(np.float32)
    return audio


class MLXWhisperSTT:
    def __init__(self, model: str | None = None):
        import mlx_whisper  # noqa: F401  (fail fast if missing)
        self.model = model or os.environ.get("STT_MODEL") or "mlx-community/whisper-large-v3-turbo"
        self.name = f"mlx-whisper:{self.model}"

    def transcribe(self, path: Path) -> str:
        import mlx_whisper
        return mlx_whisper.transcribe(load_wav_16k(path), path_or_hf_repo=self.model, language="ar",
                                      initial_prompt=STT_PROMPT, temperature=0.0)["text"]


class FasterWhisperSTT:
    def __init__(self, model: str | None = None):
        from faster_whisper import WhisperModel
        name = model or os.environ.get("STT_MODEL") or "large-v3-turbo"
        self.model, self.name = WhisperModel(name, compute_type="int8"), f"faster-whisper:{name}"

    def transcribe(self, path: Path) -> str:
        segments, _ = self.model.transcribe(load_wav_16k(path), language="ar", initial_prompt=STT_PROMPT, beam_size=1)
        return " ".join(s.text for s in segments)


class OpenAISTT:
    """Any OpenAI-compatible /audio/transcriptions endpoint (OpenAI gpt-4o-transcribe / whisper-1, Groq whisper-large-v3...)."""

    def __init__(self):
        self.base = (os.environ.get("STT_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.key = os.environ.get("STT_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.model = os.environ.get("STT_MODEL") or "gpt-4o-transcribe"
        if not self.key:
            raise RuntimeError("STT_PROVIDER=openai needs OPENAI_API_KEY (or STT_API_KEY)")
        self.name = f"openai:{self.model}"

    def transcribe(self, path: Path) -> str:
        boundary = uuid.uuid4().hex
        fields = {"model": self.model, "language": "ar", "prompt": STT_PROMPT, "response_format": "json"}
        body = b"".join(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items())
        body += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
                 f"Content-Type: audio/wav\r\n\r\n").encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(f"{self.base}/audio/transcriptions", data=body, headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())["text"]


def make_stt():
    choice = os.environ.get("STT_PROVIDER", "auto").lower()
    if choice == "openai":
        return OpenAISTT()
    if choice == "mlx":
        return MLXWhisperSTT()
    if choice == "faster-whisper":
        return FasterWhisperSTT()
    if platform.machine() == "arm64" and platform.system() == "Darwin":
        try:
            return MLXWhisperSTT()
        except ImportError:
            pass
    try:
        return FasterWhisperSTT()
    except ImportError as e:
        raise RuntimeError("No local STT installed: `uv pip install mlx-whisper` (Apple Silicon) or "
                           "`uv pip install faster-whisper`, or set STT_PROVIDER=openai with OPENAI_API_KEY") from e


# ---------------------------------------------------------------- TTS
class SayTTS:
    """Offline macOS TTS (voice Majed, ar_001). Output: 22.05 kHz 16-bit WAV."""

    def __init__(self, voice: str | None = None):
        if not shutil.which("say"):
            raise RuntimeError("TTS_PROVIDER=say needs macOS `say`; use TTS_PROVIDER=openai or elevenlabs")
        self.voice = voice or os.environ.get("TTS_VOICE") or "Majed"
        self.name = f"say:{self.voice}"

    def synthesize(self, text: str, out_stem: Path) -> Path:
        out = Path(out_stem).with_suffix(".wav")
        subprocess.run(["say", "-v", self.voice, "--file-format=WAVE", "--data-format=LEI16@22050", "-o", str(out),
                        speakable(text)], check=True)
        return out


class OpenAITTS:
    def __init__(self):
        self.base = (os.environ.get("TTS_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.key = os.environ.get("TTS_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.model = os.environ.get("TTS_MODEL") or "gpt-4o-mini-tts"
        self.voice = os.environ.get("TTS_VOICE") or "alloy"
        if not self.key:
            raise RuntimeError("TTS_PROVIDER=openai needs OPENAI_API_KEY (or TTS_API_KEY)")
        self.name = f"openai:{self.model}:{self.voice}"

    def synthesize(self, text: str, out_stem: Path) -> Path:
        out = Path(out_stem).with_suffix(".wav")
        body = {"model": self.model, "voice": self.voice, "input": speakable(text), "response_format": "wav",
                "instructions": "Speak warm, natural Saudi Arabic like a friendly restaurant phone agent."}
        req = urllib.request.Request(f"{self.base}/audio/speech", data=json.dumps(body).encode(), headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            out.write_bytes(r.read())
        return out


class ElevenLabsTTS:
    def __init__(self):
        self.key = os.environ.get("ELEVENLABS_API_KEY")
        self.voice = os.environ.get("ELEVENLABS_VOICE_ID") or os.environ.get("TTS_VOICE")
        self.model = os.environ.get("TTS_MODEL") or "eleven_multilingual_v2"
        if not (self.key and self.voice):
            raise RuntimeError("TTS_PROVIDER=elevenlabs needs ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID")
        self.name = f"elevenlabs:{self.model}"

    def synthesize(self, text: str, out_stem: Path) -> Path:
        out = Path(out_stem).with_suffix(".mp3")
        body = {"text": speakable(text), "model_id": self.model, "language_code": "ar"}
        req = urllib.request.Request(f"https://api.elevenlabs.io/v1/text-to-speech/{self.voice}?output_format=mp3_44100_128",
                                     data=json.dumps(body).encode(),
                                     headers={"xi-api-key": self.key, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            out.write_bytes(r.read())
        return out


GEMINI_API = "https://generativelanguage.googleapis.com/v1beta"
# Style prompt prefix (GEMINI_TTS_STYLE overrides; empty disables). systemInstruction is rejected (400) by the TTS
# models, and some models read a prefix aloud, so it is only kept where a round-trip STT check shows it is silent.
GEMINI_TTS_STYLE = "Say in a warm, friendly, clear Saudi Arabic accent, like a restaurant agent on the phone: "


def gemini_key() -> str | None:
    """GEMINI_API_KEY, or the LLM key when the LLM base URL is Gemini's (same key works for TTS)."""
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    if "generativelanguage.googleapis.com" in os.environ.get("OPENAI_BASE_URL", ""):
        return os.environ.get("OPENAI_API_KEY") or None
    return None


def pcm16_to_wav(pcm: bytes, out: Path, rate: int = 24000) -> Path:
    import wave
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return out


class GeminiTTS:
    """Gemini native TTS (generateContent, AUDIO modality). Returns raw 24 kHz 16-bit mono PCM, wrapped to WAV.
    Any error falls back to macOS `say` with a one-line warning, so a call never goes silent."""

    def __init__(self, voice: str | None = None, model: str | None = None, fallback=None):
        self.key = gemini_key()
        if not self.key:
            raise RuntimeError("TTS_PROVIDER=gemini needs GEMINI_API_KEY (or a Gemini OPENAI_BASE_URL + key)")
        self.model = model or os.environ.get("GEMINI_TTS_MODEL") or "gemini-3.1-flash-tts-preview"
        self.voice = voice or os.environ.get("GEMINI_TTS_VOICE") or "Charon"
        self.name = f"gemini:{self.model}:{self.voice}"
        self._fallback = fallback
        self.latencies: list[float] = []  # seconds per synthesize() call

    def _request(self, text: str) -> bytes:
        import base64
        style = os.environ.get("GEMINI_TTS_STYLE", GEMINI_TTS_STYLE)
        body = {"contents": [{"parts": [{"text": f"{style}{text}" if style else text}]}],
                "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
                    "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": self.voice}}}}}
        req = urllib.request.Request(f"{GEMINI_API}/models/{self.model}:generateContent",
                                     data=json.dumps(body).encode(),
                                     headers={"x-goog-api-key": self.key, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read())
        return base64.b64decode(data["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])

    def synthesize(self, text: str, out_stem: Path) -> Path:
        import sys
        t0 = time.perf_counter()
        try:
            out = pcm16_to_wav(self._request(speakable(text)), Path(out_stem).with_suffix(".wav"))
        except Exception as e:  # noqa: BLE001  (network, quota, bad payload: never lose the reply)
            code = getattr(e, "code", "") or type(e).__name__
            print(f"warning: Gemini TTS failed ({code}); falling back to say", file=sys.stderr)
            self._fallback = self._fallback or SayTTS()
            out = self._fallback.synthesize(text, out_stem)
        self.latencies.append(time.perf_counter() - t0)
        return out


def make_tts():
    choice = os.environ.get("TTS_PROVIDER", "").lower() or ("gemini" if gemini_key() else "say")
    return {"say": SayTTS, "openai": OpenAITTS, "elevenlabs": ElevenLabsTTS, "gemini": GeminiTTS}[choice]()


# ---------------------------------------------------------------- voice session
def turn_files(inp: Path) -> list[Path]:
    if inp.is_dir():
        files = sorted(inp.glob("turn_*.wav")) or sorted(inp.glob("*.wav"))
        if not files:
            raise FileNotFoundError(f"no turn_XX.wav files in {inp}")
        return files
    return [inp]


def voice_session(agent, inp: Path, out: Path, stt, tts, play: bool = False) -> int:
    out.mkdir(parents=True, exist_ok=True)
    log = {"stt": stt.name, "tts": tts.name, "turns": []}
    print(f"STT={stt.name}  TTS={tts.name}")
    greet = agent.greet()
    path = tts.synthesize(greet, out / "reply_00")
    print(f"Agent: {greet}\n  audio: {path}")
    if play:
        subprocess.run(["afplay", str(path)])
    for i, wav in enumerate(turn_files(inp), 1):
        t0 = time.perf_counter()
        heard = normalize_transcript(stt.transcribe(wav))
        t1 = time.perf_counter()
        res = agent.turn(heard)
        t2 = time.perf_counter()
        path = tts.synthesize(res.reply, out / f"reply_{i:02d}")
        t3 = time.perf_counter()
        timing = {"stt_s": round(t1 - t0, 2), "agent_s": round(t2 - t1, 2), "tts_s": round(t3 - t2, 2)}
        print(f"\nCaller [{wav.name}] (STT): {heard}\nAgent: {res.reply}\n  spoken as: {speakable(res.reply)}"
              f"\n  audio: {path}   latency: {timing}")
        print(render(agent, res.tool_calls))
        log["turns"].append({"input": str(wav), "transcript": heard, "reply": res.reply, "audio": str(path),
                             "tools": [{"name": c["name"], "args": c["args"], "ok": c["result"].get("ok")} for c in res.tool_calls],
                             "step": res.step, "fallback": res.fallback, **timing})
        if play:
            subprocess.run(["afplay", str(path)])
    log["order_id"] = agent.state.confirmed_order_id
    (out / "transcript.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\ntranscript: {out / 'transcript.json'}")
    return 0
