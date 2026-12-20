"""Voice loop plumbing with fake STT/TTS (no models, no network)."""
import json
import wave
from pathlib import Path

import pytest

from sawt.agent import Agent
from sawt.llm import FakeLLM, call, say
from sawt.speech import load_wav_16k, voice_session


def _wav(path, sr=22050, seconds=0.2):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
        w.writeframes(b"\x00\x01" * int(sr * seconds))


def test_load_wav_resamples_to_16k(tmp_path):
    pytest.importorskip("numpy")
    _wav(tmp_path / "a.wav", sr=22050, seconds=1.0)
    assert abs(len(load_wav_16k(tmp_path / "a.wav")) - 16000) <= 1


class FakeSTT:
    name = "fake-stt"

    def __init__(self, texts):
        self.texts = texts

    def transcribe(self, path):
        return self.texts[path.name]


class FakeTTS:
    name = "fake-tts"

    def __init__(self):
        self.spoken = []

    def synthesize(self, text, out_stem):
        self.spoken.append(text)
        out = out_stem.with_suffix(".wav")
        out.write_bytes(b"RIFF")
        return out


def test_voice_session_writes_replies_and_transcript(tmp_path, catalog, store):
    inp = tmp_path / "in"
    inp.mkdir()
    for i in (1, 2):
        _wav(inp / f"turn_{i:02d}.wav")
    stt = FakeSTT({"turn_01.wav": "أبي استلام من فرع ١ العليا", "turn_02.wav": ""})
    agent = Agent(FakeLLM([call(("set_pickup_branch", {"branch": "العليا"})), say("تمام، وش تطلب؟")]), catalog, store)
    tts = FakeTTS()
    assert voice_session(agent, inp, tmp_path / "out", stt, tts) == 0
    log = json.loads((tmp_path / "out" / "transcript.json").read_text())
    assert log["turns"][0]["transcript"] == "أبي استلام من فرع 1 العليا"  # Arabic-Indic digits normalized
    assert log["turns"][0]["tools"][0]["name"] == "set_pickup_branch"
    assert log["turns"][1]["fallback"] is True  # empty transcript -> polite repeat, no LLM call
    assert sorted(p.name for p in (tmp_path / "out").glob("reply_*.wav")) == ["reply_00.wav", "reply_01.wav", "reply_02.wav"]


def test_gemini_tts_writes_wav_and_falls_back(tmp_path, monkeypatch, capsys):
    """Mocked Gemini TTS: speakable text is sent, PCM is wrapped as a 24 kHz WAV; any error falls back with a warning."""
    import base64
    import io
    import wave

    from sawt import speech

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    sent = {}

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=0):
        sent["url"], sent["body"] = req.full_url, json.loads(req.data)
        pcm = b"\x00\x01" * 2400
        return Resp(json.dumps({"candidates": [{"content": {"parts": [
            {"inlineData": {"mimeType": "audio/L16;rate=24000", "data": base64.b64encode(pcm).decode()}}]}}]}).encode())

    monkeypatch.setattr(speech.urllib.request, "urlopen", fake_urlopen)
    tts = speech.GeminiTTS(voice="Kore", model="m-tts")
    out = tts.synthesize("المجموع 74 ريال", tmp_path / "r")
    with wave.open(str(out)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()) == (24000, 1, 2, 2400)
    assert sent["url"].endswith("/models/m-tts:generateContent")
    assert "اربعة وسبعين" in sent["body"]["contents"][0]["parts"][0]["text"].replace("أ", "ا")
    assert sent["body"]["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Kore"
    assert len(tts.latencies) == 1

    def boom(req, timeout=0):
        raise OSError("down")

    class FakeSay:
        def synthesize(self, text, out_stem):
            return Path(out_stem).with_suffix(".wav")

    monkeypatch.setattr(speech.urllib.request, "urlopen", boom)
    tts._fallback = FakeSay()
    assert tts.synthesize("هلا", tmp_path / "f").name == "f.wav"
    assert "falling back to say" in capsys.readouterr().err


def test_make_tts_defaults_to_gemini_with_gemini_key(monkeypatch):
    from sawt import speech
    monkeypatch.delenv("TTS_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    assert isinstance(speech.make_tts(), speech.GeminiTTS)
