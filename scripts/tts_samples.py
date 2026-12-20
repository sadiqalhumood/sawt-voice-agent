"""Synthesize one sentence with several Gemini voices into out/tts_samples/ and print latency per call.

    python scripts/tts_samples.py [--voices Kore,Charon,Achird] [--model gemini-3.8-flash-tts] [--check]

--check transcribes each file with the local STT to confirm the numbers survive and the style prompt is not read aloud.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sawt.cli import load_dotenv  # noqa: E402
from sawt.speech import GeminiTTS  # noqa: E402

SENTENCE = "تم تأكيد طلبك، المجموع 74 ريال، رقم الطلب 517904"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voices", default="Kore,Charon,Achird")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="out/tts_samples")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    load_dotenv()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stt = None
    if args.check:
        from sawt.speech import make_stt
        stt = make_stt()
    for v in args.voices.split(","):
        tts = GeminiTTS(voice=v, model=args.model)
        path = tts.synthesize(SENTENCE, out / f"gemini_{v}")
        line = f"{tts.name}  {tts.latencies[-1]:.2f}s  {path}"
        if stt:
            line += f"\n    heard: {stt.transcribe(path).strip()}"
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
