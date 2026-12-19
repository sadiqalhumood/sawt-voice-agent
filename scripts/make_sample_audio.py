"""Generate synthetic Arabic caller audio with macOS `say -v Majed` (offline).

    python scripts/make_sample_audio.py   # -> samples/demo/turn_XX.wav and samples/stt_eval/*.wav + refs.json

Caveat: Majed is a single synthetic (MSA-leaning) voice. These files test the plumbing and digits/code-switching,
not real Saudi callers on phone lines.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from demo_scripted import USER_TURNS  # noqa: E402

STT_EVAL = [
    "أبي ٢ برجر لحم دبل",
    "عطني ببسي لارج بدون ثلج",
    "أبي شاورما دجاج large meal بدون صوص",
    "وصلوه حي الياسمين شارع 12",
    "لا لا غلطت، خلها ثلاث بس",
    "عندكم مندي لحم؟ بكم؟",
    "أبغى أكلم موظف لو سمحت",
    "عندي شكوى، الطلب رقم 482913 وصل بارد",
    "غيرت رأيي، بستلمه من فرع الملقا",
    "خلاص كذا، أكد الطلب",
]


def render(text: str, path: Path) -> None:
    subprocess.run(["say", "-v", "Majed", "--file-format=WAVE", "--data-format=LEI16@16000", "-o", str(path), text], check=True)


def main() -> None:
    demo, ev = ROOT / "samples/demo", ROOT / "samples/stt_eval"
    demo.mkdir(parents=True, exist_ok=True)
    ev.mkdir(parents=True, exist_ok=True)
    for i, t in enumerate(USER_TURNS, 1):
        render(t, demo / f"turn_{i:02d}.wav")
    refs = {}
    for i, t in enumerate(STT_EVAL, 1):
        render(t, ev / f"utt_{i:02d}.wav")
        refs[f"utt_{i:02d}.wav"] = t
    (ev / "refs.json").write_text(json.dumps(refs, ensure_ascii=False, indent=1), encoding="utf-8")
    (demo / "refs.json").write_text(json.dumps({f"turn_{i:02d}.wav": t for i, t in enumerate(USER_TURNS, 1)},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(USER_TURNS)} demo turns and {len(STT_EVAL)} eval utterances")


if __name__ == "__main__":
    main()
