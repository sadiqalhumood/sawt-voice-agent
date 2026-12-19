"""Score the configured STT on a folder with refs.json: normalized WER/CER and latency.

    python scripts/eval_stt.py samples/stt_eval
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sawt.arabic import normalize  # noqa: E402
from sawt.speech import make_stt  # noqa: E402


def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def main(folder: str) -> None:
    d = Path(folder)
    refs = json.loads((d / "refs.json").read_text(encoding="utf-8"))
    stt = make_stt()
    stt.transcribe(d / next(iter(refs)))  # warm-up (model load) excluded from latency
    we = wn = ce = cn = 0
    lat = []
    for name, ref in refs.items():
        t0 = time.perf_counter()
        hyp = stt.transcribe(d / name)
        lat.append(time.perf_counter() - t0)
        r, h = normalize(ref), normalize(hyp)
        we += edit_distance(r.split(), h.split()); wn += len(r.split())
        ce += edit_distance(list(r.replace(" ", "")), list(h.replace(" ", ""))); cn += len(r.replace(" ", ""))
        print(f"{name}\n  ref: {ref}\n  hyp: {hyp.strip()}")
    lat.sort()
    print(f"\n{stt.name}: WER {we / wn:.1%}  CER {ce / cn:.1%}  n={len(refs)}  "
          f"latency median {lat[len(lat) // 2]:.2f}s  max {lat[-1]:.2f}s (normalized text: no diacritics, unified alef/ya/ta, western digits)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "samples/stt_eval")
