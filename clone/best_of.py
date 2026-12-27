"""Best-of-N cloned voice: generate N takes per sentence, keep the one that is pronounced right and sounds most like you.

Usage: .venv/bin/python clone/best_of.py <name> [--ref <suffix>] [--n 3]
  Writes data/compare/<name>/<item>.wav (the winner), data/compare/<name>/takes/<item>-t<k>.wav (all takes)
  and data/compare/<name>/report.json (scores for every take).

Scores per take
  pron  : how well Whisper's transcript matches the intended text (letters only, 1.0 = perfect)
  sim   : cosine similarity of Qwen's speaker embedding to the average embedding of your real recordings
Choice: among takes with pron >= PRON_OK the highest sim wins; if none qualifies, the best pron wins.
"""
import difflib
import json
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VOICE = ROOT / "data"
QWEN = "mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"
WHISPER = "mlx-community/whisper-large-v3-turbo"
PRON_OK = 0.93

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def num_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    if n < 1000:
        return ONES[n // 100] + " hundred" + ("" if n % 100 == 0 else " " + num_words(n % 100))
    if n < 10000:
        return num_words(n // 1000) + " thousand" + ("" if n % 1000 == 0 else " " + num_words(n % 1000))
    return str(n)


def letters(text: str, decimals: str = "digits") -> str:
    """Normalise for comparison: digits → words, camelCase split, 'dot' dropped, letters only.
    decimals="digits": 2.11 → "two point one one"; "whole": 2.11 → "two point eleven", 9.30 → "nine thirty" (clock time)."""
    t = re.sub(r"(\d+):(\d+)", lambda m: f"{num_words(int(m[1]))} {num_words(int(m[2]))}", text)
    if decimals == "whole":
        t = re.sub(r"(\d+)\.(\d+)", lambda m: f"{num_words(int(m[1]))} point {num_words(int(m[2]))} {num_words(int(m[1]))} {num_words(int(m[2]))}", t)
    else:
        t = re.sub(r"(\d+)\.(\d+)", lambda m: f"{num_words(int(m[1]))} point {' '.join(num_words(int(c)) for c in m[2])}", t)
    t = re.sub(r"\d+", lambda m: num_words(int(m[0])), t)
    t = re.sub(r"([a-z])([A-Z])", r"\1 \2", t).lower()
    t = re.sub(r"\bdot\b", " ", t)
    return re.sub(r"[^a-z]", "", t)


def pron_score(expected: str, heard: str) -> float:
    """Best match over the ways Whisper may write numbers (21.5 / 9.30 / 2.11)."""
    exp = letters(expected)
    best = 0.0
    for mode in ("digits", "whole"):
        h = letters(heard, mode)
        best = max(best, difflib.SequenceMatcher(None, exp, h).ratio())
        # "whole" writes both readings ("nine point thirty nine thirty"); score each reading of every number
        if mode == "whole":
            for pick in (0, 1):
                h2 = re.sub(r"(\d+)\.(\d+)", (lambda m: f"{num_words(int(m[1]))} point {num_words(int(m[2]))}") if pick == 0
                            else (lambda m: f"{num_words(int(m[1]))} {num_words(int(m[2]))}"), heard)
                best = max(best, difflib.SequenceMatcher(None, exp, letters(h2)).ratio())
    return best


def load24(path) -> mx.array:
    from mlx_audio.utils import load_audio
    return load_audio(str(path), sample_rate=24000)


def main():
    name = sys.argv[1]
    suffix = f"-{sys.argv[sys.argv.index('--ref') + 1]}" if "--ref" in sys.argv else ""
    n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 3
    import mlx_whisper
    from mlx_audio.tts.generate import generate_audio
    from mlx_audio.tts.utils import load_model

    items = [i for i in json.loads((VOICE / "compare/items.json").read_text())["items"] if i["group"] in ("same", "reel")]
    ref_audio = str(VOICE / f"reference/ref{suffix}.wav")
    ref_text = (VOICE / f"reference/ref{suffix}.txt").read_text().strip()
    out = VOICE / "compare" / name
    takes = out / "takes"
    takes.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = load_model(model_path=QWEN)

    def emb(path):
        e = np.array(model.extract_speaker_embedding(load24(path))).reshape(-1)
        return e / np.linalg.norm(e)

    real = sorted(p for p in (VOICE / "recordings/quick").glob("q*.wav") if ".prev" not in p.name)
    centroid = np.mean([emb(p) for p in real], axis=0)
    centroid /= np.linalg.norm(centroid)
    real_sims = [float(emb(p) @ centroid) for p in real]
    print(f"[{name}] model + your voice fingerprint ready in {time.time() - t0:.1f}s "
          f"(your own takes score {min(real_sims):.3f}–{max(real_sims):.3f} against it)", flush=True)

    report = {"ref": f"ref{suffix}", "n": n, "pron_ok": PRON_OK,
              "real_sim": {"min": min(real_sims), "max": max(real_sims), "mean": float(np.mean(real_sims))}, "items": {}}
    for it in items:
        rows = []
        for k in range(1, n + 1):
            f = takes / f"{it['id']}-t{k}.wav"
            if not f.exists():
                generate_audio(text=it["tts"], model=model, ref_audio=ref_audio, ref_text=ref_text, output_path=str(takes),
                               file_prefix=f"{it['id']}-t{k}", join_audio=True, verbose=False, lang_code="en")
                alt = takes / f"{it['id']}-t{k}_000.wav"
                if alt.exists():
                    alt.rename(f)
            asr = mlx_whisper.transcribe(str(f), path_or_hf_repo=WHISPER, language="en", word_timestamps=True)
            heard = asr["text"].strip()
            pron = pron_score(it["text"], heard)
            rows.append({"take": k, "pron": round(pron, 3), "sim": round(float(emb(f) @ centroid), 3), "heard": heard,
                         "words": [{"w": w["word"].strip(), "s": round(w["start"], 2), "e": round(w["end"], 2)}
                                   for s in asr["segments"] for w in s.get("words", [])]})
        ok = [r for r in rows if r["pron"] >= PRON_OK]
        best = max(ok, key=lambda r: r["sim"]) if ok else max(rows, key=lambda r: r["pron"])
        (out / f"{it['id']}.wav").write_bytes((takes / f"{it['id']}-t{best['take']}.wav").read_bytes())
        report["items"][it["id"]] = {"text": it["text"], "chosen": best["take"], "takes": rows}
        print(f"[{name}] {it['id']:14s} " + "  ".join(f"t{r['take']}: pron {r['pron']:.2f} sim {r['sim']:.3f}" for r in rows)
              + f"  → t{best['take']}" + ("" if ok else "  (no take passed the pronunciation check)"), flush=True)
        (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[{name}] all done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
