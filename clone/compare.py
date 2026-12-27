"""Generate cloned-voice samples for the Voice Compare page.

Usage: .venv/bin/python clone/compare.py <name> <hf-model-id> [--ref <suffix>] [--no-ref-text]
  --ref b  → uses data/reference/ref-b.wav + ref-b.txt (default: ref.wav + ref.txt)
Writes data/compare/<name>/<item-id>.wav for every item in data/compare/items.json.
The model is loaded once; each item is generated separately so one bad sentence can be judged on its own.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOICE = ROOT / "data"


def main():
    name, model_id = sys.argv[1], sys.argv[2]
    use_ref_text = "--no-ref-text" not in sys.argv
    from mlx_audio.tts.generate import generate_audio
    from mlx_audio.tts.utils import load_model

    items = json.loads((VOICE / "compare/items.json").read_text())["items"]
    suffix = f"-{sys.argv[sys.argv.index('--ref') + 1]}" if "--ref" in sys.argv else ""
    ref_audio = str(VOICE / f"reference/ref{suffix}.wav")
    ref_text = (VOICE / f"reference/ref{suffix}.txt").read_text().strip()
    out = VOICE / "compare" / name
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    model = load_model(model_path=model_id)
    print(f"[{name}] model loaded in {time.time() - t0:.1f}s", flush=True)
    for it in items:
        target = out / f"{it['id']}.wav"
        if target.exists():
            continue
        t1 = time.time()
        generate_audio(
            text=it["tts"], model=model, ref_audio=ref_audio, ref_text=ref_text if use_ref_text else None,
            output_path=str(out), file_prefix=it["id"], join_audio=True, verbose=False, lang_code="en",
        )
        # generate_audio names files <prefix>.wav when joined, <prefix>_000.wav otherwise
        for cand in (out / f"{it['id']}.wav", out / f"{it['id']}_000.wav"):
            if cand.exists() and cand != target:
                cand.rename(target)
        print(f"[{name}] {it['id']} done in {time.time() - t1:.1f}s", flush=True)
    print(f"[{name}] all done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
