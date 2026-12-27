"""Build the training zip for the Colab fine-tuning notebook.

Usage: python3 scripts/make_dataset.py [--sets quick,full1]
Reads data/recordings/<set>/*.wav + metadata.csv (Bluetooth/16 kHz sets are skipped), and writes
  data/dataset/wavs/<id>.wav    trimmed (silence + key clicks removed), mono, 24 kHz, 16-bit
  data/dataset/ref.wav          the chosen voice reference (reference B)
  data/dataset/train_raw.jsonl  {"audio": "wavs/<id>.wav", "text": <spoken text>, "ref_audio": "ref.wav"}
  data/dataset/twr-voice-data.zip  everything above, for Google Drive
Your recordings are personal biometric data: keep the zip private (your own Drive only).
"""
import json
import re
import subprocess
import sys
import wave
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "data/recordings"
OUT = ROOT / "data/dataset"
REF = ROOT / "data/reference/ref-b-48k.wav"  # chosen reference (round 2 winner)


def spoken(text: str) -> str:
    """Text as it was actually spoken: camelCase split (rememberSaveable → remember saveable), Name.IO → Name dot I O."""
    def ident(w):
        if not re.fullmatch(r"[A-Za-z]+", w) or not re.search(r"[a-z][A-Z]", w):
            return None
        s = re.sub(r"([a-z])([A-Z])", r"\1 \2", w)
        return re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s).lower()
    out = []
    for tok in re.split(r"(\s+)", text):
        d = re.fullmatch(r"([^A-Za-z]*)([A-Z][A-Za-z]+)\.([A-Z]{2,4})([^A-Za-z]*)", tok)
        if d:
            out.append(f"{d[1]}{ident(d[2]) or d[2]} dot {' '.join(d[3])}{d[4]}")
            continue
        m = re.fullmatch(r"([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)", tok)
        a = ident(m[2]) if m else None
        out.append(f"{m[1]}{a}{m[3]}" if a else tok)
    return "".join(out)


def read(path: Path):
    w = wave.open(str(path))
    sr = w.getframerate()
    a = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    return a, sr


def trim(a: np.ndarray, sr: int) -> np.ndarray:
    """Cut leading/trailing silence and isolated key clicks; keep 120 ms before and 150 ms after speech."""
    win = int(sr * 0.02)
    r = np.array([np.sqrt(np.mean(a[k:k + win] ** 2)) for k in range(0, len(a) - win, win)])
    act = np.where(r > np.percentile(r, 90) * 0.03)[0]
    runs, s, p = [], act[0], act[0]
    for x in act[1:]:
        if x - p > 12:
            runs.append((s, p))
            s = x
        p = x
    runs.append((s, p))
    runs = [ru for ru in runs if (ru[1] - ru[0]) * 0.02 > 0.25] or runs
    st = max(0, runs[0][0] * win - int(0.12 * sr))
    en = min(len(a), (runs[-1][1] + 1) * win + int(0.15 * sr))
    seg = a[st:en].copy()
    f = int(0.01 * sr)
    seg[:f] *= np.linspace(0, 1, f)
    seg[-f:] *= np.linspace(1, 0, f)
    return seg


def write24(seg: np.ndarray, sr: int, dest: Path):
    tmp = dest.with_suffix(".tmp.wav")
    w = wave.open(str(tmp), "wb")
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes((np.clip(seg, -1, 1) * 32767).astype("<i2").tobytes())
    w.close()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-ar", "24000", "-ac", "1", str(dest)], check=True)
    tmp.unlink()


def main():
    sets = sys.argv[sys.argv.index("--sets") + 1].split(",") if "--sets" in sys.argv else [d.name for d in sorted(REC.iterdir()) if d.is_dir()]
    (OUT / "wavs").mkdir(parents=True, exist_ok=True)
    rows, total = [], 0.0
    for set_name in sets:
        meta = REC / set_name / "metadata.csv"
        if not meta.exists():
            continue
        for line in meta.read_text().splitlines():
            if "|" not in line:
                continue
            pid, text = line.split("|", 1)
            a, sr = read(REC / set_name / f"{pid}.wav")
            if sr < 44100:
                print(f"skip {set_name}/{pid}: {sr} Hz (call-mode audio)")
                continue
            seg = trim(a, sr)
            total += len(seg) / sr
            write24(seg, sr, OUT / "wavs" / f"{pid}.wav")
            rows.append({"audio": f"wavs/{pid}.wav", "text": spoken(text.strip()), "ref_audio": "ref.wav"})
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(REF), "-ar", "24000", "-ac", "1", str(OUT / "ref.wav")], check=True)
    (OUT / "train_raw.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    zpath = OUT / "twr-voice-data.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(OUT / "train_raw.jsonl", "train_raw.jsonl")
        z.write(OUT / "ref.wav", "ref.wav")
        for r in rows:
            z.write(OUT / r["audio"], r["audio"])
    print(f"{len(rows)} clips, {total / 60:.1f} min of speech → {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
