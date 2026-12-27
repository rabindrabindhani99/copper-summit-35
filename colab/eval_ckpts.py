"""Score every fine-tuned checkpoint against the real recordings (runs in Colab after training).

Usage: python eval_ckpts.py [--out /content/out] [--data /content/data] [--speaker rabindra] [--ckpts 2,3,5]
For each checkpoint it voices 8 held-out sentences (never recorded for training) and measures:
  sim     speaker similarity to the real recordings (SpeechBrain ECAPA, independent of Qwen), cosine
  pron    Whisper transcript vs intended text (letters only, 1.0 = every word right)
  bands   long-term average spectrum vs real voice, dB difference per band (+ = clone louder there)
  f0      median pitch (Hz) and pitch spread (semitones, std) — monotone voices have a small spread
  rate    syllable-ish speed: words per second
The same numbers are computed for held-out real recordings, so "real vs real" shows the ceiling.
Writes <out>/eval/<ckpt>/<id>.wav and <out>/eval/report.json; prints a table.
"""
import argparse
import difflib
import glob
import json
import os
import re

import numpy as np
import soundfile as sf
import torch

SENTENCES = {
    "hook": "Does loading data freeze your Android app? Let's fix that with Kotlin coroutines.",
    "what": "A coroutine is a lightweight task that can pause and resume. When it pauses, the thread is not blocked, so your UI stays smooth.",
    "suspend": "Step one: make the function suspend, then use with context with Dispatchers dot I O to move blocking work off the main thread.",
    "launch": "Step two: in your view model, launch it in view model scope.",
    "resume": "Step three: when it resumes, you're back on the main thread, so just update the state.",
    "demo": "Watch. Blocking the main thread freezes the spinner, and Android skips frames. With a coroutine, it keeps spinning, and the data still loads.",
    "note": "Bonus: when the view model is cleared, view model scope cancels its coroutines. Cancellation is cooperative.",
    "cta": "Follow for more Android in one minute.",
}
BANDS = [(80, 300), (300, 1000), (1000, 3000), (3000, 6000), (6000, 11000)]
SR = 24000


def letters(t):
    return re.sub(r"[^a-z]", "", t.lower().replace("dot", ""))


def load(path, sr=SR):
    import librosa
    a, _ = librosa.load(path, sr=sr, mono=True)
    return a


def ltas_db(clips):
    """Long-term average spectrum (dB) on a common frequency grid, level-normalised."""
    import librosa
    spec = np.concatenate([np.abs(librosa.stft(a, n_fft=2048, hop_length=512)) ** 2 for a in clips], axis=1)
    p = spec.mean(axis=1)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    db = 10 * np.log10(p + 1e-12)
    band_db = [db[(freqs >= lo) & (freqs < hi)].mean() for lo, hi in BANDS]
    total = np.mean(band_db)
    return [b - total for b in band_db]


def pitch(clips):
    import librosa
    f0s = []
    for a in clips:
        f0, vflag, _ = librosa.pyin(a, fmin=60, fmax=400, sr=SR, frame_length=1024)
        f0s.append(f0[vflag & ~np.isnan(f0)])
    f0 = np.concatenate(f0s)
    semis = 12 * np.log2(f0 / np.median(f0))
    return float(np.median(f0)), float(np.std(semis))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/content/out")
    ap.add_argument("--data", default="/content/data")
    ap.add_argument("--speaker", default="rabindra")
    ap.add_argument("--ckpts", default="")
    args = ap.parse_args()

    from speechbrain.inference.speaker import EncoderClassifier
    from transformers import pipeline
    from qwen_tts import Qwen3TTSModel

    dev = "cuda:0"
    bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
    ecapa = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": dev},
                                           savedir="/content/ecapa")
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", device=dev,
                   torch_dtype=torch.float16)

    def emb(a):
        import librosa
        w = torch.tensor(librosa.resample(a, orig_sr=SR, target_sr=16000)).unsqueeze(0).to(dev)
        e = ecapa.encode_batch(w).squeeze().detach().cpu().numpy()
        return e / np.linalg.norm(e)

    real_paths = sorted(glob.glob(f"{args.data}/wavs/*.wav"))
    real = [load(p) for p in real_paths]
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(real))
    held, base = [real[i] for i in idx[:12]], [real[i] for i in idx[12:]]
    centroid = np.mean([emb(a) for a in base], axis=0)
    centroid /= np.linalg.norm(centroid)
    real_bands = ltas_db(base)
    real_f0, real_spread = pitch(base[:30])
    real_rate = None
    meta = {json.loads(l)["audio"].split("/")[-1]: json.loads(l)["text"] for l in open(f"{args.data}/train_raw.jsonl")}
    words = sum(len(meta[os.path.basename(real_paths[i])].split()) for i in idx[:12])
    real_rate = words / sum(len(a) / SR for a in held)

    def score(clips, texts=None):
        sims = [float(emb(a) @ centroid) for a in clips]
        bands = ltas_db(clips)
        f0, spread = pitch(clips)
        row = {"sim": float(np.mean(sims)), "sim_min": float(np.min(sims)),
               "bands_vs_real": [round(b - r, 1) for b, r in zip(bands, real_bands)],
               "f0": round(f0, 1), "spread": round(spread, 2)}
        if texts:
            prons, heard = [], []
            for a, t in zip(clips, texts):
                h = asr({"raw": a, "sampling_rate": SR})["text"]
                heard.append(h)
                prons.append(difflib.SequenceMatcher(None, letters(t), letters(h)).ratio())
            row["pron"] = float(np.mean(prons))
            row["pron_min"] = float(np.min(prons))
            row["rate"] = sum(len(t.split()) for t in texts) / sum(len(a) / SR for a in clips)
            row["heard"] = heard
        return row

    report = {"real": {**score(held), "f0_ref": round(real_f0, 1), "spread_ref": round(real_spread, 2),
                       "rate": float(real_rate)}, "bands": BANDS, "ckpts": {}}
    r = report["real"]
    print(f"REAL held-out | sim {r['sim']:.3f} | f0 {r['f0']} spread {r['spread']} | rate {r['rate']:.2f}", flush=True)
    ckpts = sorted(glob.glob(f"{args.out}/checkpoint-epoch-*"), key=lambda x: int(x.rsplit("-", 1)[1]))
    if args.ckpts:
        keep = {int(c) for c in args.ckpts.split(",")}
        ckpts = [c for c in ckpts if int(c.rsplit("-", 1)[1]) in keep]
    for ck in ckpts:
        name = os.path.basename(ck)
        tts = Qwen3TTSModel.from_pretrained(ck, device_map=dev, dtype=torch.bfloat16 if bf16 else torch.float32,
                                            attn_implementation="flash_attention_2" if bf16 else "sdpa")
        od = f"{args.out}/eval/{name}"
        os.makedirs(od, exist_ok=True)
        clips, runaway, tails = [], [], []
        for sid, text in SENTENCES.items():
            cap = int(12.5 * max(5.0, 0.75 * len(text.split())))  # codec runs at 12.5 tokens/s; ~2x normal length
            wavs, sr = tts.generate_custom_voice(text=text, speaker=args.speaker, max_new_tokens=cap)
            a = np.asarray(wavs[0], dtype=np.float32)
            if len(a) / sr >= 0.95 * cap / 12.5:
                runaway.append(sid)
            if sr != SR:
                import librosa
                a = librosa.resample(a, orig_sr=sr, target_sr=SR)
                sr = SR
            words = asr({"raw": a, "sampling_rate": SR}, return_timestamps="word")["chunks"]
            n = len(text.split())
            if words:
                kept = words[: n + 2]  # the sentence's words (+2 slack); anything after is run-on
                end = kept[-1]["timestamp"][1] or kept[-1]["timestamp"][0]
                a = a[: int(min(len(a) / SR, end + 0.25) * SR)]
            tails.append(round(len(a) / SR, 1))
            sf.write(f"{od}/{sid}.wav", a, SR)
            clips.append(a)
        report["ckpts"][name] = {**score(clips, list(SENTENCES.values())), "runaway": runaway, "trimmed_len": tails}
        c = report["ckpts"][name]
        print(f"{name} done | runaway {len(runaway)}/8 | sim {c['sim']:.3f} | pron {c['pron']:.3f} | f0 {c['f0']} spread {c['spread']} | rate {c['rate']:.2f} | bands {c['bands_vs_real']}", flush=True)
        for sid, h in zip(SENTENCES, c["heard"]):
            print(f"   {sid:8s} {h.strip()[:110]}", flush=True)
        del tts
        torch.cuda.empty_cache()
        json.dump(report, open(f"{args.out}/eval/report.json", "w"), indent=1, default=float)

    hdr = "band dB vs real: " + " ".join(f"{lo}-{hi}" for lo, hi in BANDS)
    r = report["real"]
    print(f"REAL (held-out)  sim {r['sim']:.3f}  f0 {r['f0']} Hz  spread {r['spread']} st  rate {r['rate']:.2f} w/s")
    print(hdr)
    for name, c in report["ckpts"].items():
        print(f"{name:20s} sim {c['sim']:.3f} (min {c['sim_min']:.3f})  pron {c['pron']:.3f} (min {c['pron_min']:.2f})  "
              f"f0 {c['f0']} Hz  spread {c['spread']} st  rate {c['rate']:.2f} w/s  bands {c['bands_vs_real']}  runaway {len(c['runaway'])}")


if __name__ == "__main__":
    main()
