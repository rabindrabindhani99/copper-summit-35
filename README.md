# copper-summit-35

Small toolkit: record a speaker dataset in the browser, compare zero-shot clones, and fine-tune
Qwen3-TTS 0.6B (Apache-2.0) on Google Colab. **No audio is stored in this repository** — recordings,
references, datasets and trained models live in the git-ignored `data/` folder and in private storage.

| Folder | What |
|---|---|
| `studio/` | `npm run studio` → http://localhost:5178 — recording page (retry / play / mic check) and `/compare` rating page |
| `clone/` | Apple-Silicon (MLX) tools: `compare.py` (zero-shot takes), `best_of.py` (3 takes → Whisper pronunciation check + speaker similarity) |
| `scripts/make_dataset.py` | trims recordings → 24 kHz clips + `train_raw.jsonl` → `data/dataset/twr-voice-data.zip` |
| `colab/train.ipynb` | Colab notebook: official Qwen3-TTS single-speaker fine-tune (patched for T4), listen per epoch, save to private Drive, wipe the machine |

Setup (Mac): `python3.13 -m venv .venv && .venv/bin/pip install -r clone/requirements.txt`

Open the notebook in Colab: https://colab.research.google.com/github/rabindrabindhani99/copper-summit-35/blob/main/colab/train.ipynb
