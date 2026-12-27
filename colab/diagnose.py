"""Find out why the fine-tuned checkpoints don't follow the text (runs in Colab after training).

A  base model, voice-clone (x-vector) mode        -> does the untouched 0.6B speak the text here at all?
E  base weights + custom-voice slot (no training) -> does the custom-voice path itself work on 0.6B?
B  training loss of the untouched base model      -> is the training input format what the model expects?
C  which weights moved during training            -> NaN / blow-ups (8-bit Adam, fp16)?
D  trained weights in both modes                  -> is the damage in the weights or only in the speaker slot?

Usage: python diagnose.py [--ckpts 0,5]
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

LINES = [
    "Step two: in your view model, launch it in view model scope.",
    "Follow for more Android in one minute.",
]
OUT = "/content/out"
DATA = "/content/data"
SPK = "rabindra"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default="0,5")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel
    from safetensors.torch import load_file
    from transformers import pipeline

    base_path = snapshot_download("Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo",
                   torch_dtype=torch.float16, device="cuda:0")
    ref = f"{DATA}/ref.wav"

    def hear(wavs, sr):
        a = np.asarray(wavs[0], dtype=np.float32)
        if sr != 16000:
            import librosa
            a = librosa.resample(a, orig_sr=sr, target_sr=16000)
        t = asr({"raw": a, "sampling_rate": 16000})["text"].strip()
        return f"{len(wavs[0]) / sr:5.1f}s  {t[:120]}"

    def cap(text):
        return int(12.5 * max(5.0, 0.75 * len(text.split())))

    def load_base():
        return Qwen3TTSModel.from_pretrained(base_path, device_map="cuda:0", dtype=torch.float32,
                                             attn_implementation="sdpa")

    tts = load_base()
    m = tts.model
    print("tts_model_type:", m.tts_model_type, "| hidden", m.config.talker_config.hidden_size,
          "| text_hidden", getattr(m.config.talker_config, "text_hidden_size", "?"), flush=True)

    # ---- A: base, x-vector clone
    print("\nA  base model, voice clone (x-vector only)", flush=True)
    for t in LINES:
        try:
            w, sr = tts.generate_voice_clone(text=t, ref_audio=ref, x_vector_only_mode=True,
                                             non_streaming_mode=True, max_new_tokens=cap(t))
            print("   ", hear(w, sr), flush=True)
        except Exception as e:
            print("    ERROR", type(e).__name__, str(e)[:300], flush=True)

    # speaker embedding exactly as training computes it
    sys.path.insert(0, "/content/Qwen3-TTS/finetuning")
    from dataset import TTSDataset
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(base_path)
    rows = [json.loads(l) for l in open(f"{DATA}/train_codes.jsonl")][:8]
    ds = TTSDataset(rows, tts.processor, cfg)
    batch = ds.collate_fn([ds[i] for i in range(4)])
    batch = {k: v.to("cuda:0") for k, v in batch.items()}
    with torch.no_grad():
        spk = m.speaker_encoder(batch["ref_mels"][:1].to(m.dtype))

    # ---- E: base weights, custom-voice slot 3000 filled, no training
    print("\nE  base weights + custom-voice slot (untrained)", flush=True)
    orig_row = m.talker.model.codec_embedding.weight[3000].detach().clone()
    try:
        with torch.no_grad():
            m.talker.model.codec_embedding.weight[3000] = spk[0]
        m.config.talker_config.spk_id = {SPK: 3000}
        m.config.talker_config.spk_is_dialect = {SPK: False}
        m.tts_model_type = "custom_voice"
        for t in LINES:
            w, sr = tts.generate_custom_voice(text=t, speaker=SPK, max_new_tokens=cap(t))
            print("   ", hear(w, sr), flush=True)
    except Exception as e:
        print("    ERROR", type(e).__name__, str(e)[:300], flush=True)
    finally:
        with torch.no_grad():
            m.talker.model.codec_embedding.weight[3000] = orig_row
        m.tts_model_type = "base"

    # ---- B: training loss, base weights, exact training forward (with text_projection)
    def train_loss(model, autocast):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
            ii = batch["input_ids"]
            te = model.talker.text_projection(model.talker.model.text_embedding(ii[:, :, 0])) * batch["text_embedding_mask"]
            ce = model.talker.model.codec_embedding(ii[:, :, 1]) * batch["codec_embedding_mask"]
            sp = model.speaker_encoder(batch["ref_mels"].to(model.dtype)) if hasattr(model, "speaker_encoder") else spk.expand(ii.shape[0], -1)
            ce[:, 6, :] = sp
            x = te + ce
            for i in range(1, 16):
                x = x + model.talker.code_predictor.get_input_embeddings()[i - 1](batch["codec_ids"][:, :, i]) * batch["codec_mask"].unsqueeze(-1)
            o = model.talker(inputs_embeds=x[:, :-1], attention_mask=batch["attention_mask"][:, :-1],
                             labels=batch["codec_0_labels"][:, 1:], output_hidden_states=True)
            h = o.hidden_states[0][-1][batch["codec_mask"][:, :-1]]
            _, sub = model.talker.forward_sub_talker_finetune(batch["codec_ids"][batch["codec_mask"]], h)
            return o.loss.item(), sub.item(), o.loss.item() + 0.3 * sub.item()

    print("\nB  training loss on 4 real clips (talker CE, sub-talker CE, total) — random guess ~ ln(3072)=8.0", flush=True)
    for ac in (False, True):
        try:
            print(f"    base  fp16-autocast={ac}:", [round(v, 3) for v in train_loss(m, ac)], flush=True)
        except Exception as e:
            print("    ERROR", type(e).__name__, str(e)[:300], flush=True)

    base_sd = {k: v.detach().float().cpu() for k, v in m.state_dict().items()}

    for n in [int(x) for x in args.ckpts.split(",")]:
        ck = f"{OUT}/checkpoint-epoch-{n}"
        sd = load_file(f"{ck}/model.safetensors")
        # ---- C: weight changes
        print(f"\nC  epoch {n}: weights that moved most (relative L2 change)", flush=True)
        rel, bad = [], []
        for k, v in sd.items():
            v = v.float()
            if not torch.isfinite(v).all():
                bad.append(k)
            if k in base_sd and base_sd[k].shape == v.shape:
                b = base_sd[k]
                rel.append(((v - b).norm() / (b.norm() + 1e-8)).item() if k != "talker.model.codec_embedding.weight"
                           else ((v[:3000] - b[:3000]).norm() / (b[:3000].norm() + 1e-8)).item())
                rel[-1] = (rel[-1], k)
        rel.sort(reverse=True)
        print("    non-finite tensors:", bad[:10] or "none", flush=True)
        for r, k in rel[:10]:
            print(f"    {r:8.4f}  {k}", flush=True)
        print(f"    median change {np.median([r for r, _ in rel]):.5f} over {len(rel)} tensors", flush=True)
        missing = [k for k in base_sd if k not in sd and not k.startswith("speaker_encoder")]
        print("    keys in base but not in checkpoint:", missing[:5] or "none", flush=True)

        # ---- D: trained weights in both modes (speaker encoder kept from base)
        res = m.load_state_dict({k: v.to(base_sd[k].dtype) for k, v in sd.items() if k in base_sd}, strict=False)
        print(f"\nD  epoch {n} weights", flush=True)
        try:
            print("    loss (no autocast):", [round(v, 3) for v in train_loss(m, False)], flush=True)
        except Exception as e:
            print("    loss ERROR", type(e).__name__, str(e)[:200], flush=True)
        for t in LINES:
            try:
                w, sr = tts.generate_voice_clone(text=t, ref_audio=ref, x_vector_only_mode=True,
                                                 non_streaming_mode=True, max_new_tokens=cap(t))
                print("    clone :", hear(w, sr), flush=True)
            except Exception as e:
                print("    clone ERROR", type(e).__name__, str(e)[:200], flush=True)
        m.config.talker_config.spk_id = {SPK: 3000}
        m.config.talker_config.spk_is_dialect = {SPK: False}
        m.tts_model_type = "custom_voice"
        for t in LINES:
            try:
                w, sr = tts.generate_custom_voice(text=t, speaker=SPK, max_new_tokens=cap(t))
                print("    custom:", hear(w, sr), flush=True)
            except Exception as e:
                print("    custom ERROR", type(e).__name__, str(e)[:200], flush=True)
        m.tts_model_type = "base"
        m.load_state_dict({k: v.to("cuda:0") for k, v in base_sd.items()})
    print("\nDIAG DONE", flush=True)


if __name__ == "__main__":
    main()
