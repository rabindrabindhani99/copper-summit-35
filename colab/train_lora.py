"""Fine-tune Qwen3-TTS 1.7B Base on one speaker on a free Colab T4 (15 GB) with LoRA.

Full fine-tuning of 1.7B needs ~25 GB (fp32 weights + grads + optimizer). Here:
  - talker transformer (28 layers): frozen fp32, LoRA adapters (rank --rank) on every attention/MLP projection
  - code predictor + codec head: trained fully (small)
  - text embedding / projection, codec embedding, speaker encoder: frozen
Everything runs in fp32 (no fp16 overflow/NaN; the T4 is fast enough for 10 minutes of audio).
Training objective = upstream sft_12hz.py with the alignment fixes from patch_sft.py (see check_loss.py).
Checkpoints have the LoRA merged in and are saved in bf16 in the same layout as sft_12hz.py, so they load with
Qwen3TTSModel.from_pretrained(ckpt).generate_custom_voice(text, speaker) and with eval_ckpts.py.

Usage: python train_lora.py --train_jsonl /content/data/train_codes.jsonl --out /content/out17 [--epochs 10]
"""
import argparse
import json
import math
import os
import shutil
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/content/Qwen3-TTS/finetuning")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        dev = base.weight.device
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=dev))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=dev))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B) * self.scale

    def merged_weight(self):
        return self.base.weight + (self.B @ self.A) * self.scale


def add_lora(talker_layers, r, alpha):
    wrapped = {}
    for li, layer in enumerate(talker_layers):
        for parent_name in ("self_attn", "mlp"):
            parent = getattr(layer, parent_name)
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.Linear):
                    lora = LoRALinear(child, r, alpha)
                    setattr(parent, name, lora)
                    wrapped[f"talker.model.layers.{li}.{parent_name}.{name}"] = lora
    return wrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    ap.add_argument("--train_jsonl", default="/content/data/train_codes.jsonl")
    ap.add_argument("--out", default="/content/out17")
    ap.add_argument("--speaker", default="rabindra")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--no_grad_ckpt", action="store_true", help="store activations instead of recomputing (needs more memory)")
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4, help="LoRA adapters")
    ap.add_argument("--lr_full", type=float, default=1e-5, help="code predictor + codec head")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel
    from safetensors.torch import save_file
    from torch.utils.data import DataLoader
    from transformers import AutoConfig
    from dataset import TTSDataset

    torch.manual_seed(0)
    path = args.base if os.path.isdir(args.base) else snapshot_download(args.base)
    tts = Qwen3TTSModel.from_pretrained(path, device_map="cuda:0", dtype=torch.float32, attn_implementation="sdpa")
    model = tts.model
    talker = model.talker
    cfg = AutoConfig.from_pretrained(path)

    rows = [json.loads(l) for l in open(args.train_jsonl)]
    ds = TTSDataset(rows, tts.processor, cfg)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=ds.collate_fn)

    # speaker embedding of the (shared) reference clip, as sft_12hz.py does on its first batch
    with torch.no_grad():
        spk = model.speaker_encoder(ds[0]["ref_mel"].to("cuda:0")).detach()  # (1, hidden)
    model.speaker_encoder.to("cpu")
    torch.cuda.empty_cache()

    model.requires_grad_(False)
    loras = add_lora(talker.model.layers, args.rank, args.rank)
    if not args.no_grad_ckpt:
        # recompute each layer's activations during backward instead of keeping them (state_dict keys unchanged)
        from torch.utils.checkpoint import checkpoint
        for layer in talker.model.layers:
            layer.forward = (lambda f: lambda *a, **k: checkpoint(f, *a, use_reentrant=False, **k))(layer.forward)
    full = list(talker.code_predictor.parameters()) + list(talker.codec_head.parameters())
    for p in full:
        p.requires_grad_(True)
    lora_params = [p for m in loras.values() for p in (m.A, m.B)]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": args.lr},
                             {"params": full, "lr": args.lr_full}], weight_decay=0.01)
    n_lora = sum(p.numel() for p in lora_params) / 1e6
    n_full = sum(p.numel() for p in full) / 1e6
    print(f"LoRA layers {len(loras)} ({n_lora:.1f}M params), full-trained {n_full:.1f}M params, "
          f"{len(rows)} clips, {len(dl)} steps/epoch", flush=True)

    model.train()
    step_total = 0
    for epoch in range(args.epochs):
        for step, b in enumerate(dl):
            b = {k: v.to("cuda:0") for k, v in b.items()}
            ii = b["input_ids"]
            x = talker.text_projection(talker.model.text_embedding(ii[:, :, 0])) * b["text_embedding_mask"]
            ce = talker.model.codec_embedding(ii[:, :, 1]) * b["codec_embedding_mask"]
            ce[:, 6, :] = spk
            x = x + ce
            for i in range(1, 16):
                x = x + talker.code_predictor.get_input_embeddings()[i - 1](b["codec_ids"][:, :, i]) * b["codec_mask"].unsqueeze(-1)
            o = talker(inputs_embeds=x[:, :-1], attention_mask=b["attention_mask"][:, :-1], output_hidden_states=True, use_cache=False)
            talker_loss = F.cross_entropy(o.logits.flatten(0, 1), b["codec_0_labels"][:, 1:].flatten(), ignore_index=-100)
            h = o.hidden_states[0][-1][b["codec_mask"][:, 1:]]  # hidden state that predicted each frame
            codes = b["codec_ids"][b["codec_mask"]]
            sub_logits, _ = talker.forward_sub_talker_finetune(codes, h)
            sub_loss = F.cross_entropy(sub_logits.flatten(0, 1), codes[:, 1:].flatten())
            loss = talker_loss + 0.3 * sub_loss
            (loss / args.accum).backward()
            if (step + 1) % args.accum == 0 or step == len(dl) - 1:
                torch.nn.utils.clip_grad_norm_(lora_params + full, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            if step % 10 == 0:
                mem = torch.cuda.max_memory_allocated() / 2**30
                print(f"Epoch {epoch} | Step {step} | Loss: {loss.item():.4f} (talker {talker_loss.item():.3f}, "
                      f"sub {sub_loss.item():.3f}) | peak GPU {mem:.1f} GB", flush=True)
            step_total += 1

        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            out_dir = os.path.join(args.out, f"checkpoint-epoch-{epoch}")
            # skip only the top-level weights (rewritten below); speech_tokenizer/model.safetensors must be copied
            shutil.copytree(path, out_dir, dirs_exist_ok=True,
                            ignore=lambda d, names: ["model.safetensors"] if os.path.samefile(d, path) else [])
            c = json.load(open(os.path.join(path, "config.json")))
            c["tts_model_type"] = "custom_voice"
            c["talker_config"]["spk_id"] = {args.speaker: 3000}
            c["talker_config"]["spk_is_dialect"] = {args.speaker: False}
            json.dump(c, open(os.path.join(out_dir, "config.json"), "w"), indent=2, ensure_ascii=False)
            sd = {}
            with torch.no_grad():
                renamed = {}
                for name in loras:
                    renamed[f"{name}.base.weight"] = None
                    renamed[f"{name}.base.bias"] = f"{name}.bias"
                for k, v in model.state_dict().items():
                    if k.startswith("speaker_encoder") or k.endswith(".A") or k.endswith(".B") or k in renamed and renamed[k] is None:
                        continue
                    sd[renamed.get(k, k)] = v.detach().to("cpu", torch.bfloat16).contiguous()
                for name, m in loras.items():
                    sd[f"{name}.weight"] = m.merged_weight().detach().to("cpu", torch.bfloat16).contiguous()
                sd["talker.model.codec_embedding.weight"][3000] = spk[0].to("cpu", torch.bfloat16)
            save_file(sd, os.path.join(out_dir, "model.safetensors"))
            del sd
            print(f"saved {out_dir}", flush=True)


if __name__ == "__main__":
    main()
