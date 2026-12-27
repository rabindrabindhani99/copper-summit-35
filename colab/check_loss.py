"""Measure the training losses of the untouched base model with the corrected alignment.

The upstream script passes already-shifted labels to HF's causal-LM loss, which shifts them again
(talker learns frame t+2; sub-talker learns code group g+1). It also pairs each frame with the talker
hidden state of that same frame, while inference uses the hidden state that predicted it (one earlier).
A pretrained model should score low on the correct alignment and high on the wrong ones.
"""
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "/content/Qwen3-TTS/finetuning")


def main():
    from huggingface_hub import snapshot_download
    from qwen_tts import Qwen3TTSModel
    from transformers import AutoConfig
    from dataset import TTSDataset

    path = snapshot_download("Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    tts = Qwen3TTSModel.from_pretrained(path, device_map="cuda:0", dtype=torch.float32, attn_implementation="sdpa")
    m = tts.model
    cfg = AutoConfig.from_pretrained(path)
    rows = [json.loads(l) for l in open("/content/data/train_codes.jsonl")][:16]
    ds = TTSDataset(rows, tts.processor, cfg)
    res = {k: [] for k in ["talker_upstream", "talker_fixed", "sub_upstream", "sub_fixed_align_only", "sub_fixed_shift_only", "sub_fixed_both"]}
    for s in range(0, 16, 4):
        b = {k: v.to("cuda:0") for k, v in ds.collate_fn([ds[i] for i in range(s, s + 4)]).items()}
        with torch.no_grad():
            ii = b["input_ids"]
            x = m.talker.text_projection(m.talker.model.text_embedding(ii[:, :, 0])) * b["text_embedding_mask"]
            ce = m.talker.model.codec_embedding(ii[:, :, 1]) * b["codec_embedding_mask"]
            ce[:, 6, :] = m.speaker_encoder(b["ref_mels"])
            x = x + ce
            for i in range(1, 16):
                x = x + m.talker.code_predictor.get_input_embeddings()[i - 1](b["codec_ids"][:, :, i]) * b["codec_mask"].unsqueeze(-1)
            o = m.talker(inputs_embeds=x[:, :-1], attention_mask=b["attention_mask"][:, :-1],
                         labels=b["codec_0_labels"][:, 1:], output_hidden_states=True)
            res["talker_upstream"].append(o.loss.item())
            lg = o.logits.float()
            res["talker_fixed"].append(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), b["codec_0_labels"][:, 1:].reshape(-1), ignore_index=-100).item())
            h = o.hidden_states[0][-1]
            codes = b["codec_ids"][b["codec_mask"]]
            for name, mask in [("same", b["codec_mask"][:, :-1]), ("prev", b["codec_mask"][:, 1:])]:
                sl, sloss = m.talker.forward_sub_talker_finetune(codes, h[mask])
                fixed = F.cross_entropy(sl.float().reshape(-1, sl.shape[-1]), codes[:, 1:].reshape(-1)).item()
                if name == "same":
                    res["sub_upstream"].append(sloss.item()); res["sub_fixed_shift_only"].append(fixed)
                else:
                    res["sub_fixed_align_only"].append(sloss.item()); res["sub_fixed_both"].append(fixed)
    print("\nBASE MODEL LOSSES (random guess ~ 8.0; a pretrained model on its own format should be low)")
    for k, v in res.items():
        print(f"  {k:22s} {sum(v) / len(v):.3f}")


if __name__ == "__main__":
    main()
