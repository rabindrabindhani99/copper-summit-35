"""Patch Qwen3-TTS finetuning/sft_12hz.py (commit 022e286) so it trains the 0.6B model on a Colab T4.

1. text_projection: the 0.6B talker's text embeddings are 2048-wide and its hidden size is 1024. Inference runs them
   through talker.text_projection before adding the codec embeddings; the training script skipped that (it only works
   when both sizes match, as in 1.7B). Training now does the same as inference.
2. TensorBoard logging off: accelerate refuses log_with="tensorboard" without a logging_dir.
3. On GPUs without bf16 (T4, compute capability 7.5): fp32 weights + fp16 mixed precision, PyTorch SDPA attention
   instead of flash-attention 2.
Safe to run more than once.
"""
import sys

import torch

PATH = sys.argv[1] if len(sys.argv) > 1 else "/content/Qwen3-TTS/finetuning/sft_12hz.py"
s = open(PATH).read()
fixes = [
    ("input_text_embedding = model.talker.model.text_embedding(input_text_ids) * text_embedding_mask",
     "input_text_embedding = model.talker.text_projection(model.talker.model.text_embedding(input_text_ids)) * text_embedding_mask"),
    (', log_with="tensorboard"', ""),
]
bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
if not bf16:
    fixes += [
        ('mixed_precision="bf16"', 'mixed_precision="fp16"'),
        ("torch_dtype=torch.bfloat16", "torch_dtype=torch.float32"),
        ('attn_implementation="flash_attention_2"', 'attn_implementation="sdpa"'),
    ]
for old, new in fixes:
    if old in s:
        s = s.replace(old, new)
        print("patched:  ", old[:70])
    elif (new and new in s) or not new:
        print("already ok:", (new or "removed " + old)[:70])
    else:
        print("NOT FOUND: ", old[:70])
open(PATH, "w").write(s)
