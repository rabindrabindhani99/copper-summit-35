"""Patch Qwen3-TTS finetuning/sft_12hz.py (commit 022e286) so it trains the 0.6B model on a Colab T4.

1. text_projection: the 0.6B talker's text embeddings are 2048-wide and its hidden size is 1024. Inference runs them
   through talker.text_projection before adding the codec embeddings; the training script skipped that (it only works
   when both sizes match, as in 1.7B). Training now does the same as inference.
2. TensorBoard logging off: accelerate refuses log_with="tensorboard" without a logging_dir.
4. Loss alignment (measured with check_loss.py on the untouched base model; random guessing ~8.0):
   - the script passes labels that are already shifted to HF's causal-LM loss, which shifts them again, so the talker
     learned to predict frame t+2 and the sub-talker code group g+1 (base model: 10.1 / 10.3, i.e. worse than random);
   - the sub-talker got the talker hidden state of the frame itself (which already saw that frame's codes); inference
     gives it the hidden state that predicted the frame, one position earlier.
   Fixed: talker 1.73, sub-talker 5.27 on the base model. The sub-talker runs in fp32 (fp16 autocast made it NaN).
5. SAVE_EVERY=N (env) saves a checkpoint every N epochs and after the last one; each save takes minutes on Colab.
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
    # checkpoints are made by copying MODEL_PATH as a folder; a Hub id ("Qwen/...") isn't one -> resolve to the local snapshot
    ("    MODEL_PATH = args.init_model_path\n",
     "    MODEL_PATH = args.init_model_path\n"
     "    if not os.path.isdir(MODEL_PATH):\n"
     "        from huggingface_hub import snapshot_download\n"
     "        MODEL_PATH = snapshot_download(MODEL_PATH)\n"),
    # 4. loss alignment
    ("                    labels=codec_0_labels[:, 1:],\n", ""),
    ("talker_hidden_states = hidden_states[codec_mask[:, :-1]]",
     "talker_hidden_states = hidden_states[codec_mask[:, 1:]]"),
    ("                sub_talker_logits, sub_talker_loss = model.talker.forward_sub_talker_finetune(talker_codec_ids, talker_hidden_states)\n"
     "\n"
     "                loss = outputs.loss + 0.3 * sub_talker_loss\n",
     "                with torch.autocast(\"cuda\", enabled=False):\n"
     "                    sub_talker_logits, _ = model.talker.forward_sub_talker_finetune(talker_codec_ids, talker_hidden_states.float())\n"
     "                talker_loss = torch.nn.functional.cross_entropy(outputs.logits.float().flatten(0, 1), codec_0_labels[:, 1:].flatten(), ignore_index=-100)\n"
     "                sub_talker_loss = torch.nn.functional.cross_entropy(sub_talker_logits.float().flatten(0, 1), talker_codec_ids[:, 1:].flatten())\n"
     "                loss = talker_loss + 0.3 * sub_talker_loss\n"),
    ('Loss: {loss.item():.4f}")',
     'Loss: {loss.item():.4f} (talker {talker_loss.item():.3f}, sub {sub_talker_loss.item():.3f})")'),
    # 5. save every N epochs
    ("        if accelerator.is_main_process:\n            output_dir",
     "        if accelerator.is_main_process and ((epoch + 1) % int(os.environ.get(\"SAVE_EVERY\", \"1\")) == 0 or epoch == num_epochs - 1):\n            output_dir"),
]
bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability()[0] >= 8
if not bf16:
    fixes += [
        ('mixed_precision="bf16"', 'mixed_precision="fp16"'),
        ("torch_dtype=torch.bfloat16", "torch_dtype=torch.float32"),
        ('attn_implementation="flash_attention_2"', 'attn_implementation="sdpa"'),
        # fp32 weights + grads + AdamW states ≈ 14.5 GB = the whole T4. 8-bit AdamW (bitsandbytes) cuts the optimizer
        # states ~4x; the speaker encoder is only used with .detach(), so freeze it and leave it out of the optimizer.
        ("from torch.optim import AdamW", "from bitsandbytes.optim import AdamW8bit as AdamW"),
        ("    optimizer = AdamW(qwen3tts.model.parameters(), lr=args.lr, weight_decay=0.01)",
         "    qwen3tts.model.speaker_encoder.requires_grad_(False)\n"
         "    optimizer = AdamW([p for p in qwen3tts.model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)"),
    ]
for old, new in fixes:
    if new and new in s:  # already applied (some fixes keep the old text as a prefix)
        print("already ok:", new.strip()[:70])
    elif old in s:
        s = s.replace(old, new)
        print("patched:  ", old[:70])
    elif (new and new in s) or not new:
        print("already ok:", (new or "removed " + old)[:70])
    else:
        print("NOT FOUND: ", old[:70])
open(PATH, "w").write(s)
