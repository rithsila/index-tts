# Khmer Training Guide for RTX 3060 12 GB (Remote via SSH)

This guide shows how to train IndexTTS-2.5 on your **2,906 Khmer clips** (`outputs/khmer_dataset/`, 2.72 hours from OpenSLR-42) using your **local RTX 3060 12 GB PC** from your Mac.

- **VRAM used:** ~5–8 GB (`--lora --bf16`, no QLoRA needed)
- **Total time:** ~50–85 minutes
- **Result:** Merged `gpt_best.pth` ready for `webui.py` (`KM`)

---

## Before You Start (1–2 min)

On your **Mac**, replace `<USER>` and `<RTX3060_IP>` in all commands below, then verify SSH and GPU access:
```bash
ssh <USER>@<RTX3060_IP> "nvidia-smi"
```
Make sure `RTX 3060` (12 GB) shows up with CUDA drivers installed.

---

## Step 1: Clone & Install on RTX 3060 PC (5–10 min)

Run on the **RTX 3060 PC** (via SSH):
```bash
ssh <USER>@<RTX3060_IP>
git clone -b feat/khmer-support https://github.com/rithsila/index-tts.git
cd index-tts
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env
uv sync --extra webui
```

---

## Step 2: Copy Your Prepared Dataset from Mac (1–2 min)

Run this in a **Mac terminal** inside `/Users/rithsila/orca/index-tts`:
```bash
rsync -avz --progress outputs/khmer_dataset/ <USER>@<RTX3060_IP>:~/index-tts/outputs/khmer_dataset/
```
Verify on the RTX 3060 PC:
```bash
wc -l ~/index-tts/outputs/khmer_dataset/train.jsonl ~/index-tts/outputs/khmer_dataset/val.jsonl
```
You should see `2761` (`train.jsonl`) and `145` (`val.jsonl`).

---

## Step 3: Download Base IndexTTS-2.5 Checkpoints (5–10 min)

Run on the **RTX 3060 PC** inside `~/index-tts`:
```bash
uv tool install "huggingface_hub[cli]"
hf download IndexTeam/IndexTTS-2.5 --local-dir checkpoints_25
```
Check that `checkpoints_25/config.yaml` and `checkpoints_25/codec.pth` exist:
```bash
ls -lh checkpoints_25/
```

---

## Step 4: Extract Frozen Audio & Text Features (3–5 min)

Run once on the **RTX 3060 PC** inside `~/index-tts`. This saves `.pt` tensors to disk so `w2v-bert` and `codec` do not stay in GPU memory during training:
```bash
uv run python tools/finetune_khmer_gpt.py extract \
  --dataset-dir outputs/khmer_dataset \
  --features-dir outputs/khmer_features \
  --model-dir checkpoints_25
```

---

## Step 5: Train Khmer LoRA on RTX 3060 (30–60 min)

Start a `tmux` session on the **RTX 3060 PC** so training keeps running even if SSH drops:
```bash
tmux new -s khmer_train
cd ~/index-tts
uv run python tools/finetune_khmer_gpt.py train \
  --features-dir outputs/khmer_features \
  --output-dir outputs/khmer_gpt_ckpt \
  --model-dir checkpoints_25 \
  --lora --lora-r 16 --lora-alpha 32 \
  --epochs 20 --batch-size 2 --grad-accum 16 --lr 1e-4 --bf16
```
Useful `tmux` keys:
- Detach safely (leave running): press `Ctrl+B`, then `D`
- Re-attach later: `tmux attach -t khmer_train`

When training finishes, the best checkpoint is automatically merged and saved to `outputs/khmer_gpt_ckpt/gpt_best.pth`.

---

## Step 6: Test Your Khmer Voice in WebUI (2–3 min)

1. On the **RTX 3060 PC**, check the `gpt_checkpoint` filename inside `checkpoints_25/config.yaml`, back up the original file, and copy your trained file:
   ```bash
   grep gpt_checkpoint checkpoints_25/config.yaml
   cp checkpoints_25/<GPT_FILENAME> checkpoints_25/<GPT_FILENAME>.bak
   cp outputs/khmer_gpt_ckpt/gpt_best.pth checkpoints_25/<GPT_FILENAME>
   ```
2. Start WebUI on the **RTX 3060 PC**:
   ```bash
   uv run --extra webui python webui.py --model_dir checkpoints_25 --host 127.0.0.1 --port 7860
   ```
3. On your **Mac**, forward port `7860` and open `http://127.0.0.1:7860` in your browser:
   ```bash
   ssh -N -L 7860:127.0.0.1:7860 <USER>@<RTX3060_IP>
   ```
4. Pick **`KM`** in the language menu, upload a Khmer reference audio clip from `outputs/khmer_dataset/wavs/`, and test Khmer text.

---

## Troubleshooting

| Problem | Fix |
| :--- | :--- |
| Out of memory (`CUDA out of memory`) | Change `--batch-size 2 --grad-accum 16` to `--batch-size 1 --grad-accum 32` |
| SSH disconnected mid-training | Reconnect and run `tmux attach -t khmer_train` |
| `uv: command not found` | Run `export PATH="$HOME/.local/bin:$PATH"` |
| `bf16` error on older CUDA driver | Remove `--bf16` and use `--batch-size 1 --grad-accum 32` |
| Voice sounds too uniform / male-only | Add Google FLEURS (`--dataset fleurs`) and re-run Steps 4–5 |
