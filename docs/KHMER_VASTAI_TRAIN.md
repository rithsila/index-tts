# Khmer LoRA Training on Vast.ai (RTX 5090)

**Budget:** **$10 is plenty.** One full 10-epoch run costs **~$2.50–$3.50** (about 3–4.5 hours at ~$0.50/hr).

---

## Step 1: Rent the GPU on Vast.ai (2 min)

1. Add **$10** credit.
2. Click **Select Template** -> choose **PyTorch (Vast)**.
3. Filter: **On-Demand**, **1x RTX 5090** (32 GB VRAM).
   - Pick a verified host with **>= 80 GB disk** and **>= 98% reliability** (~$0.47–$0.60/hr).
4. Click **Rent**, then go to **Instances** and wait ~1–2 minutes until it says **Open / Connect**.
5. Click **Connect** and copy the **SSH command** (looks like `ssh -p 12345 root@1.2.3.4 -L 8080:localhost:8080`).

---

## Step 2: Pack Files on Windows PC (5 min)

On your Windows PC (`C:\Users\$\index-tts`), pack `checkpoints_25` and `outputs/khmer_features_v3` into `.tar` files so upload is fast:

```powershell
tar -cf checkpoints_25.tar checkpoints_25
tar -cf khmer_features_v3.tar outputs\khmer_features_v3
```

---

## Step 3: Upload Files to Vast.ai (10–15 min)

Replace `PORT` and `HOST` with your Vast.ai SSH port and IP:

```powershell
scp -P PORT checkpoints_25.tar khmer_features_v3.tar root@HOST:/root/
```

---

## Step 4: Setup on Vast.ai (3 min)

SSH into your Vast.ai machine:

```bash
ssh -p PORT root@HOST
```

Run these commands inside Vast.ai:

```bash
# 1. Install uv and tmux
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
apt-get update && apt-get install -y tmux

# 2. Clone repo on feat/khmer-support
git clone -b feat/khmer-support https://github.com/Rithsila/index-tts.git
cd index-tts

# 3. Unpack checkpoints and features
tar -xf /root/checkpoints_25.tar -C .
tar -xf /root/khmer_features_v3.tar -C .

# 4. Install Python dependencies
uv sync
```

---

## Step 5: Start Training in `tmux` (3–4.5 hours)

Start a `tmux` session so training keeps running even if your internet disconnects:

```bash
tmux new -s train
```

Run training (uses `--batch-size 16` and `--num-workers 4` for 32 GB RTX 5090):

```bash
uv run python tools/finetune_khmer_gpt.py train \
  --features-dir outputs/khmer_features_v3 \
  --output-dir outputs/khmer_gpt_ckpt_v4 \
  --model-dir checkpoints_25 \
  --lora --bf16 --epochs 10 \
  --batch-size 16 --grad-accum 1 --num-workers 4
```

- **Detach `tmux` safely:** press `Ctrl+B`, then `D`.
- **Re-attach later:** `tmux attach -t train`.

---

## Step 6: Download Result & Stop Billing (2 min)

When Epoch 10 finishes, download `gpt_best.pth` to your Windows PC:

```powershell
mkdir outputs\khmer_gpt_ckpt_v4 -Force
scp -P PORT root@HOST:/root/index-tts/outputs/khmer_gpt_ckpt_v4/gpt_best.pth outputs\khmer_gpt_ckpt_v4\
```

**IMPORTANT:** Go to Vast.ai -> **Instances** -> click **Destroy** (trash icon) so you stop paying immediately.

---

## Step 7: Test Khmer Voice on Windows PC (2 min)

```powershell
uv run python -X utf8 tools/test_all_languages.py --model-dir checkpoints_25 --gpt-ckpt outputs/khmer_gpt_ckpt_v4/gpt_best.pth --langs km --prompt outputs\khmer_fleurs\wavs\fleurs_test_1664.wav --output-dir outputs/lang_test_km_v4 --bf16
```
