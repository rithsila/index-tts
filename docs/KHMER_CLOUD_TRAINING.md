# Phase 4: Cloud GPU Training Guide for Khmer (Simple English)

You do **not** need a GPU on your Mac. Do Phases 1–3 on Mac, then run these steps on a cloud NVIDIA GPU (**16 GB+ VRAM**, such as RTX 4090, L4, A10G, or T4).

---

## Step 1: Rent a Cloud GPU (RunPod / Vast.ai / Colab)
- Pick a PyTorch template with **CUDA** and **16 GB+ VRAM** (RTX 4090 or L4 is best; about $0.30–$0.70/hour).
- Give the machine at least **50 GB disk space**.

---

## Step 2: Clone Your Branch and Install Tools
Run these commands in the cloud terminal:
```bash
git clone -b feat/khmer-support <YOUR_REPO_URL> index-tts
cd index-tts
curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync
```

---

## Step 3: Download Base IndexTTS-2.5 Models
Download the official IndexTTS-2.5 model files into `checkpoints_25/`:
```bash
uv tool install "huggingface_hub[cli]"
hf download IndexTeam/IndexTTS-2.5 --local-dir checkpoints_25
```
Make sure `checkpoints_25/config.yaml`, `checkpoints_25/codec.pth`, and the GPT checkpoint listed in `config.yaml` are inside `checkpoints_25/`.

---

## Step 4: Prepare (or Upload) the Khmer Dataset
Either build the dataset right on the cloud machine:
```bash
uv run python tools/prepare_khmer_dataset.py --dataset openslr42
```
Or upload your Mac's `outputs/khmer_dataset/` folder (2,906 WAVs + `train.jsonl` + `val.jsonl`) to `outputs/khmer_dataset/` on the cloud GPU.

---

## Step 5: Extract Frozen Audio & Text Features (Once)
This step turns audio + Khmer text into `.pt` tensors so GPT training is fast and fits easily in 16 GB VRAM:
```bash
uv run python tools/finetune_khmer_gpt.py extract \
  --dataset-dir outputs/khmer_dataset \
  --features-dir outputs/khmer_features \
  --model-dir checkpoints_25
```

---

## Step 6: Fine-Tune Khmer GPT Weights

### Option A: Train on Your Own 12 GB GPU (RTX 3060, LoRA)
Use `--lora` so training fits comfortably in 12 GB VRAM (~5–8 GB used). `gpt_best.pth` is automatically merged and ready for `webui.py`:
```bash
uv run python tools/finetune_khmer_gpt.py train \
  --features-dir outputs/khmer_features \
  --output-dir outputs/khmer_gpt_ckpt \
  --model-dir checkpoints_25 \
  --lora --lora-r 16 --lora-alpha 32 \
  --epochs 20 --batch-size 2 --grad-accum 16 --lr 1e-4 --bf16
```

### Option B: Full Fine-Tune on 16–24 GB+ Cloud GPU
Run full fine-tuning (use `--bf16` on RTX 30xx/40xx/L4/A100 GPUs):
```bash
uv run python tools/finetune_khmer_gpt.py train \
  --features-dir outputs/khmer_features \
  --output-dir outputs/khmer_gpt_ckpt \
  --model-dir checkpoints_25 \
  --epochs 20 \
  --batch-size 8 \
  --grad-accum 4 \
  --lr 5e-5 \
  --bf16
```
Best weights save to `outputs/khmer_gpt_ckpt/gpt_best.pth`.

---

## Step 7: Test Your Khmer Voice in WebUI
1. Back up the original GPT file in `checkpoints_25/`, then copy `outputs/khmer_gpt_ckpt/gpt_best.pth` to the `gpt_checkpoint` filename shown in `checkpoints_25/config.yaml`.
2. Start WebUI:
   ```bash
   uv run --extra webui python webui.py --model_dir checkpoints_25
   ```
3. Pick **`KM`** in the language menu, upload a Khmer reference voice, and type Khmer text.
