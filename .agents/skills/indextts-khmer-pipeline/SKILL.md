---
name: indextts-khmer-pipeline
description: >-
  Use when preparing Khmer speech datasets (OpenSLR-42, Google FLEURS km_kh,
  Common Voice or local TSV), extracting frozen acoustic/text features, or
  fine-tuning IndexTTS-2.5 GPT with 12 GB LoRA or full fine-tuning.
---

# IndexTTS-2.5 Khmer Dataset & GPT Training Pipeline

Runs end-to-end Khmer data prep (`tools/prepare_khmer_dataset.py`) and two-stage GPT fine-tuning (`tools/finetune_khmer_gpt.py`) without modifying inference code.

## Reference Docs

- Local/Remote RTX 3060 12 GB guide: [docs/KHMER_RTX3060_GUIDE.md](../../../docs/KHMER_RTX3060_GUIDE.md)
- Cloud GPU guide (RunPod / Vast.ai / Colab): [docs/KHMER_CLOUD_TRAINING.md](../../../docs/KHMER_CLOUD_TRAINING.md)
- Roadmap & language map: [docs/KHMER_DEV_GUIDE.md](../../../docs/KHMER_DEV_GUIDE.md)

## Steps

1. **Prepare clean 22050 Hz Khmer audio + normalized manifests (`outputs/khmer_dataset/`):**
   - OpenSLR-42 (~2.72h):
     ```bash
     uv run python tools/prepare_khmer_dataset.py --dataset openslr42
     ```
   - Google FLEURS `km_kh`:
     ```bash
     uv run --with datasets python tools/prepare_khmer_dataset.py --dataset fleurs --output-dir outputs/khmer_fleurs
     ```
   - Local / Common Voice `validated.tsv`:
     ```bash
     uv run python tools/prepare_khmer_dataset.py --dataset local --input-dir <FOLDER>
     ```
   - Use `--limit 20` first to test a source quickly.

2. **Extract frozen features once (`outputs/khmer_features/`):**
   Requires `checkpoints_25/` (`config.yaml`, `codec.pth`, `hf_cache/w2v-bert-2.0`, `hf_cache/campplus_cn_common.bin`).
   ```bash
   uv run python tools/finetune_khmer_gpt.py extract \
     --dataset-dir outputs/khmer_dataset \
     --features-dir outputs/khmer_features \
     --model-dir checkpoints_25
   ```

3. **Fine-tune `UnifiedVoice` GPT (`outputs/khmer_gpt_ckpt/gpt_best.pth`):**
   - **12 GB GPU (RTX 3060 LoRA, ~5–8 GB VRAM):**
     ```bash
     uv run python tools/finetune_khmer_gpt.py train \
       --features-dir outputs/khmer_features \
       --output-dir outputs/khmer_gpt_ckpt \
       --model-dir checkpoints_25 \
       --lora --lora-r 16 --lora-alpha 32 \
       --epochs 20 --batch-size 2 --grad-accum 16 --lr 1e-4 --bf16
     ```
   - **16–24 GB+ GPU (full fine-tune):** drop `--lora`, use `--batch-size 8 --grad-accum 4 --lr 5e-5 --bf16`.
   - `save_gpt_checkpoint()` merges `LoRAConv1D` adapters back into `Conv1D` weights automatically so `gpt_best.pth` drops straight into `checkpoints_25/` for `webui.py`.

## Validation

Run offline CPU tests for dataset prep and LoRA/GPT training:
```bash
uv run --extra test pytest tests/test_prepare_khmer_dataset.py tests/test_finetune_khmer_gpt.py -v
```
