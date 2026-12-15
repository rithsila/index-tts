---
name: indextts-khmer-pipeline
description: >-
  Use when preparing Khmer speech datasets, extracting frozen features,
  fine-tuning IndexTTS-2.5 GPT (LoRA / full / v2 replay), or working on the
  Khmer v3 char tokenizer (km_tokens, vocab expand, shard re-tokenize,
  Stage A new-text-rows training, Vast.ai v3 pipeline).
---

# IndexTTS-2.5 Khmer Dataset & GPT Training Pipeline

Runs end-to-end Khmer data prep (`tools/prepare_khmer_dataset.py`) and two-stage GPT fine-tuning (`tools/finetune_khmer_gpt.py`) without modifying inference code.

## Reference Docs

- Current status, benchmarks & roadmap: [docs/KHMER_MODEL_STATUS.md](../../../docs/KHMER_MODEL_STATUS.md)
- Dubbing & standalone HTTP server guide: [docs/KHMER_DUBBING_GUIDE.md](../../../docs/KHMER_DUBBING_GUIDE.md)
- Accent, speed & decoder gate findings: [docs/KHMER_ACCENT_ANALYSIS.md](../../../docs/KHMER_ACCENT_ANALYSIS.md)
- Postponed v4 / v4-lite plan: [docs/KHMER_V4_PLAN.md](../../../docs/KHMER_V4_PLAN.md)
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

## v2 / v3 Runbooks & Serving

- v2 (frozen conditioning + 20% zh/en replay): [docs/KHMER_V2_TRAINING_RUNBOOK.md](../../../docs/KHMER_V2_TRAINING_RUNBOOK.md)
- v3 char tokenizer plan + decisions: [docs/KHMER_V3_TOKENIZER_PLAN.md](../../../docs/KHMER_V3_TOKENIZER_PLAN.md)
- v3 Vast.ai pipeline (resumable, 9 phases): `tools/run_khmer_v3_vast.sh` + [docs/KHMER_V3_TRAINING_RUNBOOK.md](../../../docs/KHMER_V3_TRAINING_RUNBOOK.md)
- Standalone dubbing HTTP server: `indextts/server.py` (`uv run indextts-server --host 127.0.0.1 --port 8766`, defaults to v3 config + greedy + space collapse for `km`)
- Eval with PASS/FAIL: `tools/eval_khmer_v2.py --stage verify|generate|all`

## Khmer v3 Char Tokenizer — Contracts

1. `indextts/utils/km_tokens.py`: 127 tokens (U+1780–U+17DD minus U+17B4/B5, + 35 `្`+consonant), ids **60509–60635**. **Never reorder.** `tests/test_km_tokens.py` pins the SHA256. To change it, add a new `KM_TOKENS_VERSION`.
2. Opt-in only: `get_tokenizer(..., khmer_char_tokens=cfg.gpt.get("khmer_char_tokens", False))`. When it is off, ids must stay byte-identical to v1/v2.
3. v3 checkpoints need `checkpoints_25/config_khmer_v3.yaml` (`number_text_tokens: 60636`, `khmer_char_tokens: true`). Loading v3 with `config.yaml` fails on shape.
4. `load_checkpoint(strict=False)` still fails on **shape** mismatch. After a vocab change, run `tools/expand_khmer_vocab.py`. The old extra row (index old_n) moves to the new last index. New rows = mean of the old byte-token rows.
5. Feature shards store `text_tokens`, which decode back to text. Use `tools/retokenize_khmer_shards.py` (no audio extraction). zh/en ids must not change.
6. Stage A: `train --train-only new-text-rows` (lr 1e-4). Only the new rows learn, and old rows are restored each step (bit-exact). Stage B: normal full fine-tune from the Stage A `gpt_best.pth`.

## Local Mac Smoke (17 GB RAM)

- Full GPT training on MPS at batch >= 4 uses about 17 GB and freezes the Mac. For a local smoke test, use **batch 1, 8 shortest km + 4 zh clips, 1 epoch** (it takes about 5 min, including the 3.3 GB saves). Real training runs on Vast.ai.
- After a smoke run, compare `gpt_best.pth` to the init checkpoint: old rows are equal, new rows changed, other tensors unchanged. Then delete the ckpt folder (about 11 GB).
