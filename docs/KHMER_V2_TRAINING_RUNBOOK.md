# IndexTTS-2.5 Khmer v2 — Vast.ai Training Runbook

Copy-paste guide to train Khmer v2 cleanly on **1x RTX 5090 (32 GB)** without hitting the v1 bugs.

## Target & Budget Summary

| Item | Value |
| :--- | :--- |
| **Total Data** | ~370h (`~212h` NXKMER + `~57h` OpenSLR-42/FLEURS + `~50h` ZH replay + `~50h` EN replay) |
| **GPU Instance** | `1x RTX 5090` (32 GB VRAM), `>= 100 GB` container disk, Ubuntu 22.04/24.04 + CUDA |
| **Starting Weights** | **ORIGINAL** `IndexTeam/IndexTTS-2.5/gpt.pth` (never v1 `gpt_best.pth`) |
| **Pre-Flight Smoke Gate** | ~15 min (`~$0.25`) — must pass before running full extraction/training |
| **Stage 1 Estimated Cost** | ~`$12–$18` total (~3–4h feature extraction + ~16–22h training) |

> [!IMPORTANT]
> **Always start v2 from ORIGINAL base `IndexTeam/IndexTTS-2.5/gpt.pth`.**
> Do **not** resume from v1 `gpt_best.pth` — v1 already shifted `spk_emb_proj` and `emo_*` layers away from `feat1.pt`.

---

## Step 1: Vast.ai Instance Setup (~3 min)

SSH into your Vast.ai RTX 5090 instance and run inside `tmux` so disconnects never kill jobs:

```bash
apt-get update && apt-get install -y git tmux libsndfile1 ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env

tmux new -s v2
```

Inside `tmux`, clone `feat/khmer-support`, install dependencies, and export your HuggingFace token:

```bash
git clone -b feat/khmer-support https://github.com/rithsila/index-tts.git
cd index-tts
uv sync --extra test

export HF_TOKEN="YOUR_HF_TOKEN"
uv run --extra test pytest -m "not gpu"
```

Confirm pytest ends with `225 passed` before moving to Step 2.

---

## Step 2: Download Original Base Checkpoints (~3 min)

```bash
uv run python - <<'EOF'
import os
from huggingface_hub import snapshot_download
from indextts.utils.model_download import ensure_models_available

tok = os.environ["HF_TOKEN"]
snapshot_download("IndexTeam/IndexTTS-2.5", local_dir="checkpoints_25", token=tok)
ensure_models_available("checkpoints_25")
print("Base checkpoints ready!")
EOF

ls -lh checkpoints_25/gpt.pth checkpoints_25/codec.pth checkpoints_25/hf_cache/campplus_cn_common.bin
```

---

## Step 3: 15-Minute Pre-Flight Smoke Gate (`~$0.25`)

**Do not skip this step.** Run 200 Khmer + 50 Chinese clips through the entire pipeline first to verify zero bugs:

```bash
# 1) Small Khmer + ZH replay datasets
uv run --with "datasets<4" --with soundfile python tools/prepare_khmer_dataset.py \
  --dataset hf --hf-repo NTQAI/nxkmer-tts-450 --split test \
  --audio-col audio --text-col text --speaker-col speaker \
  --lang km --collapse-khmer-spaces --limit 250 \
  --output-dir outputs/smoke_km_ds

uv run --with "datasets<4" --with soundfile python tools/prepare_khmer_dataset.py \
  --dataset hf --hf-repo amphion/Emilia-Dataset \
  --hf-data-files "Emilia/ZH/ZH-B000000.tar" \
  --audio-col mp3 --text-col json.text --speaker-col json.speaker \
  --streaming --lang zh --limit 60 \
  --output-dir outputs/smoke_zh_ds

# 2) Extract compact sharded emo_vec features
uv run --with "datasets<4" python tools/finetune_khmer_gpt.py extract \
  --dataset-dir outputs/smoke_km_ds --features-dir outputs/smoke_km_feat \
  --model-dir checkpoints_25 --precompute-emo-vec --shard-size 100

uv run --with "datasets<4" python tools/finetune_khmer_gpt.py extract \
  --dataset-dir outputs/smoke_zh_ds --features-dir outputs/smoke_zh_feat \
  --model-dir checkpoints_25 --precompute-emo-vec --shard-size 100

du -sh outputs/smoke_km_feat outputs/smoke_zh_feat

# 3) Train 2 epochs with frozen conditioning + replay mixer
uv run python tools/finetune_khmer_gpt.py train \
  --features-dir outputs/smoke_km_feat \
  --replay-features-dir outputs/smoke_zh_feat \
  --replay-ratio 0.2 \
  --output-dir outputs/smoke_ckpt \
  --model-dir checkpoints_25 \
  --freeze-conditioning \
  --epochs 2 --batch-size 8 --grad-accum 2 --lr 2e-5 --bf16 --save-every-steps 10

# 4) Verify resume for Epoch 3
uv run python tools/finetune_khmer_gpt.py train \
  --features-dir outputs/smoke_km_feat \
  --replay-features-dir outputs/smoke_zh_feat \
  --replay-ratio 0.2 \
  --output-dir outputs/smoke_ckpt \
  --model-dir checkpoints_25 \
  --freeze-conditioning \
  --resume-state outputs/smoke_ckpt/train_state.pt \
  --epochs 3 --batch-size 8 --grad-accum 2 --lr 2e-5 --bf16 --save-every-steps 10
```

**Pass checks before starting Stage 1:**
1. `outputs/smoke_km_feat` is `< 25 MB` (confirms `2.5 KB` `emo_vec` + shards work).
2. Startup prints `Conditioning frozen: 5 modules`.
3. Every epoch prints both `km=...` and `zh=...` validation losses.
4. Resume step prints `Resumed from ... next_epoch=3` cleanly.

Remove smoke temp folders once verified:
```bash
rm -rf outputs/smoke_*
```

---

## Step 4: Prepare Stage 1 Datasets (~370h, ~2–3h)

> [!NOTE]
> - Always pass `--with "datasets<4" --with soundfile` for HuggingFace streaming so `datasets>=4` never crashes looking for `torchcodec`.
> - Always pass `--collapse-khmer-spaces` on `NTQAI/nxkmer-tts-450` (its transcripts put spaces between every Khmer word).

### 4A. Khmer Primary (~270h: NXKMER + OpenSLR-42 + FLEURS)

```bash
# 1) NTQAI/nxkmer-tts-450 (~212h clean multi-speaker Khmer TTS)
uv run --with "datasets<4" --with soundfile python tools/prepare_khmer_dataset.py \
  --dataset hf --hf-repo NTQAI/nxkmer-tts-450 --split train,test \
  --audio-col audio --text-col text --speaker-col speaker \
  --lang km --collapse-khmer-spaces \
  --min-duration 1.5 --max-duration 14.5 \
  --min-cps 3.0 --max-cps 30.0 \
  --output-dir outputs/ds_nxkmer

# 2) OpenSLR-42 (~4h) + FLEURS km_kh (~53h)
uv run python tools/prepare_khmer_dataset.py \
  --dataset openslr42 --lang km \
  --min-duration 1.5 --max-duration 14.5 --min-cps 3.0 --max-cps 30.0 \
  --output-dir outputs/ds_openslr42

uv run --with "datasets<4" --with soundfile python tools/prepare_khmer_dataset.py \
  --dataset fleurs --split all --lang km \
  --min-duration 1.5 --max-duration 14.5 --min-cps 3.0 --max-cps 30.0 \
  --output-dir outputs/ds_fleurs

# 3) Merge Khmer datasets with speaker-disjoint validation split
uv run python tools/prepare_khmer_dataset.py \
  --merge outputs/ds_nxkmer outputs/ds_openslr42 outputs/ds_fleurs \
  --val-by-speaker --val-ratio 0.03 \
  --output-dir outputs/km_all_ds

cat outputs/km_all_ds/summary.json
```

### 4B. Chinese + English Replay (~100h: 50h ZH + 50h EN)

```bash
uv run --with "datasets<4" --with soundfile python tools/prepare_khmer_dataset.py \
  --dataset hf --hf-repo amphion/Emilia-Dataset \
  --hf-data-files "Emilia/ZH/*.tar" \
  --audio-col mp3 --text-col json.text --speaker-col json.speaker \
  --streaming --lang zh --max-hours 50 \
  --min-duration 1.5 --max-duration 14.5 \
  --val-by-speaker --val-ratio 0.03 \
  --output-dir outputs/zh_replay_ds

uv run --with "datasets<4" --with soundfile python tools/prepare_khmer_dataset.py \
  --dataset hf --hf-repo amphion/Emilia-Dataset \
  --hf-data-files "Emilia/EN/*.tar" \
  --audio-col mp3 --text-col json.text --speaker-col json.speaker \
  --streaming --lang en --max-hours 50 \
  --min-duration 1.5 --max-duration 14.5 \
  --val-by-speaker --val-ratio 0.03 \
  --output-dir outputs/en_replay_ds
```

---

## Step 5: Extract Compact Shards & Backup to HuggingFace (~2h)

```bash
uv run python tools/finetune_khmer_gpt.py extract \
  --dataset-dir outputs/km_all_ds \
  --features-dir outputs/km_all_features \
  --model-dir checkpoints_25 \
  --precompute-emo-vec --shard-size 2000

uv run python tools/finetune_khmer_gpt.py extract \
  --dataset-dir outputs/zh_replay_ds \
  --features-dir outputs/zh_replay_features \
  --model-dir checkpoints_25 \
  --precompute-emo-vec --shard-size 2000

uv run python tools/finetune_khmer_gpt.py extract \
  --dataset-dir outputs/en_replay_ds \
  --features-dir outputs/en_replay_features \
  --model-dir checkpoints_25 \
  --precompute-emo-vec --shard-size 2000

du -sh outputs/*_features
```

Optional — remove raw WAVs after extraction to free container disk, and back up small shards (~3 GB total) to a private HF dataset repo:

```bash
uv run python - <<'EOF'
import os
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
repo = "rithsila/indextts-2.5-khmer-features-v2"
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
for name in ("km_all_features", "zh_replay_features", "en_replay_features"):
    api.upload_folder(
        repo_id=repo,
        repo_type="dataset",
        folder_path=f"outputs/{name}",
        path_in_repo=name,
    )
print("Shards backed up:", repo)
EOF

rm -rf outputs/ds_* outputs/km_all_ds outputs/zh_replay_ds outputs/en_replay_ds outputs/khmer_raw
```

---

## Step 6: Stage 1 Training (80% KM + 20% ZH/EN Replay, ~16–22h)

```bash
uv run python tools/finetune_khmer_gpt.py train \
  --features-dir outputs/km_all_features \
  --replay-features-dir outputs/zh_replay_features outputs/en_replay_features \
  --replay-ratio 0.2 \
  --output-dir outputs/khmer_v2_ckpt \
  --model-dir checkpoints_25 \
  --freeze-conditioning \
  --epochs 8 \
  --batch-size 16 \
  --grad-accum 2 \
  --lr 2e-5 \
  --warmup-steps 500 \
  --num-workers 4 \
  --save-every-steps 2000 \
  --bf16
```

**If Vast.ai stops or disconnects**, resume seamlessly with:
```bash
uv run python tools/finetune_khmer_gpt.py train \
  --features-dir outputs/km_all_features \
  --replay-features-dir outputs/zh_replay_features outputs/en_replay_features \
  --replay-ratio 0.2 \
  --output-dir outputs/khmer_v2_ckpt \
  --model-dir checkpoints_25 \
  --freeze-conditioning \
  --resume-state outputs/khmer_v2_ckpt/train_state.pt \
  --epochs 8 --batch-size 16 --grad-accum 2 --lr 2e-5 --warmup-steps 500 --num-workers 4 --save-every-steps 2000 --bf16
```

---

## Step 7: Upload v2 Model, Destroy Vast.ai & Run 4-Axis Quality Gate

Upload `gpt_best.pth` from Vast.ai to HuggingFace **before** destroying the instance:

```bash
uv run python - <<'EOF'
import os
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
repo = "rithsila/indextts-2.5-khmer"
api.upload_file(
    path_or_fileobj="outputs/khmer_v2_ckpt/gpt_best.pth",
    path_in_repo="gpt_best.pth",
    repo_id=repo,
    commit_message="Upload IndexTTS-2.5 Khmer v2 (frozen conditioning + ZH/EN replay)",
)
info = api.get_paths_info(repo, paths=["gpt_best.pth"], expand=True)[0]
print("Verified on HF:", info.path, info.size, "bytes")
EOF
```

1. **Confirm `info.size` matches `ls -l outputs/khmer_v2_ckpt/gpt_best.pth`.**
2. **Destroy the Vast.ai instance immediately** so billing stops.
3. On Mac / `win-pc`, download `gpt_best.pth` (`HF_TOKEN=...`) and run the **4-axis quality check**:
   - Native Khmer clarity (`tools/test_all_languages.py --langs km`)
   - Emotion vectors (`1_neutral`, `2_happy`, `3_angry`, `4_sad`)
   - Cross-lingual Chinese movie voice -> Khmer (`China emotion control test.wav`)
   - ZH + EN non-regression (`tools/test_all_languages.py --langs zh,en,km`)
