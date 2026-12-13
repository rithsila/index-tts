#!/usr/bin/env bash
# Khmer v3 (char tokenizer) training pipeline for one Vast.ai GPU.
# See docs/KHMER_V3_TRAINING_RUNBOOK.md.
#
# Safe to re-run: every finished phase writes a marker and is skipped next time.
# Stage A / Stage B resume from train_state.pt if it exists.
#
# Status: /workspace/v3_status.txt   Log: /workspace/v3.log   Done: /workspace/v3.done
set -euo pipefail

REPO="${REPO:-/workspace/index-tts}"
WS="${WS:-/workspace}"
STATUS="$WS/v3_status.txt"
MARK="$WS/.v3_markers"
V2_SHA256="7326c2f4923aea17368e4955643fc4e3b9732e9e96e543f0755be304a0a0c4d0"
MODEL_REPO="rithsila/indextts-2.5-khmer"
FEAT_REPO="rithsila/indextts-2.5-khmer-features-v2"
CFG="checkpoints_25/config_khmer_v3.yaml"
V3_INIT="checkpoints_25/khmer_v3/gpt_v3_init.pth"
FEAT2="outputs/v2_features"
FEAT3="outputs/v3_features"
STAGE_A="outputs/khmer_v3_stageA"
STAGE_B="outputs/khmer_v3_ckpt"
STAGE_A_EPOCHS="${STAGE_A_EPOCHS:-1}"
STAGE_B_EPOCHS="${STAGE_B_EPOCHS:-6}"

mkdir -p "$MARK"
cd "$REPO"
# shellcheck disable=SC1091
[ -f /root/.hf_env ] && source /root/.hf_env
: "${HF_TOKEN:?HF_TOKEN is not set (put 'export HF_TOKEN=...' in /root/.hf_env)}"
export HF_TOKEN
export HF_HOME="${HF_HOME:-$WS/.hf_home}"

status() { echo "[$(date -u +%FT%TZ)] PHASE: $*" | tee -a "$STATUS"; }
done_mark() { touch "$MARK/$1"; }
is_done() { [ -f "$MARK/$1" ]; }

# ---------------------------------------------------------------- 1. tests
if ! is_done tests; then
  status "tests"
  uv run --extra test pytest -m "not gpu" -q
  done_mark tests
fi

# ---------------------------------------------------------------- 2. models
if ! is_done models; then
  status "download base + v2"
  uv run python - <<'EOF'
import hashlib, os
from huggingface_hub import hf_hub_download, snapshot_download
from indextts.utils.model_download import ensure_models_available

tok = os.environ["HF_TOKEN"]
snapshot_download("IndexTeam/IndexTTS-2.5", local_dir="checkpoints_25", token=tok)
ensure_models_available("checkpoints_25")
p = hf_hub_download("rithsila/indextts-2.5-khmer", "gpt_best.pth",
                    local_dir="checkpoints_25/khmer_v2", token=tok)
h = hashlib.sha256()
with open(p, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 24), b""):
        h.update(chunk)
print("v2 sha256:", h.hexdigest())
EOF
  echo "$V2_SHA256  checkpoints_25/khmer_v2/gpt_best.pth" | sha256sum -c -
  done_mark models
fi

# ---------------------------------------------------------------- 3. features
if ! is_done features; then
  status "download v2 feature shards"
  uv run python - <<EOF
import os
from huggingface_hub import snapshot_download
snapshot_download("$FEAT_REPO", repo_type="dataset", local_dir="$FEAT2", token=os.environ["HF_TOKEN"])
EOF
  done_mark features
fi

# ---------------------------------------------------------------- 4. expand
if ! is_done expand; then
  status "expand vocab"
  uv run python tools/expand_khmer_vocab.py --src checkpoints_25/khmer_v2/gpt_best.pth \
    --cfg-path "$CFG" --out "$V3_INIT" --force
  done_mark expand
fi

# ---------------------------------------------------------------- 5. retokenize
if ! is_done retok; then
  status "re-tokenize shards"
  for d in km_all_features zh_replay_features en_replay_features; do
    uv run python tools/retokenize_khmer_shards.py --features-dir "$FEAT2/$d" \
      --output-dir "$FEAT3/$d" --cfg-path "$CFG" --force
  done
  uv run python - <<EOF
import json
for d, lo, hi in (("km_all_features", 0.0, 0.6), ("zh_replay_features", 1.0, 1.0), ("en_replay_features", 1.0, 1.0)):
    r = json.load(open(f"$FEAT3/{d}/retokenize_report.json"))
    ratio = r["new_tokens"] / r["old_tokens"]
    print(d, r["items"], "items, ratio %.3f, max %d" % (ratio, r["max_new"]))
    assert lo <= ratio <= hi, f"{d}: unexpected token ratio {ratio}"
EOF
  done_mark retok
fi

# ---------------------------------------------------------------- 6. GPU smoke
if ! is_done smoke; then
  status "GPU smoke (Stage A on 64 short clips)"
  rm -rf outputs/v3_smoke
  uv run python - <<EOF
import torch
from pathlib import Path
from tools.finetune_khmer_gpt import save_feature_shards
src = Path("$FEAT3")
def shortest(d, split, n):
    items = []
    for f in sorted((src / d / "shards").glob(f"{split}_*.pt"))[:2]:
        items += torch.load(f, weights_only=False)
    return sorted(items, key=lambda i: i["mel_codes"].numel())[:n]
out = Path("outputs/v3_smoke")
save_feature_shards(shortest("km_all_features", "train", 64), out / "km", "train")
save_feature_shards(shortest("km_all_features", "val", 16), out / "km", "val")
save_feature_shards(shortest("zh_replay_features", "train", 16), out / "zh", "train")
save_feature_shards(shortest("zh_replay_features", "val", 8), out / "zh", "val")
EOF
  uv run python tools/finetune_khmer_gpt.py train \
    --features-dir outputs/v3_smoke/km --replay-features-dir outputs/v3_smoke/zh \
    --output-dir outputs/v3_smoke/ckpt --cfg-path "$CFG" --gpt-checkpoint "$V3_INIT" \
    --train-only new-text-rows --epochs 1 --batch-size 8 --grad-accum 1 --lr 1e-4 \
    --warmup-steps 2 --num-workers 2 --bf16
  uv run python - <<EOF
import torch
F, E = 60509, 60636
a = torch.load("$V3_INIT", map_location="cpu", weights_only=False)["model"]
b = torch.load("outputs/v3_smoke/ckpt/gpt_best.pth", map_location="cpu", weights_only=False)
b = b.get("model", b)
rows = ("text_embedding.weight", "text_head.weight", "text_head.bias")
for k in rows:
    x, y = a[k].float(), b[k].float()
    assert torch.equal(x[:F], y[:F]) and torch.equal(x[E:], y[E:]), f"{k}: old rows changed"
    assert not torch.equal(x[F:E], y[F:E]), f"{k}: new rows did not learn"
    assert torch.isfinite(y).all(), f"{k}: non-finite"
changed = [k for k in a if k not in rows and not torch.equal(a[k].float(), b[k].float())]
assert not changed, f"other tensors changed: {changed[:5]}"
print("smoke OK: only new rows changed")
EOF
  rm -rf outputs/v3_smoke
  done_mark smoke
fi

# ---------------------------------------------------------------- 7. Stage A
COMMON=(--features-dir "$FEAT3/km_all_features"
        --replay-features-dir "$FEAT3/zh_replay_features" "$FEAT3/en_replay_features"
        --replay-ratio 0.2 --model-dir checkpoints_25 --cfg-path "$CFG"
        --freeze-conditioning --batch-size 16 --grad-accum 2 --num-workers 4 --bf16)

if ! is_done stageA; then
  status "Stage A (new Khmer rows only, lr 1e-4, $STAGE_A_EPOCHS epoch)"
  RESUME=()
  [ -f "$STAGE_A/train_state.pt" ] && RESUME=(--resume-state "$STAGE_A/train_state.pt")
  uv run python tools/finetune_khmer_gpt.py train "${COMMON[@]}" "${RESUME[@]}" \
    --output-dir "$STAGE_A" --gpt-checkpoint "$V3_INIT" \
    --train-only new-text-rows --epochs "$STAGE_A_EPOCHS" --lr 1e-4 --warmup-steps 200 \
    --save-every-steps 1000
  test -s "$STAGE_A/gpt_best.pth"
  rm -f "$STAGE_A/train_state.pt" "$STAGE_A/gpt_latest.pth"   # free disk
  done_mark stageA
fi

# ---------------------------------------------------------------- 8. Stage B
if ! is_done stageB; then
  status "Stage B (full fine-tune, lr 2e-5, $STAGE_B_EPOCHS epochs)"
  RESUME=()
  [ -f "$STAGE_B/train_state.pt" ] && RESUME=(--resume-state "$STAGE_B/train_state.pt")
  uv run python tools/finetune_khmer_gpt.py train "${COMMON[@]}" "${RESUME[@]}" \
    --output-dir "$STAGE_B" --gpt-checkpoint "$STAGE_A/gpt_best.pth" \
    --epochs "$STAGE_B_EPOCHS" --lr 2e-5 --warmup-steps 500 --save-every-steps 2000
  test -s "$STAGE_B/gpt_best.pth"
  done_mark stageB
fi

# ---------------------------------------------------------------- 9. verify + upload
if ! is_done upload; then
  status "verify + upload v3"
  uv run python - <<EOF
import os, torch
from huggingface_hub import HfApi
ck = torch.load("$STAGE_B/gpt_best.pth", map_location="cpu", weights_only=False)
sd = ck.get("model", ck)
bad = [k for k, v in sd.items() if torch.is_floating_point(v) and not torch.isfinite(v).all()]
assert not bad, f"non-finite tensors: {bad[:5]}"
assert sd["text_embedding.weight"].shape[0] == 60637, sd["text_embedding.weight"].shape
print("meta:", {k: v for k, v in ck.items() if k != "model"})

api = HfApi(token=os.environ["HF_TOKEN"])
for local, remote in (("$STAGE_B/gpt_best.pth", "v3/gpt_best.pth"), ("$CFG", "v3/config_khmer_v3.yaml")):
    api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id="$MODEL_REPO",
                    commit_message=f"Upload Khmer v3 (char tokenizer): {remote}")
    info = api.get_paths_info("$MODEL_REPO", paths=[remote], expand=True)[0]
    size = os.path.getsize(local)
    print(remote, "local", size, "hf", info.size)
    assert info.size == size, f"size mismatch for {remote}"
print("UPLOAD VERIFIED")
EOF
  done_mark upload
fi

status "DONE"
touch "$WS/v3.done"
