# IndexTTS-2.5 Khmer v3 (char tokenizer): Vast.ai Training Runbook

Step-by-step guide to train v3 on **1x RTX 5090 (32 GB)**. The whole pipeline is one script, [run_khmer_v3_vast.sh](../tools/run_khmer_v3_vast.sh). If you run it again, it skips the phases that are already finished.

Why v3: see [KHMER_V3_TOKENIZER_PLAN.md](KHMER_V3_TOKENIZER_PLAN.md). In short, Khmer clusters used 7 byte tokens each. Now they use 2.

## Budget

| Item | Value |
| :--- | :--- |
| GPU | 1x RTX 5090 (32 GB), **>= 80 GB disk**, Ubuntu 22.04/24.04 + CUDA |
| Start weights | **v2** `rithsila/indextts-2.5-khmer/gpt_best.pth` (SHA256 `7326c2f4…`), expanded to 60637 text rows |
| Data | Existing HF shards `rithsila/indextts-2.5-khmer-features-v2`, re-tokenized. **No audio extraction.** |
| Time | Setup + checks ~30 min, Stage A ~1 h (1 epoch), Stage B ~6 h (6 epochs) → **~7–9 h** |
| Cost | ~**$5–6** at $0.656/hr (estimate: v2 took about 1 h per epoch) |

> [!IMPORTANT]
> Do not start v3 from the original base or from v1. v3 starts from **v2**: Stage A teaches only the 127 new Khmer rows, then Stage B fine-tunes the whole model, like v2 did.

---

## Step 1: Instance setup (~5 min)

```bash
apt-get update && apt-get install -y git tmux libsndfile1 ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env

cd /workspace
git clone -b feat/khmer-support https://github.com/rithsila/index-tts.git
cd index-tts && uv sync --extra test
```

Save the HF token in a file. It must never be printed:

```bash
read -rs -p "HF token: " T && echo "export HF_TOKEN=$T" > /root/.hf_env && chmod 600 /root/.hf_env && unset T && echo saved
```

> [!NOTE]
> The repo must contain commit `4689212` (the v3 tokenizer) or a later one. Check with `git log --oneline -3`.

## Step 2: Run the pipeline in tmux (~7–9 h)

```bash
tmux new -s v3
bash /workspace/index-tts/tools/run_khmer_v3_vast.sh 2>&1 | tee -a /workspace/v3.log
```

Detach with `Ctrl-b d`. To view it read-only later: `TERM=xterm-256color tmux attach -t v3 -r`.

The script phases:

| # | Phase | Pass check (the script stops if it fails) |
| :--- | :--- | :--- |
| 1 | `tests` | All non-GPU tests pass |
| 2 | `models` | Base downloaded. v2 SHA256 matches `7326c2f4…` |
| 3 | `features` | v2 shards downloaded |
| 4 | `expand` | `gpt_v3_init.pth` written. Text rows 60510 → 60637, all finite |
| 5 | `retok` | km token ratio < 0.6 (Mac test: 0.43). zh/en ratio exactly 1.0. Every round trip exact |
| 6 | `smoke` | Stage A on 64 short clips: old rows bit-exact, new rows changed, other tensors unchanged |
| 7 | `stageA` | `--train-only new-text-rows`, lr 1e-4, 1 epoch → `outputs/khmer_v3_stageA/gpt_best.pth` |
| 8 | `stageB` | Full fine-tune from Stage A, lr 2e-5, 6 epochs, frozen conditioning, 20% zh/en replay → `outputs/khmer_v3_ckpt/gpt_best.pth` |
| 9 | `upload` | All tensors finite. `v3/gpt_best.pth` + `v3/config_khmer_v3.yaml` uploaded. HF size == local size |

Files to watch: `/workspace/v3_status.txt`, `/workspace/v3.log`, and `/workspace/v3.done` (it appears at the end).

Change the epoch counts without editing the script: `STAGE_A_EPOCHS=1 STAGE_B_EPOCHS=6 bash tools/run_khmer_v3_vast.sh`.

## Step 3: If it stops

1. Read the last error: `tail -50 /workspace/v3.log`.
2. Network error (HF timeout): if the disk is full, clean `rm -rf /workspace/.hf_home/datasets`. Then run the same command again. Finished phases are skipped, and Stage A/B resume from `train_state.pt`.
3. If the same error happens twice, stop and look at it. Do not loop.

## Step 4: What to watch during training

| Signal | Good | Bad → action |
| :--- | :--- | :--- |
| Stage A val `km` | Lower than the first value of Stage A | Goes up → stop and check the data |
| Stage B val `zh` / `en` | Close to v2 (zh ~4.77, en ~5.12) | More than +0.1 above v2 → zh/en got worse |
| Stage B val `km` | Keeps going down. v2 stopped at ~4.76 | No better after 3 epochs → stop early and keep `gpt_best.pth` |
| `df -h /` | > 15 GB free | < 10 GB → delete `outputs/v2_features` (already re-tokenized) |

> [!NOTE]
> The v3 and v2 `km` loss numbers are not fully comparable. The text tokens changed, so the small text-loss part changed too. The mel loss (`val_mel`) is the fairer number to compare.

## Step 5: After upload (~5 min)

1. Check the log shows `UPLOAD VERIFIED` (the HF size matches the local size).
2. **Destroy the Vast.ai instance** so billing stops.
3. On the Mac, download `v3/gpt_best.pth` to `checkpoints_25/khmer_v3/gpt.pth`. This path matches `gpt_checkpoint` in `config_khmer_v3.yaml`.

## Step 6: Evaluate on the Mac

> [!WARNING]
> Two local changes are still needed before v3 can be tested (plan section "UI & frontend"):
> 1. `tools/eval_khmer_v2.py` must load a per-model config (`v3=<pth>@checkpoints_25/config_khmer_v3.yaml`). Today it always uses `config.yaml`.
> 2. `webui.py` must use `config_khmer_v3.yaml` when the v3 model is chosen.

PASS rule (from the plan):
1. In the A/B listening test, you prefer v3 over v2 on at least 8 of 12 cases.
2. "សួស្តី" is said correctly, not "សួតី".
3. Chinese and English do not get worse.
