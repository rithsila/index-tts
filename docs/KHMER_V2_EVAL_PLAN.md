# Khmer v2 Local Test Plan (Mac, pass/fail)

Goal: download the v2 GPT checkpoint from HuggingFace to this Mac and decide
**PASS** or **FAIL** before we use it.

- Model repo: `rithsila/indextts-2.5-khmer` (gated, needs your HF login)
- File: `gpt_best.pth` (v2, epoch 6, `val_loss=4.8142`)
- Local path: `checkpoints_25/khmer_v2/gpt_best.pth` (does not touch `gpt.pth` or v1 `gpt_best.pth`)
- Script: `tools/eval_khmer_v2.py`
- Output: `outputs/eval_v2/` (`summary.md`, `report.json`, `listening_sheet.csv`, WAVs)

We compare 3 models with the same voice prompt:

| name | file |
|---|---|
| `base` | `checkpoints_25/gpt.pth` (original IndexTTS-2.5) |
| `v1` | `checkpoints_25/gpt_best.pth` (old Khmer model) |
| `v2` | `checkpoints_25/khmer_v2/gpt_best.pth` (new) |

---

## Step 0. Setup (once, ~5 min)

1. Log in to HuggingFace (paste your token when asked, it is not printed):
   ```bash
   uv run hf auth login
   ```
2. Put a clean 5–10 s reference voice WAV here (no music, no noise):
   - `outputs/eval_v2/refs/ref_km.wav` (Khmer speaker, required)
   - optional: `ref_zh.wav`, `ref_en.wav` (otherwise `ref_km.wav` is used for all)

## Step 1. Download v2 (~5–15 min, 3.26 GB)

```bash
uv run python -c "from huggingface_hub import hf_hub_download as d; print(d('rithsila/indextts-2.5-khmer','gpt_best.pth',local_dir='checkpoints_25/khmer_v2'))"
```

## Step 2. T0 + T1 checkpoint check (~2 min, no audio)

```bash
uv run python tools/eval_khmer_v2.py --stage verify
```

| test | PASS when | FAIL means |
|---|---|---|
| T0 integrity | bytes = `3259542069` and sha256 = `7326c2f4…a0c4d0` | broken download, download again |
| T1 health | 456 tensors, 0 non-finite, same keys + shapes as base `gpt.pth` | wrong/corrupt file, stop |

## Step 3. T2 / T3 / T5 audio generation (~20–40 min on MPS, 14 cases × 3 models)

```bash
uv run python tools/eval_khmer_v2.py --stage generate \
  --prompt outputs/eval_v2/refs/ref_km.wav --device mps
```

Quick try first (1 Khmer case, v2 only, ~2 min):

```bash
uv run python tools/eval_khmer_v2.py --stage generate --cases km01 \
  --models v2=checkpoints_25/khmer_v2/gpt_best.pth \
  --prompt outputs/eval_v2/refs/ref_km.wav --device mps
```

Each WAV is checked automatically:

- no NaN/Inf samples
- not silent: RMS ≥ `-40 dBFS`
- no clipping: ≤ `0.5%` samples at full scale
- length makes sense for the text (km/en `0.03–0.20 s/char`, zh `0.10–0.60 s/char`)
  — catches "never stops" and "cut off" output

| test | cases | PASS when (for `v2`) |
|---|---|---|
| T2 Khmer smoke | `km01`–`km07` | 7/7 pass |
| T3 zh/en regression | `zh01 zh02 en01 en02` | 4/4 pass |
| T5 Khmer edge | `km08` numbers, `km09` `។ល។`, `km10` Khmer + English | 3/3 pass |

## Step 4. T4 listening test (manual, ~20 min)

Open `outputs/eval_v2/listening_sheet.csv`. For each WAV give 1–5 scores:

- **intelligibility**: can you understand every word? (5 = all, 1 = noise/wrong language)
- **naturalness**: sounds like a real person? (5 = yes, 1 = robot/broken)
- **speaker_match**: sounds like the reference voice? (5 = same, 1 = different)

Tip: listen without looking at the model name (shuffle the rows).

| PASS when |
|---|
| v2 Khmer average intelligibility ≥ **4.0** |
| v2 Khmer average intelligibility ≥ v1 average |
| no v2 Khmer case scored **1** |
| v2 zh/en average ≥ base average − **0.5** (not much worse) |

## Final decision

| result | action |
|---|---|
| T0–T5 all PASS | ✅ v2 is accepted. Use it in WebUI / Stage 2. |
| T0 or T1 FAIL | ❌ Download again. Still fails → stop and check HF file. |
| T2/T5 FAIL, T3 PASS | ⚠️ Khmer problem. Note the failing case ids. |
| T3 FAIL | ⚠️ Forgot zh/en. Need more replay data next time. |
| T4 FAIL only | ⚠️ Audio is valid but quality is low. Stage 2 data needed. |

Notes:
- The script exits `0` only when every automatic test passes, `1` otherwise.
- `outputs/` and `checkpoints_25/*.pth` are never committed.
