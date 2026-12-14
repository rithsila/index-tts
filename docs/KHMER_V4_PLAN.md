# Khmer v4 Plan: Train on the Full NXKMER Dataset

## Goal

v3 sounds better than v2, but Khmer still sounds like a foreign speaker. The best test so far was a clean 10 s news reference, own emotion, and greedy decoding.

The research found one big, fixable cause: **we trained on only about 30% of the native Khmer data.**

| fact | number | source |
|---|---|---|
| NXKMER total | 455 h, 101,316 clips, 38 native speakers | HF dataset card |
| NXKMER used in v2/v3 | about 123 h (58,261 clips) | `km_all_features/train_shards.json` |
| Why so little | `--max-duration 14.5` keeps 57% of clips but only **27% of hours** | metadata of 2,400 sampled clips |
| Clip lengths | mean 16.0 s, median 12.3 s, max 40 s | same sample |
| Model limit | `max_mel_tokens 1815` = about 72 s, so 40 s clips fit | `config_khmer_v3.yaml` |
| Final `-ច` / `-ញ` in data | 3,153 / 1,707 times in 5.4k clips | local shards |
| FLEURS (about 53 h) | 0 clips in the local sample | local shards (see Open Questions) |

v4 = same v3 tokenizer + **about 3.5x more native Khmer audio** + training changes so the long clips fit and training stops at the best epoch.

> [!NOTE]
> Final sounds (`-ច`, `-ញ`) are common in the data, so rare data is not why `តូច` became `តូទ`. More hours and more speech context are the main fix. A new tokenizer is not needed.

---

## Budget Update: Credit is $3.73, so use **v4-lite**

The full v4 costs $8–11 and does not fit, so v4-lite reuses everything that is already done:

| option | new data | where extraction runs | Vast hours | cost | fits $3.73? |
|---|---|---|---|---|---|
| Full v4 | +330 h (all clips) | Vast | 11–16 h | $8–11 | ❌ |
| v4-lite A | +100 h (only clips of 14.5–25 s) | Vast | 5–6 h | $2.6–3.3 | ⚠️ tight |
| **v4-lite B (recommended)** | +100 h (only clips of 14.5–25 s) | **Mac (free)** | 3.5–4 h | **$1.8–2.3** | ✅ about $1.5 left as a safety buffer |

How v4-lite B works:
1. **Mac, free:** stream NXKMER one parquet file at a time (about 370 MB each). Keep only clips of 14.5–25 s that are not in v2 already, extract features with the v3 tokenizer, then delete the parquet file. Mac disk has 95 GB free, so it never holds the whole dataset. Time: about 4–8 h overnight.
2. **Mac:** upload the new shards to the private `rithsila/indextts-2.5-khmer-features-v4` (just the new part).
3. **Vast, about $0.5/hr host:** download the v2 shards + the new shards, smoke test, train from v3 for max 2 epochs with early stopping, upload, destroy. About 3.5–4 h.

Time estimate: v3 took 5h12m for about 6 epochs at 123 h, so about 0.75 h per epoch. 223 h with longer clips takes about 1.5 h per epoch.

> [!WARNING]
> Mac extraction runs model **inference only** (no training), but it keeps the Mac busy for hours. Run it overnight. If it is too slow in the first 30 min test (> 1 s per clip), switch to option A.

---

## User Review Required

> [!IMPORTANT]
> **Free gates on the Mac come first (about 20 min, $0).** If either gate fails, v4 training will not fix the accent, and I will change this plan instead of spending money.
> 1. **Copy-synth with the news ref:** real NXKMER codes → s2mel → BigVGAN, using `News today.wav` as the voice. If this already sounds foreign, the problem is s2mel/vocoder, not the GPT.
> 2. **Listen to 5 raw NXKMER clips:** if the dataset itself sounds non-native or robotic to you, we need your own dataset (layer 2) instead.

> [!WARNING]
> **Cost:** about **$8–11** on 1x RTX 5090 at about $0.66/hr: prep + extract about 4–5 h, training 2–3 epochs about 6–9 h. If your credit is below $10, use the cheaper `≤30 s` option (about $6–8).

> [!CAUTION]
> Disk: about 455 h of 24 kHz WAV is about 80 GB, plus the HF cache. Rent **≥250 GB disk** and delete the raw WAVs after extraction (the runbook already does this).

---

## Open Questions

1. **What is your Vast.ai credit now?** This decides between the full and the cheaper option.
2. **Max clip length: 40 s (all 455 h) or 30 s (83% of clips, about 277 h)?** I recommend **30 s**: about 2.2x more data, less memory risk, cheaper. The 40 s option gets all the data but is riskier.
3. **FLEURS:** it looks missing from the Khmer shards. Add it back (53 h, read speech, some noise)? I recommend **yes, but only if it passes the existing quality filter.**
4. **Conditioning stays frozen** (as in v2/v3)? I recommend **yes**. v1 showed that unfreezing broke the emotions and Chinese voice cloning.

---

## Flow

```mermaid
flowchart TD
  G1["Gate 1: copy-synth with news ref (Mac, free)"] --> G2["Gate 2: listen to 5 raw NXKMER clips (Mac, free)"]
  G2 -->|both OK| C["Code: token-budget batching + early stopping + v4 runner (Mac, tests)"]
  G2 -->|fail| X["Stop. Re-plan: s2mel fine-tune or own dataset"]
  C --> P["Vast: prep full NXKMER (max 30-40 s) + FLEURS"]
  P --> E["Vast: extract features, v3 tokenizer, upload shards to HF"]
  E --> S["Vast: smoke - longest batch fits in VRAM"]
  S --> T["Vast: train from v3, lr 2e-5, max 3 epochs, early stop"]
  T --> U["Upload v4/gpt_best.pth to HF, then destroy the instance"]
  U --> V["Mac: eval v3 vs v4 with news ref, plus listening A/B"]
```

---

## Proposed Changes

### Phase 0: Free gates (Mac, no code changes in the repo)

Scratch scripts go in `outputs/v4_gates/` (not committed).

1. `copysynth_news.wav`: copy-synthesis of NXKMER clip `012353`. Same method as `outputs/accent_check/copysynth_0_*.wav`, but with `News today.wav` as the s2mel prompt.
2. `nxkmer_raw_01..05.wav`: 5 random NXKMER train clips from 5 different speakers, streamed from HF.

**Pass:** you say copy-synth sounds native AND the raw NXKMER sounds like native Khmer.

---

### Phase 1: Trainer changes (Mac code + non-GPU tests)

#### [MODIFY] finetune_khmer_gpt.py

Long clips (up to 30–40 s) with a fixed `--batch-size 16` can run out of VRAM. Add **token-budget batching**: group clips of similar length and cap the audio codes per batch.

```diff
+ trn.add_argument("--max-batch-mel-tokens", type=int, default=0,
+                  help="0 = old fixed --batch-size. >0 = length-bucketed batches capped by total mel codes")
+ trn.add_argument("--early-stop-patience", type=int, default=0,
+                  help="0 = off. Stop when val km loss has not improved for N evals")
```

- New `LengthBucketBatchSampler` (pure Python, seeded): sort by `len(mel_codes)` in buckets, pack batches until `sum(max_len * n) <= budget`, then shuffle the batch order. Used only when `--max-batch-mel-tokens > 0`, so v2/v3 behavior is unchanged by default.
- Replay mixing keeps working: the sampler runs over the mixed index list that the trainer already builds.
- Early stopping is checked at each epoch end, using `val_by_lang["km"]`. v3 overfit after epoch 2, so this saves GPU money.

#### [NEW] test_finetune_batching.py

Non-GPU tests:
1. Every index appears exactly once per epoch.
2. No batch exceeds the token budget (except a single clip larger than the budget, which gets its own batch).
3. Same seed gives the same batches.
4. Default `0` gives the old DataLoader path.
5. The early-stop counter stops after N evals with no improvement and resets when val improves.

#### [NEW] run_khmer_v4_vast.sh

This copies the step style of `tools/run_khmer_v3_vast.sh` (status file, resumable, `.done` marker):

| step | what |
|---|---|
| `prep` | `prepare_khmer_dataset.py` on `NTQAI/nxkmer-tts-450` `--split train,test --collapse-khmer-spaces --max-duration ${MAX_DUR:-30} --min-cps 3 --max-cps 30` + OpenSLR-42 + FLEURS, merged with `--val-by-speaker --val-ratio 0.03` |
| `extract` | `finetune_khmer_gpt.py extract --cfg-path config_khmer_v3.yaml` (v3 char tokens), then upload shards to the private HF dataset `rithsila/indextts-2.5-khmer-features-v4` |
| `replay` | reuse the zh/en replay shards from `features-v2`, re-tokenized as in v3 (no new extraction) |
| `smoke` | 30 steps on the **longest** batches. Pass = no OOM, peak VRAM < 30 GB, finite loss |
| `train` | from `v3/gpt_best.pth`: `--freeze-conditioning --lr 2e-5 --warmup-steps 500 --epochs 3 --early-stop-patience 1 --max-batch-mel-tokens <from smoke> --replay-ratio 0.2 --bf16 --save-every-steps 2000` |
| `upload` | `v4/gpt_best.pth` + `v4/config_khmer_v4.yaml` to `rithsila/indextts-2.5-khmer`, then check that the byte size matches |

#### [NEW] config_khmer_v4.yaml

A copy of `config_khmer_v3.yaml` (same tokenizer, `khmer_char_tokens: true`). Only the `gpt_checkpoint` name changes. The YAML is committed. The checkpoint is not.

#### [NEW] docs/KHMER_V4_PLAN.md + docs/KHMER_V4_TRAINING_RUNBOOK.md

A simple-English copy of this plan, plus a runbook (SSH, tmux, monitoring, cost, destroy step), in the same style as the v3 runbook.

**Not in v4 (kept for later):**
- New tokenizer: not needed.
- Unifying the `្ដ`/`្ត` spellings: both are common (1,961 / 1,510) and the model sees both.
- Unfreezing conditioning: risky, see v1.
- Fine-tuning s2mel: only if Gate 1 fails.
- Your own news or movie dataset: "layer 2", the v5 plan, if the tone is still too flat after v4.

---

## Verification Plan

### Automated Tests (Mac)
```
uv run --extra test pytest -m "not gpu" tests/test_finetune_batching.py -q
uv run --extra test pytest -m "not gpu" -q
bash -n tools/run_khmer_v4_vast.sh
```
Pass = all green (v3 had 280 passed; the new tests are added on top).

### On Vast.ai (gates inside the runner)
1. `prep` summary: Khmer hours ≥ 250 (30 s option) or ≥ 400 (40 s option), and FLEURS > 0 clips.
2. `smoke`: no OOM, peak VRAM < 30 GB.
3. Training: `val km` must go below v3's **4.7697**. `zh`/`en` must not get worse than v3 by more than 0.05 (v3: zh 4.7675, en 5.1192).
4. The uploaded file size on HF matches the local file exactly.

### Manual Verification (Mac, you listen)
1. `tools/eval_khmer_v2.py --models v3=...,v4=...` with `--prompt "News today.wav"` and greedy decoding: all clips finite, no clipping.
2. A/B listening test on 12 cases. **v4 PASS = you prefer v4 on ≥ 8 of 12**, AND `តូច`, `ព្រឹកមិញ`, `ហាងកាហ្វេ`, `សួស្តី` sound correct.
3. Voice match with CAMPPlus vs the news ref stays ≥ 85% (v3: 88–89%).
