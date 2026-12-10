# IndexTTS-2.5 Khmer v2 — "Train Once, Done Right" Implementation Plan

## Goal Description

Our v1 fine-tuning (`57.37h` OpenSLR-42 + FLEURS, `val_loss=3.99`) proved that **IndexTTS-2.5** can learn Khmer speech, and our copy-synthesis diagnostic ([2_codec_s2mel.wav](file:///Users/rithsila/orca/index-tts/outputs/mac_km_diag/2_codec_s2mel.wav)) proved that the frozen base `codec.pth + s2mel.pth + bigvgan` decoder **already produces natural native Khmer audio**.

However, v1 still produced a foreign/slurred accent on cross-lingual Chinese-to-Khmer dubbing and lost `emo_vector` emotion control. Code audit of [finetune_khmer_gpt.py](file:///Users/rithsila/orca/index-tts/tools/finetune_khmer_gpt.py), [model_v2.py](file:///Users/rithsila/orca/index-tts/indextts/gpt/model_v2.py), and [prepare_khmer_dataset.py](file:///Users/rithsila/orca/index-tts/tools/prepare_khmer_dataset.py) identified **4 exact root causes** we must fix **before** renting another GPU so we never waste budget training again and again:

1. **Conditioning drift (breaks `feat1.pt` emotions & Chinese speaker cloning):** Full fine-tuning updated `spk_emb_proj`, `emo_conditioning_encoder`, `emo_perceiver_encoder`, `emovec_layer`, and `emo_layer` on flat Khmer-only audio, drifting them away from frozen `checkpoints_25/feat1.pt` and pretrained Chinese/English `CAMPPlus` speaker space.
2. **Train/Inference sequence layout bug (`STOP_TEXT` gap with no `attention_mask`):** In `compute_gpt_training_loss`, shorter utterances in a batch are right-padded with up to `50–150` unmasked `STOP_TEXT` tokens *between* the Khmer text and `START_MEL`, whereas `UnifiedVoice.prepare_gpt_inputs` at inference left-pads with `attention_mask=0` so `START_MEL` sits immediately after a single `STOP_TEXT`.
3. **Storage & speed bottleneck for 300–1,000h:** v1 saves raw `w2v_feat` in float32 (`~1 MB` per clip as individual `.pt` files -> `~300 GB` and 300,000 files for 500h). With frozen conditioning, we can pre-compute `emo_vec` (`1280`-dim `float16` = `2.5 KB`, **400x smaller**) and pack into shards (`~2–4 GB` total, ~2x faster training).
4. **Data scale, expressiveness & train/inference text parity:** 57h of flat studio reading cannot produce movie-grade Khmer acting or prevent forgetting ZH/EN cross-lingual prosody. We need `300–1,000h` of clean + expressive Khmer, `15–20%` ZH/EN replay data, strict audio/text quality filtering, and locked text normalization before extraction.

---

## User Review Required

> [!IMPORTANT]
> **Start v2 from ORIGINAL base `IndexTeam/IndexTTS-2.5/gpt.pth` — NOT v1 `gpt_best.pth`.**
> Because v1 `gpt_best.pth` already drifted `spk_emb_proj` and all 4 `emo_*` layers, continuing from v1 would keep `feat1.pt` emotion vectors permanently misaligned. Starting from original base `gpt.pth` with `--freeze-conditioning` preserves 100% of pretrained emotion and cross-lingual speaker alignment.

> [!WARNING]
> **Do not rent a cloud GPU until Phase 1 (code + unit tests) and Phase 2 (datasets unlocked + 250-clip smoke test) are 100% verified.**
> Running a 5-minute smoke test gate first catches every data/shape/resume issue for `$0` before spending `$15–$55` on full training.

> [!NOTE]
> **HuggingFace Dataset Access Needed (Click Today):**
> - **Instant (`gated=auto`):** `NTQAI/nxkmer-tts-450` (~212h clean Khmer TTS) and `amphion/Emilia-Dataset` (ZH + EN expressive replay).
> - **Manual approval (`gated=manual`, 1–3 days wait):** `Digital-Divide-Data/khmer-speech-dataset` (~700h) and `Digital-Divide-Data/khm-asr-cultural` (~1,062h).

---

## Open Questions

Before Phase 1 coding starts, please confirm **3 quick choices**:

1. **Tokenizer compatibility (keep standard vs custom Khmer BPE)?**
   - **Option A (Recommended):** Keep base `multilingual_zh_ja_yue_char_del.tiktoken`. 100% drop-in compatible with `webui.py`, `infer_v2_5.py`, and all 6 languages (`ZH, EN, JA, AR, ES, KM`). Needs `>=300h` to master Khmer cleanly.
   - **Option B (Advanced):** Extend `.tiktoken` with ~500 Khmer BPE tokens + resize `text_embedding`/`text_head`. Faster inference (~3x fewer tokens), but requires shipping custom `.tiktoken` + `config.yaml` and breaks drop-in compatibility with upstream IndexTTS-2.5.
2. **Stage 1 dataset target (start fast vs wait for 1,000h)?**
   - **Stage 1 Fast (~370h total, ~$12–$18 GPU):** `NTQAI/nxkmer-tts-450` (~212h) + OpenSLR-42/FLEURS (~57h) + Emilia ZH/EN replay (~100h) — can start right after Phase 1 code is ready.
   - **Stage 2 Full (~1,000h+ total, ~$30–$50 GPU):** Add `Digital-Divide-Data` (~700h) + expressive Khmer movie/podcast clips once approved/prepared.
3. **Expressive Khmer movie/podcast data:** Do you already have raw Khmer movie/dubbing audio files we should build a VAD + denoise + ASR prep script for, or should we start with public HuggingFace datasets first?

---

## End-to-End v2 Architecture

```mermaid
flowchart TD
    A["Raw Sources: Khmer (300-1000h) + Emilia ZH/EN Replay (100h)"] --> B["prepare_khmer_dataset.py (Unified TN + Quality Gate + Speaker Split)"]
    B --> C["Verified Manifests: train.jsonl / val.jsonl (km, zh, en)"]
    C --> D["finetune_khmer_gpt.py extract (--precompute-emo-vec + 2000-item Shards)"]
    D --> E["Compact Sharded Features (~2-4 GB total) -> Backup to Private HF Dataset"]
    E --> F["finetune_khmer_gpt.py train (Base gpt.pth + --freeze-conditioning + Left-Padded Masked Loss + 80/20 Replay + Resume)"]
    F --> G["5-Min Smoke Gate (Pass?)"]
    G -->|Yes| H["Full Cloud Run on Vast.ai RTX 5090 (Save every 2000 steps + Per-Lang Val Loss)"]
    H --> I["4-Axis Quality Gate: Native KM / emo_vector / ZH->KM Movie / ZH+EN Non-Regression"]
```

---

## Proposed Changes

### Component 1: Lock Down Khmer Text Normalization (Before Any Data Extraction)

Finish all Khmer text normalization rules **before** preparing `300–1,000h` of manifests so training transcripts and inference input match 100% without ever needing to re-extract features.

#### [MODIFY] [km_tn.py](file:///Users/rithsila/orca/index-tts/indextts/utils/km_tn.py)
- Keep stdlib-only (`re`, `typing`, `unicodedata`).
- Add Unicode normalization (`unicodedata.normalize("NFC", text)`) and clean invisible/duplicate control characters (`\u200b`, `\ufeff`, `\u00a0`).
- Port essential `seanghay/tha` verbalization rules (pure Python, works identically on Mac and Windows):
  - **Dollars + cents:** `$1.05` -> `មួយដុល្លារប្រាំសេន`, `$12.50` -> `ដប់ពីរដុល្លារហាសិបសេន`.
  - **Common units:** `km` (`គីឡូម៉ែត្រ`), `m` (`ម៉ែត្រ`), `cm` (`សង់ទីម៉ែត្រ`), `kg` (`គីឡូក្រាម`), `g` (`ក្រាម`), `°C` (`អង្សាសេ`).
  - **Cambodian phone numbers:** `012 345 678` / `098-123-456` -> spoken digit-pair/digit groups instead of millions.
  - **Simple ranges & fractions:** `5-10` -> `ប្រាំទៅដប់`, `1/2` -> `មួយភាគពីរ`.
- Enforce 100% spacing parity between `prepare_khmer_dataset.py` and [infer_v2_5.py](file:///Users/rithsila/orca/index-tts/indextts/infer_v2_5.py).

#### [MODIFY] [test_khmer_support.py](file:///Users/rithsila/orca/index-tts/tests/test_khmer_support.py)
- Add unit tests covering NFC cleanup, dollars+cents, units, phone numbers, ranges, and fractions.

---

### Component 2: Multi-Language Dataset Prep & Strict Quality Gate

Bad clips (silence, clipping, wrong transcription, loud music drowning speech) directly cause slurred speech in TTS. Filter them automatically before feature extraction.

#### [MODIFY] [prepare_khmer_dataset.py](file:///Users/rithsila/orca/index-tts/tools/prepare_khmer_dataset.py)
- **Multi-language support (`--lang km|zh|en`):**
  - Replace hardcoded `has_khmer_text` and `"lang": "km"` so the same script prepares **ZH** and **EN** replay subsets from `amphion/Emilia-Dataset` (or local TSVs) using the exact same text cleaning path as [infer_v2_5.py](file:///Users/rithsila/orca/index-tts/indextts/infer_v2_5.py#L700-L715) (`clean_pattern` + `TextNormalizer.normalize` + `.lower()` for `zh`/`en`).
- **Audio & Alignment Quality Gate (`process_audio_array` & `prepare_dataset`):**
  - Duration bounds: `--min-duration 1.5 --max-duration 14.5`.
  - **Clipping filter:** reject clips where `> 1%` of samples hit `|x| >= 0.999` (`reason="clipped"`).
  - **Speaking-rate filter (`--min-cps`, `--max-cps`):** for Khmer, reject utterances with `< 3.0` or `> 30.0` chars/sec (catches truncated transcripts, bad ASR lines, or long non-speech tails).
  - **Max-hours cap (`--max-hours`):** allows streaming exact replay budgets (e.g., `--max-hours 50` ZH and `--max-hours 50` EN from `amphion/Emilia-Dataset`).
- **Speaker-Disjoint Validation Split (`--val-by-speaker`):**
  - Hold out whole speakers for `val.jsonl` when multiple speakers exist so `val_loss` measures true unseen-speaker generalization.
- **Language-aware `merge_datasets`:** preserve `lang` (`km`, `zh`, `en`) and emit per-language hour counts in `summary.json`.

#### [MODIFY] [test_prepare_khmer_dataset.py](file:///Users/rithsila/orca/index-tts/tests/test_prepare_khmer_dataset.py)
- Add CPU tests for `--lang zh`/`en`, clipping rejection, speaking-rate rejection, `--max-hours`, and `--val-by-speaker`.

---

### Component 3: Production GPT Training Engine (Zero Conditioning Drift + Exact Inference Parity + Shards + Resume)

#### [MODIFY] [finetune_khmer_gpt.py](file:///Users/rithsila/orca/index-tts/tools/finetune_khmer_gpt.py)

1. **Freeze Speaker & Emotion Conditioning (`--freeze-conditioning`, default `True`):**
   ```python
   CONDITIONING_MODULE_NAMES = (
       "spk_emb_proj",
       "emo_conditioning_encoder",
       "emo_perceiver_encoder",
       "emovec_layer",
       "emo_layer",
   )

   def freeze_conditioning_modules(gpt: UnifiedVoice) -> int:
       frozen = 0
       for name in CONDITIONING_MODULE_NAMES:
           mod = getattr(gpt, name, None)
           if mod is not None:
               mod.eval()
               for param in mod.parameters():
                   param.requires_grad = False
                   frozen += param.numel()
       return frozen
   ```
   - Keep those frozen submodules in `.eval()` after every `gpt.train()` call so Conformer dropout never perturbs conditioning latents.

2. **Fix Train/Inference Sequence Layout Mismatch (`compute_gpt_training_loss`):**
   - Replace unmasked right-padded `[cond][START, text, STOP, STOP...STOP][START_MEL, mel, STOP]` with **exact inference-aligned left-padded text + explicit `attention_mask`**:
     ```python
     # Per sample i in batch (matches UnifiedVoice.prepare_gpt_inputs):
     #   [left_text_pad (mask=0)] [cond (3 tokens, mask=1)] [START_TEXT, text_i, STOP_TEXT (mask=1)]
     #   [START_MEL, mel_i, STOP_MEL (mask=1)] [right_mel_pad (mask=0)]
     ```
   - Pass `attention_mask` directly to `gpt.gpt(inputs_embeds=emb, attention_mask=attn_mask, return_dict=True)`.
   - Compute `text_loss` and `mel_loss` strictly on valid non-padded token positions (`ignore_index=-100`).
   - Result: `START_MEL` is **always** immediately adjacent to the single `STOP_TEXT` token during both training and inference.

3. **Pre-Computed `emo_vec` + Sharded Feature Storage (`--precompute-emo-vec`, `--shard-size 2000`):**
   - During `extract`, load frozen base `checkpoints_25/gpt.pth` in `.eval()` mode to compute `emo_vec = gpt.get_emovec(w2v_feat.transpose(1, 2), w2v_len)` (`shape=(1280,)`, `float16`, **`2.5 KB`**) instead of storing `w2v_feat` (`~1 MB`).
   - Save shards (`shards/train_0000.pt`, 2,000 items/shard) + `train_shards.json` / `val_shards.json` index.
   - `KhmerFeatureDataset` supports **both** v1 per-file `*_index.jsonl` (`w2v_feat`) and v2 sharded `*_shards.json` (`emo_vec`) for full backward compatibility.
   - Impact: `500h` (`~250,000` clips) shrinks from **`~250 GB` -> `~2.5 GB`**, and training runs **~2x faster**.

4. **80% Khmer / 20% ZH+EN Replay Mixing & Per-Language Validation (`--replay-features-dir`, `--replay-ratio 0.2`):**
   - Add `ReplayMixedDataset` / epoch sampler mixing all Khmer training shards with sampled ZH/EN replay items at `--replay-ratio 0.2` every epoch.
   - Log per-language validation losses: `val_loss_all`, `val_loss_km`, `val_loss_zh`, `val_loss_en`.

5. **Crash-Safe Resume & Periodic Step Checkpointing (`--resume-state`, `--save-every-steps 2000`):**
   - Save `train_state.pt` (model, optimizer, scheduler, epoch, global_step, best_val_loss, RNG state) + `gpt_latest.pth` every `--save-every-steps` and every epoch.
   - Enable `torch.backends.cuda.matmul.allow_tf32 = True` and `pin_memory=True` on CUDA.

#### [MODIFY] [test_finetune_khmer_gpt.py](file:///Users/rithsila/orca/index-tts/tests/test_finetune_khmer_gpt.py)
- Add CPU unit tests verifying:
  1. `freeze_conditioning_modules` keeps all 5 conditioning modules bit-exact (`torch.equal`) after `optimizer.step()`.
  2. Left-padded masked `compute_gpt_training_loss` gives identical per-sample loss whether a short clip is evaluated alone (`batch_size=1`) or batched with a much longer clip (`batch_size=2`).
  3. Pre-computed `emo_vec` + sharded dataset round-trip matches live `w2v_feat` computation.
  4. `ReplayMixedDataset` honors the configured Khmer/replay ratio.
  5. `--resume-state` restores epoch, step, optimizer, and scheduler cleanly.

---

### Component 4: Dataset Plan, Cloud Budget & Pre-Flight Runbook

| Dataset | Language | Est. Hours | Access | Role |
| :--- | :--- | :--- | :--- | :--- |
| `NTQAI/nxkmer-tts-450` | `km` | ~212h | `gated=auto` (instant) | Clean multi-speaker Khmer TTS core |
| `OpenSLR-42` + `FLEURS km_kh` | `km` | ~57h | Public (already used) | Baseline clean Khmer |
| `Digital-Divide-Data/khmer-speech-dataset` | `km` | ~700h | `gated=manual` (request today) | Large-scale Khmer phonetic diversity |
| `Digital-Divide-Data/khm-asr-cultural` | `km` | ~1,062h | `gated=manual` (request today) | Natural cultural Khmer vocabulary |
| `amphion/Emilia-Dataset` (streamed subset) | `zh`, `en` | ~100h (50h+50h) | `gated=auto` (instant) | Expressive cross-lingual replay |
| User Khmer movies/podcasts (optional) | `km` | 30–100h | Local | Expressive acting & dubbing prosody |

**Staged Cloud Budget (Vast.ai RTX 5090 @ ~$0.40–$0.50/hr):**
- **Pre-Flight Smoke Test (`$0.50`, ~15 min):** Extract 200 KM + 50 ZH/EN clips, train 2 epochs + resume 1 epoch, verify bit-exact conditioning freeze, `val_loss_km` drop, and stable `val_loss_zh`/`en`.
- **Stage 1 (~370h: 270h KM + 100h ZH/EN replay):**
  - Extraction: ~3–4h (~`$2`), produces `~2.5 GB` sharded features -> upload to private HF dataset repo (`rithsila/indextts-2.5-khmer-features-v2`).
  - Training (6–8 epochs, `batch_size=16`, `grad_accum=2`, `lr=2e-5`, `bf16`, frozen conditioning): ~16–22h (~`$8–$12`).
  - **Stop & Listen Gate:** Download `gpt_best.pth`, run 4-axis benchmark. Only proceed to Stage 2 if more data is still needed.
- **Stage 2 (if needed — scale to 1,000h+ with `Digital-Divide-Data` + expressive movies):**
  - Extraction: ~6–8h (~`$3–$4`), `~6 GB` shards.
  - Training (4–6 epochs on 1–2× RTX 5090): ~30–45h (~`$20–$40`).

---

## Verification Plan

### Automated Tests (Mac / CPU — Must Pass 100% Before Any GPU Rental)
```bash
uv run --extra test pytest -m "not gpu"
```
Must verify:
1. All existing `209+` tests pass.
2. New unit tests for `km_tn.py`, `prepare_khmer_dataset.py` (quality filters, `--lang`, `--max-hours`, `--val-by-speaker`), and `finetune_khmer_gpt.py` (frozen conditioning, zero-leakage left-padded loss, sharded `emo_vec`, replay mixing, resume state) all pass.
3. Exact padding-invariance test: `loss(short_item alone) == loss(short_item batched with long_item)` within `1e-4`.
4. Exact conditioning-freeze test: after backward + `optimizer.step()`, all 5 conditioning modules are bit-for-bit identical to base weights.

### Pre-Flight Smoke Gate (Before Full Run)
Run `extract` + `train` (2 epochs) + `--resume-state` (1 more epoch) on a 250-clip subset (`200 km + 50 zh/en`) and confirm:
1. Sharded feature size is `< 20 MB` (verifies `emo_vec` compression works).
2. `val_loss_km` decreases while `val_loss_zh` and `val_loss_en` remain stable.
3. Resumed epoch continues LR schedule and step counter cleanly.

### Manual Listening Benchmark (4-Axis Quality Gate After Stage 1)
Run all 4 tests on the exact same benchmark clips and compare against v1:
1. **Native Khmer clarity & normalization:** `tools/test_all_languages.py --langs km` with [អំបិល.wav](file:///Users/rithsila/Downloads/អំបិល.wav) (natural Khmer accent, correct `08:30` and numbers).
2. **Emotion vector control (`feat1.pt`):** Same-sentence A/B (`1_neutral`, `2_happy`, `3_angry`, `4_sad`) must clearly change emotional tone.
3. **Cross-lingual movie dubbing (`ZH -> KM`):** [China emotion control test.wav](file:///Users/rithsila/Downloads/China%20emotion%20control%20test.wav) must preserve the Chinese character voice and emotion in crisp Khmer.
4. **Non-regression check:** `tools/test_all_languages.py --langs zh,en,km` must keep clean Chinese and English voices.
