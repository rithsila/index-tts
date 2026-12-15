# Khmer TTS Status, Benchmarks & Roadmap

Summary of all verified training runs, listening tests, and next steps on branch `feat/khmer-support`.

---

## 1. Current Recommended Setup

- **Model:** Khmer v3 ([rithsila/indextts-2.5-khmer](https://huggingface.co/rithsila/indextts-2.5-khmer))
- **Local files:** `checkpoints_25/khmer_v3/gpt.pth` + `checkpoints_25/config_khmer_v3.yaml`
- **Inference settings:** Clean **5–10 s** native Khmer reference + **greedy decoding** (`do_sample=False`, `num_beams=1`) + **no spaces** between Khmer words + default reference emotion
- **Cost spent so far / remaining Vast credit:** **$3.73** credit left (no Vast instance running)

---

## 2. Version History (v1 -> v2 -> v3 -> v4-lite)

| Version | Tokenizer | Training Data & Setup | Weights | Outcome |
|---|---|---|---|---|
| **v1** | Base byte BPE (60,509 ids) | Unfrozen conditioning | `checkpoints_25/gpt_best.pth` | Learned basic Khmer, but hurt emotion control and Chinese voice cloning |
| **v2** | Base byte BPE (60,509 ids) | ~123 h NXKMER (`--max-duration 14.5`, 58,261 train + 3,398 val) + 20% replay (zh 24,432 / en 22,018), frozen conditioning | `checkpoints_25/gpt.pth` | Preserved emotion & zh/en cloning, but byte-split Khmer caused a foreign accent and dropped clusters |
| **v3 (current)** | Opt-in Khmer char + subscript tokenizer (`indextts/utils/km_tokens.py`, 127 tokens, ids `60509–60635`, total vocab `60636`) | Re-tokenized v2 shards (`rithsila/indextts-2.5-khmer-features-v2`, no re-extraction); Stage A new-text-rows + Stage B full fine-tune (~5h12m) | `checkpoints_25/khmer_v3/gpt.pth` | Clusters dropped from 7 tokens to 2 (0.43 ratio); clearest Khmer so far; accepted with clean 10 s native ref + greedy |
| **v4-lite (planned)** | Same v3 tokenizer (`60636`) | +~100 h longer NXKMER clips (`14.5–25 s`, extracted free on Mac) + token-budget batching & early stopping, max 2 epochs from v3 | Not trained yet | Postponed (~$1.8–2.3 on Vast); only run if real dubbing tests show >30% bad lines |

---

## 3. Verified Audits & Listening Gates

### A. Tokenizer Audit (5,398 training clips)

- **Tokens per letter:** Khmer took **2.21** tokens/letter under v2 bytes vs Chinese **1.17**.
- **Subscript clusters:** `ប្​រ`, `អ្​ន`, `ត្​រ` took **7 tokens** each (~6.9 clusters per clip) before v3; **2 tokens** in v3.
- **Round-trip accuracy:** **0 errors** across 5,398 clips.
- **Chinese overlap:** ~0% (Khmer was not borrowing Chinese tokens).

### B. Reference Voice & Speed Test (`outputs/voice_match/`, `News today.wav` 10.64 s, ~24 dB SNR)

| Reference / Mode | Speed | CAMPPlus Match | WavLM-SV Match | Verdict |
|---|---|---|---|---|
| `ref_km.wav` (dramatic clip, out of distribution) | ~0.68x (8-clip avg, fast) | max cosine 0.59 vs data | — | Foreign/rushed speech caused by ref `emo_vec` |
| `News today.wav` + own emotion (`news__s1__own`) | 14.2 chars/s | **89.1%** | **97.3%** | **Best so far** |
| `News today.wav` + raw calm `0.6` | 10.7 chars/s (normal) | 78.9% | 92.5% | Fixes speed, but lowers speaker match ~7–10 points |
| Control: two different speakers (news vs movie) | — | 11.5% | 84.0% | Confirms CAMPPlus separates speakers cleanly |

### C. Decoder & Data Gates (`outputs/v4_gates/`, user listening verdicts)

| Gate | What was tested | Result | Takeaway |
|---|---|---|---|
| **Raw NXKMER** | 5 random raw clips from 5 speakers | ✅ Native | Source speaker voices sound native |
| **Ladder L1–L3** | Vocoder (L1), s2mel own voice (L2), + 25 Hz codes (L3) | ✅ Native | The decoder chain (codes -> s2mel -> BigVGAN) preserves native Khmer |
| **Ladder L4** | Speaker 067 codes + News voice prompt (copy-synth) | ❌ Not native | Unfair gate: forcing one speaker's codes into a different voice breaks prosody; normal GPT inference never does this |
| **Test A (v3 GPT)** | v3 GPT with NXKMER 067, NXKMER 073, and `News today.wav` | ✅ All 3 pass | News output hit **88.9%** CAMPPlus match to the news voice |

### D. Dataset Audit (`NTQAI/nxkmer-tts-450`)

- **Full dataset:** 455 h, 101,316 clips, 38 native speakers; mean length 16.0 s, median 12.3 s, max 40 s.
- **Why v2/v3 only used ~123 h:** `--max-duration 14.5` kept 57% of clips but only **27% of hours** (model supports up to `max_mel_tokens: 1815`, ~72 s).
- **Final consonants & spelling:** Final `-ច` (3,153) and `-ញ` (1,707) are common in 5.4k clips; rare data is not why `តូច` sounded off. Spelling varies (`្ដ` 1,961 vs `្ត` 1,510), and some transcripts look slightly wrong (needs manual check before v4).
- **FLEURS (`km_kh`, ~53 h):** 0 clips appeared in the sampled local shards; verify before any v4 prep.

---

## 4. IndexTTS v3 vs VoxCPM2 for Khmer Dubbing

| Feature | IndexTTS-2.5 (Khmer v3) | VoxCPM2 |
|---|---|---|
| **Under 1 s character clip** | Runs without crash, but weak voice match (use 5–10 s; join 3–5 short lines) | Weak voice match on <1 s clips |
| **Emotion control** | ✅ **Strong:** separate `emoAudio` or 8-slider `emoVector` | Harder to steer character emotion |
| **Khmer pronunciation** | Acceptable with clean 5–10 s native ref + greedy | Native cloning, weak emotion control |

---

## 5. Next Options & Budget ($3.73 Vast Credit)

1. **Dub 1–2 test scenes now ($0):** Use [KHMER_DUBBING_GUIDE.md](KHMER_DUBBING_GUIDE.md) with WebUI or `indextts-server`. Log any wrong words.
2. **Train v4-lite later (~$1.8–2.3):** Stream +100 h of `14.5–25 s` NXKMER clips on Mac (free extraction overnight), upload shards, then run token-budget batching + early stopping (max 2 epochs) on Vast. Leaves ~$1.5 safety buffer.
3. **Layer-2 custom dataset (optional):** Use `tools/build_movie_dataset.py` to build clean native movie/podcast/news speech (20–50 h) for acting tone. Check copyright rules before sharing any model trained on copyrighted media publicly.

---

## 6. Khmer Documentation Map

| Doc | Use it when you want to... |
|---|---|
| [KHMER_DUBBING_GUIDE.md](KHMER_DUBBING_GUIDE.md) | Run v3 WebUI or HTTP server (`indextts-server`) for dubbing |
| [WEBUI_GUIDE_EN.md](WEBUI_GUIDE_EN.md) / [WEBUI_GUIDE_KM.md](WEBUI_GUIDE_KM.md) | Learn every WebUI button (English / Khmer) |
| [KHMER_ACCENT_ANALYSIS.md](KHMER_ACCENT_ANALYSIS.md) | Read full numbers from speed, emotion, ref, and gate tests |
| [KHMER_V3_TOKENIZER_PLAN.md](KHMER_V3_TOKENIZER_PLAN.md) | Check how the 127 Khmer char/subscript tokens work |
| [KHMER_V3_TRAINING_RUNBOOK.md](KHMER_V3_TRAINING_RUNBOOK.md) | Re-run the v3 Vast.ai training pipeline |
| [KHMER_V4_PLAN.md](KHMER_V4_PLAN.md) | Review the postponed v4 / v4-lite training plan |
