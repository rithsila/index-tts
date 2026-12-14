# Khmer Accent Analysis (v3, 2026-12-13)

Question: v3 greedy with no spaces sounds best, but the Khmer still sounds foreign. Why?

## Short answer

1. **The model speaks too fast with `ref_km.wav`.** On 8 val clips it makes only 0.68x of the real length. Fast speech may cut vowels and final sounds (for example `ព្រឹក`→`ព្រេក`, `តូច`→`តូទ`, `មិញ`→`មិន`). These examples are not measured (no ASR test). This is a likely cause, not yet proven by listening.
2. **The emotion vector (emo_vec) from the ref causes the speed problem.** Keep the ref voice (campplus) but use the data-average emo_vec, and the length is correct (1.02x).
3. **Fix to test now: add "calm" in emo_vector.** Raw calm 0.4–0.6 gives about 10–11 Khmer chars/s. Training data speed is 10.8 chars/s.
4. **The ref voice is out of distribution.** Its campplus vector has max cosine 0.59 to any training clip. All tests used this one clip.
5. **Keep greedy and no spaces.** Training text has no spaces and no punctuation. `repetition_penalty` does not change greedy output.

---

## 1. Listen first (no WebUI needed)

Files are in `outputs/accent_check/`. Text: `កាលពីព្រឹកមិញខ្ញុំបានចូលហាងកាហ្វេតូចមួយ` (39 chars). v3, greedy, ref `ref_km.wav`, real `infer()` path.

| File | Raw calm | Length | Khmer chars/s |
|---|---|---|---|
| `calm_0.0.wav` | 0.0 (same as no vector) | 2.83 s | 13.8 (too fast) |
| `calm_0.4.wav` | 0.4 | 3.51 s | 11.1 |
| `calm_0.6.wav` | 0.6 | 3.87 s | 10.1 |
| `calm_0.8.wav` | 0.8 | 4.34 s | 9.0 (maybe too slow) |
| `calm_0.0_dur1.37.wav` | 0.0 + `duration_factor` 1.37 | 3.88 s | 10.1 (control) |

`calm_0.0_dur1.37.wav` is a control. It uses the **same GPT codes** as `calm_0.0.wav`. Only s2mel stretches them to the `calm_0.6` length. So it is slow. If the fast GPT dropped sounds, stretching will not bring them back.

Real codes vs GPT codes (clip `nxkmer-tts-450_train_012353`, 114 chars, same voice):

| File | What | Length | vs real |
|---|---|---|---|
| `copysynth_0_nxkmer-tts-450_train_012353.wav` | real codes → s2mel → BigVGAN | 9.64 s | 1.00 |
| `gpt_0_nxkmer-tts-450_train_012353.wav` | GPT, no emo vector | 5.64 s | 0.59 (too fast) |
| `gpt_0_calm0.6.wav` | GPT, raw calm 0.6 | 8.22 s | 0.85 |

Note: 9.64 s and 5.64 s are code counts ÷ 25. The real file lengths are 9.625 s and 5.631 s (less than 0.02 s difference).

Warning: the old pair (copy-synth vs `gpt_0`) is not fair. `gpt_0` is much faster. Compare copy-synth with `gpt_0_calm0.6.wav` instead. This is a closer pair, not a speed-matched one (0.85x). Optional: make a matched file with calm 0.6 + `duration_factor≈1.17`.

The exact commands and how to read them are in section 1b.

## 1b. Listening test

Use headphones. Run each step from the repo root. Each step takes under 1 minute.

Step 1. Speed sweep (same text, calm 0.0 → 0.8):

```bash
afplay outputs/accent_check/calm_0.0.wav; afplay outputs/accent_check/calm_0.4.wav; afplay outputs/accent_check/calm_0.6.wav; afplay outputs/accent_check/calm_0.8.wav
```

Read: write down the best calm value. Write "native" or "foreign" for it.

Step 2. Stretch vs calm (both 3.9 s long):

```bash
afplay outputs/accent_check/calm_0.0_dur1.37.wav; afplay outputs/accent_check/calm_0.6.wav
```

Read:

1. Both sound the same → only audio speed matters. `duration_factor` is enough.
2. `calm_0.6` sounds clearer (full vowels, final sounds) → more codes and/or a calmer emotion help. Either way, use calm in emo_vector.
3. Both sound foreign → speed is not the main cause. Go to step 3.

Step 3. Real codes vs GPT codes (closer pair, 0.85x, not speed-matched):

```bash
afplay outputs/accent_check/copysynth_0_nxkmer-tts-450_train_012353.wav; afplay outputs/accent_check/gpt_0_calm0.6.wav
```

Read:

1. Copy-synth native, GPT foreign → the GPT codes are wrong (phones, not only speed). Fix the GPT.
2. Both foreign → s2mel/BigVGAN lose Khmer detail, or the ref voice causes it (copy-synth also uses `ref_km` as the s2mel prompt). Try a clean NXKMER ref before fine-tuning s2mel. GPT training cannot fix this.
3. Both native → the GPT is fine at calm 0.6. Use calm as the Khmer default.

Optional (old unfair pair, shows the speed effect only):

```bash
afplay outputs/accent_check/gpt_0_nxkmer-tts-450_train_012353.wav; afplay outputs/accent_check/gpt_0_calm0.6.wav
```

---

## 2. Evidence

### F1. 8-clip test: emo_vec controls speed (strong)

Total codes over 8 val clips (real = 1,217 codes). Greedy, v3.

| campplus from | emo_vec from | Codes | Ratio vs real | Range per clip |
|---|---|---|---|---|
| clip itself | clip itself | 1,142 | 0.94 | 0.86–1.02 |
| random other clip | same other clip | 1,030 | 0.85 | 0.42–1.28 |
| data average | data average | 1,295 | 1.06 | 0.80–1.48 |
| `ref_km` | `ref_km` | 822 | **0.68** | 0.49–0.97 |
| `ref_km` | data average | 1,236 | **1.02** | 0.76–1.43 |

1. Only changing emo_vec (last 2 rows) moves the ratio from 0.68 to 1.02.
2. So campplus from `ref_km` is not the main speed problem.
3. Test sentence (39 chars): `ref_km` 72 codes, `ref_km` + average emo_vec 98 codes. 25 codes = 1 s.

### F2. Calm emo_vector fixes speed (strong for length, accent not checked)

`calm` = slot 8 of emo_vector. Raw weight passed to `infer()`.

1. Test sentence: calm 0.0 = 72 codes, 0.6 = 95, 1.0 = 121.
2. 4 val clips (real 568 codes): calm 0.6 = 516 (**0.91**), calm 1.0 = 642 (1.13).
3. Real `infer()` audio: see the table in section 1. Calm 0.4–0.6 is near 10.8 chars/s.
4. Long clip 012353 (114 chars): no vector 5.64 s (0.59x), calm 0.6 8.22 s (0.85x), real 9.64 s. Calm 0.6 helps but is still a bit fast on long text.
5. Calm changes the emotion, not only the speed. So step 2 in section 1b (stretch control) is needed to split "speed" from "calm emotion".
6. Code: `indextts/infer_v2_5.py` L671–682 and L772–773: `emovec = emovec_mat + (1 - sum(weights)) * ref_emovec`. So calm 0.6 keeps only 40% of the ref emotion.

### F3. The ref is unusual (medium)

1. campplus of `ref_km`: max cosine 0.59, mean 0.25 vs 5,398 training items. Below the 0.6 "same speaker" line.
2. emo_vec of `ref_km`: distance from data mean 12.1. Data median 8.8, p95 14.9. So it is unusual but not extreme.
3. Pitch spread: ref 8.7 semitones, a real NXKMER clip 4.2. The ref is much more dramatic than read speech.
4. `ref_km.wav`, `ref_long.wav`, `ref_ambel.wav` are the same file (same MD5). Every v1/v2/v3 test used one voice.

### F4. Text and decoding (strong)

1. Training text: 0 of 5,398 items end with `.` or `។`. Only 263 have spaces. So "no space" is better.
2. Greedy with `repetition_penalty` 10, 5, 2, 1.2 → same 65 codes. Real Khmer codes almost never repeat.
3. Keep greedy (`do_sample=False, num_beams=1`). Sampling adds random code errors.

---

## 3. Corrections to the earlier version

1. Old: "both campplus and emo_vec push speed; emo_vec more". New: **emo_vec is the main cause.** The old claim came from 1 clip. With 8 clips, `ref_km` campplus + average emo_vec = 1.02x.
2. Old: "ref_km full = 0.59x". That was 1 long clip. The 8-clip average is **0.68x** (range 0.49–0.97).
3. Old: "fix with a calm emo reference clip". New: **the built-in `calm` emo_vector works** and needs no other audio.
4. WebUI warning: the WebUI multiplies calm by 0.5625 (`normalize_emo_vec`, L495–509) and then by "emotion weight" (default 0.65). Slider calm 1.0 + weight 0.65 = raw 0.37 only. Raw 0.6 is not possible in the WebUI (max 0.5625 with weight 1.0).
5. "Frozen conditioning keeps Chinese prosody" is still not supported. Only `spk_emb_proj` and `emo_*` were frozen; the transformer was trained.

---

## 4. Next steps

Local, free:

1. Do the listening test in section 1b (3 steps, about 3 min). Write: best calm value, native or foreign, and the result of each step.
2. If calm fixes the accent → set Khmer default: greedy, no spaces, raw calm 0.4–0.6.
3. Try 2–3 calm, clean Khmer refs from `NTQAI/nxkmer-tts-450` test split. Check speed ≈ 11 chars/s.

Vast.ai (only if calm does not fix it):

1. Retrain Stage B 1–2 epochs from v3 with **cross-utterance conditioning**: campplus/emo_vec from another clip of the same speaker. Cost ≈ $1.5–3.
2. If copy-synth sounds foreign even with a clean NXKMER ref → fine-tune s2mel on Khmer instead. Plan it separately.

---

## Method notes

1. Scripts ran from `/tmp` (not committed): `rv_cond_test.py` (8-clip table), `rv_calm_test.py` (calm codes), `calm_sweep.py` (calm WAVs via `IndexTTS2.infer`), `control_pair.py` (`gpt_0_calm0.6.wav`, `calm_0.0_dur1.37.wav`; results in `outputs/accent_check/results_control.json`).
2. Model: `checkpoints_25/khmer_v3/gpt.pth` + `checkpoints_25/config_khmer_v3.yaml`, `mps`, one model at a time.
3. Data: local shards `outputs/tok_check_v3/km_all_features/shards/*.pt` (5,398 items, 95% NXKMER).
4. Few clips (8 and 4). Mac was swapping. Treat numbers as strong hints, not final proof.

---

## 4. Reference voice test (2026-12-13, listened by user)

Setup: v3, greedy (`do_sample=False`, `num_beams=1`), ref `News today.wav` (10.6 s, SNR ~24 dB, 0% clip). Scores: speaker cosine × 100 vs the ref. Script: `outputs/voice_match/run.py` (not committed).

| file | speed | CAMPPlus | WavLM-SV |
|---|---|---|---|
| s1 own emotion | 14.2 chars/s | 89.1% | 97.3% |
| s1 calm 0.6 | 10.7 chars/s | 78.9% | 92.5% |
| s2 own emotion | 16.4 chars/s | 87.7% | 96.1% |
| s2 calm 0.6 | 11.9 chars/s | 82.0% | 94.6% |
| control: news vs movie ref (2 people) | — | 11.5% | 84.0% |

User verdict:

1. Best so far: `news__s1__own` (clean 10 s news ref, own emotion, greedy).
2. A clean real-speaker ref helps a lot vs `ref_km.wav` (out-of-distribution voice, very strong emotion).
3. Calm 0.6 fixes speed but lowers voice match ~7–10 points and did not sound better.
4. **All outputs still have a broken (foreign) Khmer accent.** User believes the main cause is now the **training dataset** (95% NXKMER, short effective training), not the reference or decoding.

Next (v4, plan first): audit the Khmer dataset (speaker mix, native quality, transcript match, final consonants `-ច/-ញ`, clusters like `ហ្វ`), then decide on cleaner native data and longer training.

---

## 5. v4 gates: data and decoder checks (2026-12-14, listened by user)

Scripts and audio: `outputs/v4_gates/` (not committed).

**Data facts:**
1. NXKMER has 455 h, 101,316 clips, 38 native speakers. v2/v3 used only about 123 h (58,261 clips).
2. Cause: `--max-duration 14.5` keeps 57% of clips but only 27% of hours. NXKMER clips average 16.0 s (median 12.3 s, max 40 s). The model limit is 1815 codes (about 72 s).
3. Final `-ច` / `-ញ` are common (3,153 / 1,707 in 5.4k clips), so rare data is not the cause.
4. FLEURS had 0 clips in the local sample. Check before the next prep.
5. Some NXKMER transcripts look wrong (for example `ពោះ` for `ព្រោះ`). The user has not confirmed this yet.

**Listening gates (user verdict):**

| test | result |
|---|---|
| Raw NXKMER (5 speakers) | ✅ native |
| Ladder clip 2/3/5: L1 vocoder, L2 s2mel own voice, L3 + 25 Hz codes | ✅ native |
| L4: speaker 067 codes + news voice prompt (copy-synth) | ❌ not native |
| B1 news sample + own style / B2 own sample + news style | ✅ native, but they still sound like the NXKMER speaker (80–91%), not the news voice |
| **A: v3 GPT + ref (NXKMER 067, NXKMER 073, News today)** | ✅ **all 3 acceptable**. News output = 89% CAMPPlus match to the news voice |

**Conclusion:**
1. The vocoder, s2mel, and 25 Hz codes keep native Khmer.
2. L4 fails because the codes of one speaker are forced into another voice. Normal inference never does this, because the GPT makes codes for the target voice. So copy-synth with a different voice is **not a fair gate**.
3. Current accepted setup: v3 + clean 10 s native ref + no emo vector + greedy (`do_sample=False`, `num_beams=1`).
4. No paid training now. v4-lite later (about $1.8–2.3: +100 h NXKMER clips of 14.5–25 s, features extracted on the Mac, 2 epochs from v3 on Vast) only to fix specific wrong words.
