# Khmer Dataset Expansion & Training Plan (Simple English)

Goal: Expand Khmer (`km`) training data from **2.72 hours** to **15–25 hours** (male + female voices, natural Khmer text) and re-train IndexTTS-2.5 GPT LoRA on `win-pc` for clear Khmer speech.

---

## 1. Why We Need More Data (Current vs Target)

| Metric | Current (Run 1) | Target (Run 2) |
| :--- | :--- | :--- |
| **Data** | OpenSLR-42 only (2,906 clips, **2.72 hours**) | **15–25 hours** combined |
| **Voices** | Male-only | Male + female, multi-speaker |
| **Text spacing** | Spaces between every Khmer word | Natural Khmer text + spaced text |
| **Validation loss** | `val_loss = 4.63` (Epoch 20) | **`val_loss < 3.5`** |
| **Voice quality** | Weak / unnatural | Clear, natural Khmer speech |

---

## 2. Hours Needed & How Voice Reference Works

### Hours Needed vs Voice Quality

| Hours of Clean Khmer Audio | Expected Voice Quality |
| :--- | :--- |
| **2–3 hours** *(current)* | Weak / broken pronunciation |
| **15–30 hours** *(FLEURS + Iany + OpenSLR-42)* | Clear, understandable Khmer speech |
| **50–100 hours** *(+ `rinabuoy/khmer-speech-dataset`)* | Natural, smooth, close to EN / ZH / JA |
| **500+ hours** *(full multi-speaker)* | Commercial / studio level |

*Note:* Official EN, ZH, and JA models used **tens of thousands of hours**. Because we fine-tune on top of that trained model, Khmer only needs **15–100 hours** of clean audio + accurate text.

### Voice Reference (Microphone) vs Training

- Speaking into **`Voice Reference`** in WebUI does **not** train the model — it only clones that speaker's tone for one **`Synthesize`** click.
- Training runs offline with `tools/finetune_khmer_gpt.py` on saved `.wav` + text datasets (`outputs/khmer_combined`).
- Once Khmer is trained, a clean **5–10 second** microphone clip in **`Voice Reference`** is enough to clone your own voice.

---

## 3. Verified Open Khmer Datasets (Ungated, Ready to Download)

| Dataset | Repo / Source | Clips & Hours | Columns | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **OpenSLR-42** | `km_kh_male.zip` | 2,906 clips (~2.72h) | `utt_id`, `text` | Male-only. Already prepared in `outputs/khmer_dataset`. |
| **Google FLEURS** | `google/fleurs` (`km_kh`, `refs/convert/parquet`) | 2,772 clips (`train` 1,675 + `validation` 326 + `test` 771, ~10h) | `audio`, `raw_transcription`, `gender` | Male + female. Use `--max-duration 20.0` (many clips are 12–20s). |
| **Iany Khmer Voice** | `sengtha/iany-khmer-voice` (CC-BY-SA-4.0) | 5,629 clips (~6–8h) | `audio`, `sentence`, `speaker`, `gender` | Multi-speaker Khmer audio. |
| **Khmer Speech Dataset** | `rinabuoy/khmer-speech-dataset` (CC-BY-SA-4.0) | 437,524 clips total | `audio`, `transcript`, `speaker_id`, `duration` | Use `--streaming --limit 5000` (or `10000`, ~10–20h) to save disk space. |
| **Mozilla Common Voice** *(Optional)* | Local export (`km`) | Varies | `path`, `sentence`, `client_id` | Gated download. Use `--dataset local` after downloading manually. |

**Skip:** `Kimang18/compact-DDD-Cambodia-khmer-speech-dataset-v0-2-0` — only contains `token_ids` and `audio`, with no Khmer text column.

---

## 4. Phase A: Code Updates on Mac (~15 min)

1. Update `tools/prepare_khmer_dataset.py`:
   - Load `google/fleurs` from parquet (`revision="refs/convert/parquet"`) so it works on `datasets>=4.0`, and support `--split all` (`train+validation+test`).
   - Add `--dataset hf` generic HuggingFace loader (`--hf-repo`, `--hf-config`, `--text-col`, `--speaker-col`, `--streaming`) for `sengtha/iany-khmer-voice` and `rinabuoy/khmer-speech-dataset`.
   - Add `--merge <dir1> <dir2> ...` mode to combine multiple prepared dataset folders into `outputs/khmer_combined` (copying or referencing WAVs cleanly, de-duplicating IDs, and rebuilding `train.jsonl`, `val.jsonl`, and `summary.json`).
   - Handle Khmer word-spacing differences: OpenSLR-42 has spaces between every word, while FLEURS and normal user input use natural Khmer spacing.
2. Add offline unit tests in `tests/test_prepare_khmer_dataset.py`.
3. Run Mac non-GPU tests:
   ```bash
   uv run --extra test pytest -m "not gpu"
   ```
4. Commit and push to `feat/khmer-support`, then run `git pull` on `win-pc`.

---

## 5. Phase B: Download, Merge & Extract on `win-pc` (~45–60 min)

Run these commands inside `C:\Users\$\index-tts` on `win-pc`:

1. **Prepare Google FLEURS (~10 min):**
   ```cmd
   uv run --with datasets python tools/prepare_khmer_dataset.py --dataset fleurs --split all --max-duration 20.0 --output-dir outputs/khmer_fleurs
   ```
2. **Prepare Iany Khmer Voice (~10 min):**
   ```cmd
   uv run --with datasets python tools/prepare_khmer_dataset.py --dataset hf --hf-repo sengtha/iany-khmer-voice --text-col sentence --speaker-col speaker --output-dir outputs/khmer_iany
   ```
3. **Optional — Stream Khmer Speech Dataset (~15 min):**
   ```cmd
   uv run --with datasets python tools/prepare_khmer_dataset.py --dataset hf --hf-repo rinabuoy/khmer-speech-dataset --text-col transcript --speaker-col speaker_id --streaming --limit 5000 --output-dir outputs/khmer_rinabuoy
   ```
4. **Merge prepared datasets (~1 min):**
   ```cmd
   uv run python tools/prepare_khmer_dataset.py --merge outputs/khmer_dataset outputs/khmer_fleurs outputs/khmer_iany outputs/khmer_rinabuoy --output-dir outputs/khmer_combined
   ```
5. **Extract frozen features (~25–45 min):**
   ```cmd
   uv run python -X utf8 tools/finetune_khmer_gpt.py extract --dataset-dir outputs/khmer_combined --features-dir outputs/khmer_features_v2 --model-dir checkpoints_25
   ```

---

## 6. Phase C: Re-train LoRA GPT on `win-pc` (~2–4 hours)

> **Important:** Restore the original base checkpoint (`checkpoints_25\gpt.pth.bak` -> `checkpoints_25\gpt.pth`) **before** training so LoRA starts from clean IndexTTS-2.5 weights, not the weak 2.72h checkpoint.

1. **Restore base GPT weights (~10 sec):**
   ```cmd
   copy /Y checkpoints_25\gpt.pth.bak checkpoints_25\gpt.pth
   ```
2. **Train LoRA GPT (~2–4 hours):**
   ```cmd
   uv run python -X utf8 tools/finetune_khmer_gpt.py train --features-dir outputs/khmer_features_v2 --output-dir outputs/khmer_gpt_ckpt_v2 --model-dir checkpoints_25 --lora --lora-r 32 --lora-alpha 64 --epochs 30 --batch-size 2 --grad-accum 16 --lr 1e-4 --num-workers 0 --bf16
   ```
3. **Install best checkpoint (~10 sec):**
   ```cmd
   copy /Y outputs\khmer_gpt_ckpt_v2\gpt_best.pth checkpoints_25\gpt.pth
   ```

---

## 7. Phase D: Test in WebUI (~5 min)

1. Start WebUI on `win-pc`:
   ```cmd
   uv run --extra webui python -X utf8 webui.py --model_dir checkpoints_25 --version 2.5 --fp16 --host 127.0.0.1 --port 7860
   ```
2. Open `http://127.0.0.1:7860` on Mac (via SSH tunnel).
3. Upload a **5–8 second** clean Khmer reference WAV in Voice Reference.
4. Select language `KM` and test normal Khmer sentences.
5. **Success check:** `val_loss < 3.5` and clear, natural Khmer speech.
