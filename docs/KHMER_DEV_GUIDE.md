# Khmer Support Guide for IndexTTS-2.5 (Simple English)

This guide helps you and any AI assistant add **Khmer (`km`)** language support to **IndexTTS-2.5** and share your work back cleanly.

---

## 1. Goal & Rules for AI Assistants

**Goal:** Make IndexTTS-2.5 read and speak Khmer (`km`) text clearly (text cleanup, WebUI menu, and later model fine-tuning on a cloud GPU).

When you start a chat with an AI tool, follow these rules:
- **Use simple English:** Short sentences, plain words, and clear steps. Explain any tech word in 1 line.
- **Make small, tested steps:** Change one small part at a time and run tests after each change.
- **Keep `main` clean:** Always work on the `feat/khmer-support` branch. Do not touch unrelated files or commit local tool folders like `.serena/`. This keeps future Pull Requests (PRs) clean for the official repo.
- **Use `uv` for commands:** Do not mix `conda` or manual `pip` installs with `uv`.

---

## 2. Project Map (Chinese Comments in Simple English)

Here is how text becomes speech in IndexTTS-2.5, with all important Chinese comments translated into simple English:

| File | What it does | Notes for Khmer (`km`) |
| :--- | :--- | :--- |
| `indextts/utils/tokenizer.py` | Turns text into numbers (tokens) for the AI model. | **Good news:** Line 76 already has `"km": "khmer"`, `LANGUAGE_DICT` maps `"km"` via `lang_to_token()`, and `get_encoding()` builds the `<|km|>` token. `WhisperTokenizer.tokenize()` (lines 222–250) groups up to 4 byte tokens together so multi-byte letters do not break into garbled text. |
| `indextts/utils/front.py` | Cleans punctuation (`TextNormalizer.char_rep_map`, lines 16–52) and handles Chinese/English text rules, pinyin tones, and custom word lists (glossary). | Needs Khmer punctuation rules later (for example `។`, `៕`, `៖`, `ៗ`) so long Khmer sentences split cleanly. |
| `indextts/utils/nemo_tn.py` | Turns numbers, dates, and symbols (like `25%`) into spoken words using `nemo_text_processing`. | `_SERVICE_TO_NEMO` only lists `ar`, `zh`, `es`, `en` (line 49). Languages not in this map (like Japanese `ja`, or Khmer `km`) safely pass through unchanged. Because NeMo has no Khmer grammar, we will build a small Khmer normalizer later. |
| `indextts/infer_v2_5.py` | Main IndexTTS-2.5 speech generator (`infer_generator`, lines 695–725). | Adds `lang_prefix = f"<|{lang.lower()}|> "`, cleans punctuation, runs text normalization (`zh`/`zhen`/`en` via `TextNormalizer`, `ja`/`es` via `nemo_text_normalize`), splits text with `split_text_by_tokens()`, encodes tokens with `self.tokenizer`, and converts `lang` with `lang_to_token(lang)`. |
| `webui.py` | Runs the browser interface (Gradio WebUI). | Line 813–817 shows `lang_dropdown` with `choices=["ZH", "EN", "JA", "AR", "ES"]` for v2.5. UI text translations live in `tools/i18n/locale/` (`en_US.json`, `zh_CN.json`, etc.). |

---

## 3. 4-Phase Roadmap (Do in Order)

### Phase 1: Setup & AI Guide (Done)
- Create branch `feat/khmer-support`.
- Save this guide at `docs/KHMER_DEV_GUIDE.md`.

### Phase 2: Khmer Text & WebUI (On your Mac, no GPU needed)
- Add Khmer punctuation cleanup (`។`, `៕`, `៖`, `ៗ`) so sentences split well.
- Add a small Khmer text normalizer (turn Khmer digits `០-៩`, dates, and symbols into Khmer words).
- Connect Khmer (`km`) in `indextts/infer_v2_5.py`.
- Add `"KM"` to `lang_dropdown` in `webui.py` and optionally add `tools/i18n/locale/km_KH.json`.
- Run non-GPU unit tests (`uv run --extra test pytest -m "not gpu"`).

### Phase 3: Prepare Khmer Speech Data (Mac or Cloud)
- Download free public Khmer audio + text datasets:
  - **OpenSLR-42** (Khmer speech)
  - **Google FLEURS** (`km_kh`)
  - **Mozilla Common Voice** (Khmer)
- Clean audio clips (good volume, clear voice, matching Khmer text) into training pairs.

### Phase 4: Train Khmer Voice on Cloud GPU (RunPod / Vast.ai / Colab)
- **Important:** This repo only has code for *running* the model (inference). Official training scripts are not included.
- Build or use a fine-tuning script for IndexTTS-2.5 GPT weights on the Khmer dataset.
- Train on a cloud NVIDIA GPU (16GB+ VRAM), then test Khmer voice output in the WebUI.

---

## 4. How to Work with AI Each Day (Copy-Paste Prompts)

Copy one prompt below when you are ready for that phase:

**For Phase 2 (Khmer text & WebUI):**
> Read `docs/KHMER_DEV_GUIDE.md`. Keep responses in simple English. On branch `feat/khmer-support`, help me add Phase 2 step by step: Khmer punctuation cleanup, Khmer number/text normalization, `KM` in `webui.py`, and non-GPU unit tests. Do not change unrelated files.

**For Phase 3 (Khmer dataset prep):**
> Read `docs/KHMER_DEV_GUIDE.md`. Keep responses in simple English. Help me write a clean Python script to download and format public Khmer datasets (OpenSLR-42, FLEURS `km_kh`, or Common Voice) into clean audio + text pairs for IndexTTS-2.5 fine-tuning.

**For Phase 4 (Cloud GPU fine-tuning):**
> Read `docs/KHMER_DEV_GUIDE.md`. Keep responses in simple English. Help me prepare a fine-tuning script and step-by-step cloud GPU instructions (RunPod/Vast.ai/Colab) to train IndexTTS-2.5 on my Khmer audio + text dataset.

---

## 5. Safe Commands Cheat Sheet

Run these in your project folder (`/Users/rithsila/orca/index-tts`):

- **Check which branch and files changed:**
  ```bash
  git status
  ```
- **See your exact code changes:**
  ```bash
  git diff
  ```
- **Run non-GPU tests on Mac (safe, fast):**
  ```bash
  uv run --extra test pytest -m "not gpu"
  ```
- **Start WebUI safely on your computer only:**
  ```bash
  uv run webui.py --host 127.0.0.1
  ```
