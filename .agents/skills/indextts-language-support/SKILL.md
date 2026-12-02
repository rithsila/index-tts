---
name: indextts-language-support
description: >-
  Use when adding or updating language support (punctuation cleanup, text or
  number normalization, sentence splitting, tokenizer language tokens, WebUI
  language dropdown, or non-GPU language tests) in IndexTTS-2.5.
---

# IndexTTS-2.5 Language Support Workflow

Follow these steps to wire a language code (e.g. `km`, `ja`, `es`) cleanly across the text frontend, inference pipeline, WebUI, and tests.

## Checklist

1. **Tokenizer token (`indextts/utils/tokenizer.py`):**
   - Confirm the ISO code exists in `LANGUAGES` (`lang_to_token()` maps unknown codes to `"common"`).
   - Verify `WhisperTokenizer.tokenize(..., max_token_comb=4)` handles multi-byte UTF-8 sequences without `\ufffd`.

2. **Punctuation cleanup (`indextts/utils/front.py`):**
   - Add language punctuation to `TextNormalizer.char_rep_map` so `self.clean_pattern` normalizes pauses/stops.
   - Always place multi-character sequences (e.g. `"។ល។": "…"`) **before** single-character keys (`"។": "."`).
   - Do not map word-level modifiers (e.g. Khmer repetition sign `ៗ`) to sentence breaks.

3. **Text & number normalizer (`indextts/utils/<lang>_tn.py`):**
   - Prefer a pure Python stdlib module (`re`, `typing`) when NeMo (`indextts/utils/nemo_tn.py`) lacks grammar for the language.
   - Protect `<|...|>` special tokens and `<word|pronunciation>` tags before running regex replacements, and restore them afterward.
   - Note that `clean_pattern` in `front.py` replaces `:` with `,` *before* `infer_generator` runs language normalization.

4. **Inference & sentence splitting (`indextts/infer_v2_5.py`):**
   - Add the language's sentence-ending punctuation to the `re.split` regex in both `IndexTTS2.split_text_by_tokens` and `IndexTTS2.split_text_by_punctuation`.
   - Route `lang.lower() == "<lang>"` inside `IndexTTS2.infer_generator` under `if text_normalization:`.

5. **WebUI dropdown (`webui.py`) & optional i18n (`tools/i18n/locale/`):**
   - Add the uppercase code (e.g. `"KM"`) to `lang_dropdown = gr.Dropdown(choices=[...])` inside the `if IS_V25:` block.

## Validation

Run non-GPU tests (must pass with zero Gradio/checkpoint dependencies):
```bash
uv run --extra test pytest tests/test_<lang>_support.py tests/test_webui_syntax.py tests/test_webui_handlers.py -v
uv run --extra test pytest -m "not gpu"
```
