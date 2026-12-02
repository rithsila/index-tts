---
name: indextts-testing-webui
description: >-
  Use when writing or fixing non-GPU unit tests, WebUI Gradio event handlers,
  audio WAV saving tests, or pre-commit check failures in IndexTTS.
---

# IndexTTS Non-GPU Testing & WebUI Guards

Follow these repo-specific constraints so CI (`-m "not gpu"`), Mac local runs, and `.git/hooks/pre-commit` stay fast and reliable.

## Key Constraints

1. **Test isolation (`-m "not gpu"`):**
   - Decorate tests that need CUDA or downloaded checkpoints with `@pytest.mark.gpu`.
   - Always run tests via `uv run --extra test pytest -m "not gpu"`.

2. **WebUI static AST testing (`webui.py`):**
   - **Never** `import webui` inside non-GPU tests (`gradio` is an optional `--extra webui` dependency and `webui.py` initializes models on import).
   - Parse `webui.py` with `ast.parse` (see `tests/test_webui_syntax.py` and `tests/test_webui_handlers.py`).
   - Keep these Gradio invariants intact when editing `webui.py`:
     - Helpers whose return value is subscripted (`x = fn(...)`; `x[0]`) must never return a bare `gr.update()` skip sentinel.
     - Multi-output handlers must never return `{}` on early exit.
     - `duration_factor` and `lang_dropdown` stay gated under `if IS_V25:` with `gr.State` fallbacks in the `else:` branch.

3. **CPU tests for `UnifiedVoice` (`indextts/gpt/model_v2.py`):**
   - Construct a tiny model (`layers=2`, `model_dim=64`, `heads=2`, `spk_cond_mode="campplus"`, `checkpointing=False`) with `emo_condition_module={"output_size": 64, "linear_units": 128, "attention_heads": 2, "num_blocks": 1, "input_layer": "linear", "perceiver_mult": 2}` and `w2v_feat` shape `(B, T, 1024)` (see `tests/test_finetune_khmer_gpt.py`).

4. **Pre-commit hook (`.git/hooks/pre-commit`):**
   - Blocks committing `.serena/*` or `.env*` (except `.env.example`).
   - Runs `python3 -m py_compile` and `uv run --extra test pytest -m "not gpu" -q` whenever `.py` files are staged.

## Validation

```bash
uv run --extra test pytest -m "not gpu" -v
```
