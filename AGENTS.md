# IndexTTS Workspace Rules

Repository rules and coding patterns for `index-tts` (IndexTTS-2 / IndexTTS-2.5).

## Branch & Workspace Hygiene

- Keep `main` clean for upstream PRs; do Khmer feature work on `feat/khmer-support`.
- Never stage `.serena/`, `outputs/`, `checkpoints*/*` (except `*.yaml`), or `.env*` (blocked by `.git/hooks/pre-commit`).
- Never stage `NOTE.md` or local scratch files containing API/HF tokens (triggers GitHub Push Protection).
- Keep commits small, focused, and free of unrelated file edits.

## Environment & Commands

- Python version: `>=3.10,<3.12` (`.python-version`).
- Always use `uv` instead of `conda` or manual `pip` installs:
  - Run non-GPU tests: `uv run --extra test pytest -m "not gpu"`
  - Run WebUI locally: `uv run --extra webui python webui.py --host 127.0.0.1`
  - Update lockfile after editing `pyproject.toml`: `uv lock`

## Testing Rules

- Mark tests requiring CUDA or downloaded checkpoints with `@pytest.mark.gpu` so CI and Mac dev (`-m "not gpu"`) skip them cleanly.
- Never import `webui.py` in non-GPU tests — importing it requires the optional `gradio` extra and triggers checkpoint loading. Use `ast.parse` checks like `tests/test_webui_syntax.py` and `tests/test_webui_handlers.py`.
- Keep standalone text normalizers (e.g. `indextts/utils/km_tn.py`) stdlib-only (`re`, `typing`) so unit tests run fast without heavy audio/ML imports.
- `tests/` is not a package: never `from tests.test_x import ...`. Copy small helpers (e.g. `_tiny_gpt`) into the new test file instead.

## Codebase Patterns & Pitfalls

- **Text pipeline (`indextts/infer_v2_5.py`):** `clean_pattern` (`indextts/utils/front.py`) runs *before* language-specific normalization (`TextNormalizer`, `nemo_text_normalize`, `normalize_khmer_text`), followed by `apply_pronunciation_annotations` and `split_text_by_tokens`.
- **Punctuation map ordering (`front.py`):** Place multi-character sequences (such as `"។ល។": "…"`) *before* single-character keys (`"។": "."`) in `TextNormalizer.char_rep_map`.
- **Audio saving:** Write 22050 Hz mono 16-bit PCM WAVs via `save_pcm_wav` (`indextts/utils/common.py`) or stdlib `wave` + `int16` scaling; avoid raw `torchaudio.save` with int16 tensors (torchaudio >= 2.9 TorchCodec shim saturates audio).
- **GPT architecture (`indextts/gpt/model_v2.py`):** `UnifiedVoice` uses HuggingFace `Conv1D` (`weight.shape == (in_features, out_features)`), `spk_cond_mode="campplus"`, `lang_embedding`, and `{"model": state_dict}` checkpoints (`indextts/utils/checkpoint.py`).
- **Gradio handlers (`webui.py`):** Helper functions whose return value is subscripted must never return a bare `gr.update()`; multi-output handlers must never return `{}` on early exit.
- **Khmer v3 tokenizer:** the `indextts/utils/km_tokens.py` order is a model contract (ids 60509–60635, SHA256-pinned test). Keep `khmer_char_tokens` opt-in (default off = v1/v2 ids unchanged). Any `number_text_tokens` change needs `tools/expand_khmer_vocab.py`, because `strict=False` does not skip shape mismatches.
- **Mac limits:** this 17 GB Mac cannot full-train the GPT (batch 4 → swap freeze). Use tiny batch-1 smoke runs locally and train on Vast.ai.
- **HTTP server (`indextts/server.py`):** keep stdlib-only `ThreadingHTTPServer`, `use_qwen_emo=False`, `allow_local_paths=False` default (opt-in `--allow-local-paths` + audio extensions only), LRU-64 sha256 ref WAV cache for `cache_spk_audio_prompt`, `collapse_khmer_word_spaces` + greedy decoding (`do_sample=False, num_beams=1`) for `lang="km"`, and never pass both `emo_vector` and `emo_audio_prompt`.

## Communication & Style

- Explain changes in simple English with short sentences and exact file paths.
- Make one small change at a time and run non-GPU tests after edits.
