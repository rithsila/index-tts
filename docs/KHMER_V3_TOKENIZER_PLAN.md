# Master Prompt — Khmer v3 Tokenizer (char + subscript tokens)

Copy everything below into a new session on branch `feat/khmer-support`.

---

## Feature Summary

Add an opt-in Khmer tokenizer mode to IndexTTS-2.5: every Khmer letter gets one token, and every subscript form (`្` + consonant, e.g. `្ត`, `្រ`) gets one token. Expand the GPT text embedding/head for the new ids, re-tokenize the existing v2 feature shards (no new audio extraction), and train v3 starting from the v2 checkpoint, so clusters like "សួស្តី" stop being dropped ("សួតី").

## Evidence (why)

- Measured on 5,398 Khmer training clips (scratch script `tok_check.py`):
  - 2.21 tokens per Khmer char vs 1.17 per Chinese char.
  - `្` = 3 byte tokens `[157, 253, 240]`; every cluster = 7 tokens; ~6.9 clusters per clip.
  - Only 76 distinct token ids cover all Khmer. Id 253 is part of both `ស` and `្`.
  - Text round trip: 0 errors. Khmer shares ~0% tokens with Chinese.
- v2 Khmer val loss plateaued after epoch 5 (4.7618 → 4.7599 → 4.7615 → 4.7620). More of the same training will not fix the accent.

## Decisions (grill-me, 2026-12-13)

- **Table scope:** U+1780–U+17DD (skip U+17B4/U+17B5, invisible) + 35 subscript pairs = **127 tokens**, ids 60509–60635. Khmer digits are skipped (km_tn turns them into 0–9). Done in `indextts/utils/km_tokens.py`. Table order is pinned by a SHA256 test.
- **Data check:** km_tn already strips U+200B. In 5,398 clips, COENG is always followed by a consonant (32 distinct pairs).
- **Spaces (Q3):** A space before Khmer text stays its own old token (id 220). The text round trip is exact, and the `<|km|> ` prefix still works. Done in `KhmerCharTokenizer` (`indextts/utils/tokenizer.py`).
- **text_head init (Q4):** New rows of `text_embedding` and `text_head` (weight + bias) = mean of the old byte-token rows (2–5 per token). Done: `tools/expand_khmer_vocab.py` → `checkpoints_25/khmer_v3/gpt_v3_init.pth` (3260844511 bytes). It loads into the v3 model with no missing keys, the old rows are unchanged, and the extra row moved to 60636.
- **Re-tokenize (step 1.6):** `tools/retokenize_khmer_shards.py`. Tested on 5,398 km clips: 1,022,677 → 436,051 tokens (0.43x), max 209 (limit 600). 774 zh clips: ids unchanged.
- **Stage A scope (Q5):** `finetune_khmer_gpt.py train --train-only new-text-rows`. Only rows 60509–60635 of `text_embedding` / `text_head` learn. Old rows have their grads zeroed and are restored after every step, so they stay bit-exact. It cannot be used with `--lora` and needs `khmer_char_tokens: true`. LoRA now unfreezes `text_head` when `khmer_char_tokens` is true.
- **Local smoke (2026-12-13, MPS):** Stage A, 8 km + 4 zh short clips, batch 1, 1 epoch → exit 0. `gpt_best.pth`: 456 keys, old rows + tail row bit-exact, new rows changed (max 5e-4), other 453 tensors unchanged, all finite. Val km=5.76, zh=4.60. Note: batch 4 with normal clips used 17 GB and froze this 17 GB Mac, so real training must run on Vast.ai.
- **Training:** v2 was a full fine-tune at lr 2e-5. v3 = Stage A (~1 epoch, train only `text_embedding` + `text_head`, lr 1e-4), then Stage B (full fine-tune like v2, lr 2e-5).

## Project Context

- Tokenizer: `indextts/utils/tokenizer.py`
  - `get_encoding()` builds a `tiktoken.Encoding` from `checkpoints_25/multilingual_zh_ja_yue_char_del.tiktoken` + specials (`<|km|>` etc.).
  - `get_tokenizer(multilingual=True, model_dir=...)` returns `WhisperTokenizer` (`lru_cache`d).
  - Verified: `n_vocab = 60509`, `max_token_value = 60508`.
- Model: `indextts/gpt/model_v2.py`, class `UnifiedVoice`
  - `text_embedding = nn.Embedding(number_text_tokens * types + 1, model_dim)` (line ~388)
  - `text_head = nn.Linear(model_dim, number_text_tokens * types + 1)` (line ~409)
  - `types = 1`, so today there are 60510 rows. Row 60509 is the extra "+1" row.
- Config: `checkpoints_25/config.yaml` → `gpt.number_text_tokens: 60509`, `max_text_tokens: 600`, `start_text_token: 0`, `stop_text_token: 1`.
- Checkpoint load: `indextts/utils/checkpoint.py::load_checkpoint` uses `strict=False`, but a **shape mismatch still raises**. So the old checkpoint must be resized before it is loaded into the bigger model.
- Inference: `indextts/infer_v2_5.py`
  - line 141 `UnifiedVoice(**self.cfg.gpt, ...)`, line 143 `load_checkpoint`
  - line 237 `get_tokenizer(...)`, line 416 token count, line 725 `encode(lang_prefix + seg_text, allowed_special='all')`
- Training: `tools/finetune_khmer_gpt.py`
  - line 680 `get_tokenizer`, line 738 `tokenizer.encode(f"<|{lang}|> {row['text']}", allowed_special="all")` (extract stage)
  - Shards store `text_tokens`. Helpers: `save_feature_shards`, `_write_shard_file`, `_write_shard_manifest`, `resolve_feature_index` (format `sharded_v1`, `{split}_shards.json`).
  - LoRA mode (line ~499) only unfreezes `lang_embedding`, `text_embedding`, `mel_head`, `final_norm`. **`text_head` is frozen** → its new rows would never learn.
  - CLI flags: `--cfg-path`, `--gpt-checkpoint`, `--features-dir`, `--replay-features-dir`, `--output-dir`.
- Eval: `tools/eval_khmer_v2.py` (`--stage verify|generate|all`, `--models name=path,...`), tests in `tests/test_eval_khmer_v2.py`.
- Khmer normalizer: `indextts/utils/km_tn.py` (stdlib only; keep it that way).
- Data: private HF dataset `rithsila/indextts-2.5-khmer-features-v2` (km + zh/en replay shards).
- Current default model: `checkpoints_25/gpt.pth` = v2 (SHA256 starts `7326c2f4923aea17`).

## Implementation Steps

### 1. Backend logic

1. **Khmer token table** — new file `indextts/utils/km_tokens.py` (stdlib only):
   - Build a fixed, ordered list: Khmer chars U+1780–U+17DD, U+17E0–U+17E9, U+17F0–U+17F9 (skip unassigned), then subscript pairs `"្" + C` for every consonant C in U+1780–U+17A2.
   - Map entry i → id `60509 + i`. Export `KM_TOKENS`, `KM_TOKEN_TO_ID`, `ID_TO_KM_TOKEN`, `NUM_KM_TOKENS`.
   - Order must never change after v3 training (it is a model contract). Add a version constant `KM_TOKENS_VERSION = 1`.
2. **Tokenizer wrapper** — in `indextts/utils/tokenizer.py`:
   - Add `class KhmerCharTokenizer` that wraps the `WhisperTokenizer`.
   - `encode(text, allowed_special=...)`: split text into Khmer runs and non-Khmer runs. Non-Khmer runs (including `<|km|>`, spaces, digits, Latin, Chinese) go through the old encoder unchanged. Inside Khmer runs, greedily match `្`+consonant first, then single chars. Unknown Khmer char → fall back to old byte tokens.
   - `decode(ids)`: map ids ≥ 60509 back through `ID_TO_KM_TOKEN`, the rest through the old decoder.
   - Add `khmer_char_tokens: bool = False` to `get_tokenizer(...)` (keep `lru_cache`). Default `False` keeps v1/v2 behavior byte-identical.
3. **Config** — new `checkpoints_25/config_khmer_v3.yaml` (copy of `config.yaml`):
   - `gpt.number_text_tokens: 60509 + NUM_KM_TOKENS`
   - New key `gpt.khmer_char_tokens: true`
   - `UnifiedVoice.__init__` must accept and ignore `khmer_char_tokens` (or pop it before `UnifiedVoice(**cfg.gpt)`).
4. **Wire the flag** into `indextts/infer_v2_5.py` (line 237) and `tools/finetune_khmer_gpt.py` (line 680): read `cfg.gpt.get("khmer_char_tokens", False)` and pass it to `get_tokenizer`.
5. **Vocab-expand script** — new `tools/expand_khmer_vocab.py`:
   - Load v2 `checkpoints_25/gpt.pth` (`{"model": state_dict}`).
   - New embedding rows = 60510 + N. Copy old rows 0..60508. Move the old extra row 60509 to the new last index (60509 + N).
   - For each new token: encode its text with the OLD tokenizer, then init the row as the mean of those old rows. Do the same for `text_head.weight` and `text_head.bias`.
   - Save `checkpoints_25/khmer_v3/gpt_v3_init.pth` as `{"model": ...}`. Print row counts and assert all values are finite.
6. **Re-tokenize script** — new `tools/retokenize_khmer_shards.py`:
   - Input: `--features-dir` (v2 shards), `--output-dir`, `--cfg-path`.
   - For every item: decode old `text_tokens` with the old tokenizer → check it starts with `<|lang|> ` → re-encode with the new tokenizer. Keep all audio fields as-is.
   - Write shards with `save_feature_shards` and the same split names. Report: items, avg tokens before/after, items over `max_text_tokens`, round-trip mismatches (must be 0).
   - Non-Khmer (zh/en replay) items must come out with identical ids. Assert this.
7. **Trainable head** — in `tools/finetune_khmer_gpt.py` LoRA path (line ~499), add `"text_head"` to the unfrozen list when `khmer_char_tokens` is true.

### 2. UI & frontend

1. `webui.py`: make sure the model loads `config_khmer_v3.yaml` when the v3 checkpoint is chosen. Never import `webui.py` in tests.
2. `tools/eval_khmer_v2.py`: allow a per-model config, e.g. `--models v2=checkpoints_25/gpt.pth,v3=outputs/khmer_v3_ckpt/gpt_best.pth@checkpoints_25/config_khmer_v3.yaml`.

### 3. Train and accept

1. On Vast.ai (RTX 5090, ~$0.66/hr): download the shards, run `expand_khmer_vocab.py` and `retokenize_khmer_shards.py`, then `finetune_khmer_gpt.py train --cfg-path checkpoints_25/config_khmer_v3.yaml --gpt-checkpoint checkpoints_25/khmer_v3/gpt_v3_init.pth`. Use the same replay ratio as v2. Estimate: 10–15 h, about $7–10 (not verified).
2. Upload `gpt_best.pth` and `config_khmer_v3.yaml` to `rithsila/indextts-2.5-khmer` in a `v3/` folder. Do not overwrite v2.
3. PASS rule: in an A/B listening test, the user prefers v3 over v2 on ≥ 8/12 cases, and "សួស្តី" is not said as "សួតី". zh/en must not get worse.

## Risks

- v3 checkpoints only work with `khmer_char_tokens: true`. Old checkpoints must keep working with the default `False`.
- The `+1` extra row move is easy to get wrong. Test it.
- New rows start from averages, so Khmer may sound worse during the first epochs.

## Verification Commands

```bash
uv run --extra test pytest -m "not gpu" -q
uv run --extra test pytest tests/test_km_tokens.py tests/test_tokenizer_khmer.py -q
uv run python tools/expand_khmer_vocab.py --src checkpoints_25/gpt.pth --cfg-path checkpoints_25/config_khmer_v3.yaml --out checkpoints_25/khmer_v3/gpt_v3_init.pth
uv run python tools/retokenize_khmer_shards.py --features-dir outputs/tok_check --output-dir outputs/tok_check_v3 --cfg-path checkpoints_25/config_khmer_v3.yaml
uv run python tools/eval_khmer_v2.py --stage verify --models v3=checkpoints_25/khmer_v3/gpt_v3_init.pth@checkpoints_25/config_khmer_v3.yaml
```

Tests to add (non-GPU, no `webui.py` import):
- `tests/test_km_tokens.py`: table order is stable, ids are unique, `"ស្ត"` → 2 ids, round trip of 100 Khmer sentences is exact.
- `tests/test_tokenizer_khmer.py`: with the flag off, ids equal the old tokenizer. With the flag on, zh/en text gives the same ids as the old tokenizer. "សួស្តី" uses fewer tokens than before.
- A test for the expand step on a tiny fake `nn.Embedding`: old rows unchanged, extra row moved, new rows are finite.



&nbsp;
