# Khmer v3 Dubbing & HTTP Server Guide (Simple English)

Use **Khmer v3** for dubbing now. It is free to run locally and supports emotion control and voice cloning.

---

## 1. Quick Start (v3 Model Files & Launch)

You need two matching v3 files inside `checkpoints_25/`:

- Config: `checkpoints_25/config_khmer_v3.yaml` (`number_text_tokens: 60636`, `khmer_char_tokens: true`)
- GPT checkpoint: `checkpoints_25/khmer_v3/gpt.pth`

> [!WARNING]
> Never load `checkpoints_25/khmer_v3/gpt.pth` with `checkpoints_25/config.yaml`. The base config expects 60,510 text rows, while v3 has 60,637 rows. Loading the wrong config fails on a tensor shape mismatch.

### Option A: Launch the WebUI (interactive testing)

```bash
uv run --extra webui python webui.py \
  --model_dir checkpoints_25 \
  --cfg_path checkpoints_25/config_khmer_v3.yaml \
  --gpt_checkpoint checkpoints_25/khmer_v3/gpt.pth \
  --host 127.0.0.1
```

Open `http://127.0.0.1:7860` in your browser.

### Option B: Launch the Standalone HTTP Server (for dubbing apps/scripts)

```bash
uv run indextts-server --host 127.0.0.1 --port 8766
```

Defaults built into `indextts/server.py` (`ServerConfig`):

| Setting | Default | What it means |
|---|---|---|
| `--cfg-path` | `checkpoints_25/config_khmer_v3.yaml` | Loads the v3 Khmer tokenizer and vocab size |
| `--model-dir` | `checkpoints_25` | Checkpoint folder |
| `--khmer-strip-spaces` | `True` | Collapses spaces between Khmer words |
| `--khmer-greedy` | `True` | Sets `do_sample=False`, `num_beams=1` for `lang="km"` |
| `--khmer-default-calm` | `0.0` | Optional calm bias when no emotion is given |
| `--allow-local-paths` | `False` | Blocks local file paths unless turned on |
| `use_qwen_emo` | `False` (fixed) | Skips loading Qwen emotion text model to save RAM |

---

## 2. Best Settings for Khmer v3 Dubbing

| Part | Best Setting | Why |
|---|---|---|
| **Reference audio** | **5–10 s** clean native voice, no music or echo | Code cuts at **15 s max** (`_load_and_cut_audio` in `indextts/infer_v2_5.py`). Clips **under 1 s** do not crash, but voice cloning becomes weak. |
| **Short character clip (`<2 s`)** | Join **3–5 clean lines** from the same character into one 5–10 s WAV | Gives CAMPPlus and style prompts enough speech to clone the voice. |
| **Decoding** | Greedy (`do_sample=False`, `num_beams=1`) | Sampling adds random code errors and broken syllables. |
| **Khmer spaces** | Remove spaces between Khmer words | Training data (NXKMER) has almost no spaces. The HTTP server does this automatically via `collapse_khmer_word_spaces` (`indextts/utils/km_tn.py`). |
| **Emotion** | Start with **Same as the voice reference** | Cleanest voice match. Use **either** `emoAudio` or `emoVector` for acting — **never both** in one request. |
| **Fast speech fix** | Add calm emotion (`0.4`–`0.6` raw) or pick a calmer ref | Dramatic refs push speed ~1.4–1.5x faster. Note: the WebUI scales calm by `0.5625 * emo_weight` (max `0.5625` in WebUI). |
| **Line length** | **1–2 short sentences** per generation | Keeps timing steady for video dubbing. |

---

## 3. HTTP Server API Reference (`indextts/server.py`)

### `GET /health`

Returns server status and loaded model info as JSON:

```json
{
  "status": "ok",
  "engine": "indextts-2.5",
  "model": "indextts-2.5/config_khmer_v3",
  "cfgPath": "checkpoints_25/config_khmer_v3.yaml",
  "device": "mps",
  "sampleRate": 22050,
  "khmerSupported": true,
  "hasDefaultMaleRef": false,
  "hasDefaultFemaleRef": false
}
```

### `POST /synthesize`

Accepts JSON (max 64 MB) and returns **22050 Hz mono 16-bit PCM `audio/wav`**.

| Field | Type | Default / Rule | Notes |
|---|---|---|---|
| `text` | string | **required** | Non-empty text to speak |
| `lang` | string | `"km"` | `"km"`, `"en"`, `"zh"`, `"ja"`, `"ar"`, `"es"` |
| `refAudioBase64` | string | optional | Base64 audio (or data URI); cached by SHA256 (LRU-64) |
| `refAudioPath` | string | optional | Requires `--allow-local-paths` and audio extension |
| `gender` | string | optional | `"male"` or `"female"` (needs `--default-male-ref` / `--default-female-ref`) |
| `emoVector` | list of 8 floats | optional | `[happy, angry, sad, afraid, disgusted, melancholic, surprised, calm]` |
| `emoAudioBase64` / `emoAudioPath` | string | optional | Ignored if `emoVector` is provided |
| `emoAlpha` | float | `0.75` (audio) / `1.0` (vector) | Clamped to `0.0`–`1.0` |
| `durationFactor` | float | `1.0` | Clamped to `0.75`–`1.40` |
| `stripKhmerSpaces` | bool | server config (`true`) | Collapses spaces between Khmer characters |
| `doSample` | bool | greedy for `km` | Overrides sampling for this request |
| `numBeams` | int (`>=1`) | `1` for `km` | Overrides beam search width |

### Working `curl` Example

```bash
REF_B64=$(base64 < outputs/voice_match/news_ref.wav | tr -d '\n')

curl -sS -X POST http://127.0.0.1:8766/synthesize \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"សួស្តី! ថ្ងៃនេះអាកាសធាតុល្អណាស់។\",\"lang\":\"km\",\"refAudioBase64\":\"${REF_B64}\"}" \
  --output dub_line_01.wav
```

### Useful Server Flags

- `--allow-local-paths`: Allow `refAudioPath` and `emoAudioPath` for local `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a` files (off by default).
- `--parent-pid <PID>`: Watchdog that shuts down the server cleanly when the parent app exits so port `8766` stays free.
- `--device <DEVICE>` / `--bf16`: Set `cuda:0`, `mps`, or `cpu`, and optional `bfloat16`.
- `--default-male-ref <PATH>` / `--default-female-ref <PATH>`: Fallback voice clips when requests pass `gender` instead of `refAudio*`.
- `--khmer-default-calm <FLOAT>`: Default calm emotion weight (`0.0`–`1.0`) for Khmer when no emotion is passed.

Speaker audio bytes are cached in a content-addressed **LRU-64 SHA256 cache** so repeated lines from the same character hit `cache_spk_audio_prompt` instead of re-encoding the reference every time.

---

## 4. Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| **Shape mismatch error on startup** | Loaded `checkpoints_25/config.yaml` (60,510 rows) with v3 weights (60,637 rows) | Pass `--cfg_path checkpoints_25/config_khmer_v3.yaml` (or `--cfg-path` on the server) |
| **Voice clone sounds weak or generic** | Reference clip is under 1–2 s or noisy | Use a clean **5–10 s** clip; join 3–5 short lines of the same character |
| **Speech sounds too fast / clipped** | Dramatic reference emotion pushes speed up | Switch to a calmer 5–10 s ref or set calm emotion (`0.4`–`0.6` raw via `emoVector`) |
| **Audio stops mid-sentence** | Sentence is longer than `max_mel_tokens` | Split text into 1–2 short sentences with `។` or `.` |
| **`refAudioPath` rejected (`400`)** | `--allow-local-paths` is off by default | Send `refAudioBase64` or start server with `--allow-local-paths` |

---

## 5. When to Dub Now vs Train v4

1. **Dub 1–2 short test scenes with v3 first ($0).**
2. Write down every bad word or broken line in a markdown log.
3. **Stay on v3** if most lines pass after picking a clean 5–10 s ref and splitting sentences.
4. **Plan v4-lite** (see [KHMER_V4_PLAN.md](KHMER_V4_PLAN.md)) only if more than ~30% of dubbed lines must be redone due to wrong Khmer pronunciation or accent.
