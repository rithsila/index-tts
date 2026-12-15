# IndexTTS-2.5 WebUI User Guide (Simple English)

A short guide to every button and setting in the **IndexTTS-2.5 WebUI**.

---

## 1. Quick Start (5 Steps, ~1 min)

1. **Voice Reference:** Upload a clean **5–10 second** voice clip (WAV/MP3) or click the microphone icon to record.
2. **Text:** Type the sentence you want the AI to read.
3. **Language:** Select the matching language (`KM`, `EN`, `ZH`, `JA`, `AR`, or `ES`).
4. **Settings -> Emotion control method:** Keep **`Same as the voice reference`** selected.
5. **Synthesize:** Click **`Synthesize`**, wait a few seconds, then play or download the audio under **`Synthesis Result`**.

---

## 2. Main Controls Explained

### Voice Reference & Presets
- **`Voice Reference` (`Audio` box):** The voice you want to copy.
  - Use **5–10 seconds** of clean speech (avoid 1–2 second clips).
  - Click the **upload arrow** to pick a file, or the **microphone** to record live.
- **`Save as Preset`:** Saves your current voice clip and settings with a name so you can reuse them later.
- **`Load from Preset`:** Pick a saved preset to load the voice and settings in one click.
- **`Preset Management` tab (top):** Rename, check, or delete your saved presets.

### Text & Speed
- **`Text` box:** Enter the words you want spoken. Keep sentences clear with normal punctuation (`។`, `.`, `,`).
- **`Language` dropdown:** Pick **`KM`** for Khmer, **`EN`** for English, **`ZH`** for Chinese, **`JA`** for Japanese, **`AR`** for Arabic, or **`ES`** for Spanish.
- **`Duration Factor` (`0.5` to `2.0`):** Controls speaking speed.
  - **`1`** = normal speed (recommended).
  - **Below `1`** (`0.5`–`0.9`) = faster speech.
  - **Above `1`** (`1.1`–`2.0`) = slower speech.

### Settings -> Emotion Control Method
- **`Same as the voice reference` (Default, Recommended):** Uses the natural tone and emotion from your `Voice Reference` clip.
- **`Use emotion reference audio`:** Copies the emotion (happy, angry, sad) from a **second audio clip** while keeping the speaker's voice from `Voice Reference`.
  - When selected, **`Upload emotion reference audio`** opens below — you **must upload a second audio file** or **`Synthesize`** will fail.
- **`Use emotion vectors`:** Opens 8 sliders (`Happy`, `Angry`, `Sad`, `Afraid`, `Disgusted`, `Melancholic`, `Surprised`, `Calm`, from `0.0` to `1.0`) plus **`Emotion Weight`** (`0.0`–`1.0`, default `0.65`).
- **`Show experimental features` checkbox:** Unlocks text-based emotion control (`Emotion description text` and `Emotion randomize`). Keep **unchecked** for normal use.

### Advanced Generation Parameter Settings (Optional)
Default values work well for most voices. Open this panel only if you want to tune output behavior:

| Setting | Default | What it does |
| :--- | :--- | :--- |
| **`do_sample`** | Checked (`True`) | Enables random sampling for more natural speech. |
| **`temperature`** | `0.8` | Higher = more varied voice; lower = more stable voice. |
| **`top_p` / `top_k`** | `0.8` / `30` | Limits word/sound choices to keep speech natural. |
| **`num_beams`** | `3` | Search width (`1` is faster; `3` is cleaner). |
| **`repetition_penalty`** | `10.0` | Prevents repeating the same sound over and over. |
| **`max_mel_tokens`** | `1500` | Max audio length per sentence segment. |
| **`Max text tokens per segment`** | `120` | Splits long text into chunks (**`80–200`** recommended). |
| **`Preview segments` table** | Auto | Shows how your text is split into parts and each part's token count. |

---

## 3. Tips for Best Results (Especially Khmer `KM` v3)

- **Start WebUI with v3 files:**
  ```bash
  uv run --extra webui python webui.py --model_dir checkpoints_25 --cfg_path checkpoints_25/config_khmer_v3.yaml --gpt_checkpoint checkpoints_25/khmer_v3/gpt.pth --host 127.0.0.1
  ```
- **Best Khmer (`KM`) decoding settings:** Open **`Advanced generation parameter settings`**, uncheck **`do_sample`** (`False`), and set **`num_beams = 1`** (greedy decoding gives clearer Khmer).
- **Voice Reference:** Use a **5–10 second** clean native Khmer clip with **no background music or echo**. For short character clips (`<2 s`), join 3–5 clean lines together into one 5–10 s file.
- Keep **`Same as the voice reference`** and **`Duration Factor = 1`** first.
- Test short, clear sentences (1–2 sentences) before trying long paragraphs.
- Click the **download icon** (top-right corner of **`Synthesis Result`**) to save the generated `.wav` file.
- For full dubbing tips and the standalone HTTP server (`indextts-server`), see [KHMER_DUBBING_GUIDE.md](KHMER_DUBBING_GUIDE.md).

---

## 4. Common Errors & Fixes

| Problem | Cause | Fix |
| :--- | :--- | :--- |
| **`Error` box after clicking `Synthesize`** | `Voice Reference` is empty, OR `Use emotion reference audio` is selected without uploading the 2nd audio file. | Upload a clip in **`Voice Reference`**, and either switch back to **`Same as the voice reference`** or upload a clip in **`Upload emotion reference audio`**. |
| **Audio stops early / gets cut off** | `max_mel_tokens` is too low for a long sentence. | Open **`Advanced generation parameter settings`** and increase **`max_mel_tokens`**, or split the text with punctuation (`។` / `.`). |
| **Voice sounds too fast or too slow** | `Duration Factor` was moved away from `1`. | Click the reset arrow next to **`Duration Factor`** to return to **`1`**. |
