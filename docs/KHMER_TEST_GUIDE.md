# Khmer TTS Testing Guide (WebUI on Windows PC)

## 1. Use `gpt_best.pth` in `checkpoints_25`
Run these commands in PowerShell inside `C:\Users\$\index-tts`:

```powershell
# Back up original base model (once)
Copy-Item checkpoints_25\gpt.pth checkpoints_25\gpt_base.pth

# Activate your trained Khmer model
Copy-Item checkpoints_25\gpt_best.pth checkpoints_25\gpt.pth
```

## 2. Start the WebUI
```powershell
uv run --extra webui python webui.py --host 127.0.0.1
```

Wait until you see `Running on local URL: http://127.0.0.1:7860`.

## 3. Test in Browser
1. Open `http://127.0.0.1:7860`.
2. **Reference Audio:** Upload a clean 5–10 second `.wav` voice (no background music/noise).
3. **Text:** Paste Khmer text, for example:
   - `សួស្តី! តើអ្នកសុខសប្បាយជាទេ?`
   - `ថ្ងៃនេះអាកាសធាតុល្អណាស់ ខ្ញុំចង់ទៅលេងសមុទ្រ។`
4. **Emotion (optional):** Turn on Emotion control if you want happy/sad/angry tone.
5. Click **Generate** and listen.
