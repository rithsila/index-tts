# How to Keep Training Running on Windows PC (`win-pc`) When Mac Is Off

Run long Khmer GPT training on your Windows PC (`win-pc`) so you can **close or turn off your Mac** without stopping training.

---

## 1. Before You Start: Keep `win-pc` Awake (~10 sec)

If Windows goes to sleep, GPU training pauses. Turn off AC sleep on `win-pc` first:

```bash
ssh win-pc "powercfg /change standby-timeout-ac 0"
```

---

## 2. Method 1: Start from Mac via SSH (Survives Turning Off Mac) (~1 min)

Normal `ssh win-pc "..."` commands stop when your Mac sleeps or closes. Using a `.bat` script + Windows Task Scheduler (`schtasks`) keeps training running 100% on `win-pc`.

### Step 1: Create `run_train.bat` on `win-pc`
*(Assumes `outputs/khmer_features_v2` is ready and `checkpoints_25\gpt.pth.bak` was copied back to `checkpoints_25\gpt.pth`.)*

```bash
ssh win-pc "cd /d %USERPROFILE%\index-tts && (echo @echo off & echo cd /d %USERPROFILE%\index-tts & echo uv run python -X utf8 tools/finetune_khmer_gpt.py train --features-dir outputs/khmer_features_v2 --output-dir outputs/khmer_gpt_ckpt_v2 --model-dir checkpoints_25 --lora --lora-r 32 --lora-alpha 64 --epochs 30 --batch-size 2 --grad-accum 16 --lr 1e-4 --num-workers 0 --bf16 ^> outputs\train_v2.log 2^>^&1) > run_train.bat"
```

### Step 2: Register and Start the Background Task
```bash
ssh win-pc "schtasks /Create /TN KhmerTrain /TR \"cmd /c C:\Users\$\index-tts\run_train.bat\" /SC ONCE /ST 00:00 /F && schtasks /Run /TN KhmerTrain"
```

### Step 3: Turn Off Mac Anytime
- Training now runs inside Windows (`KhmerTrain` task).
- You can close the SSH terminal, sleep your Mac, or shut down your Mac — `win-pc` keeps training until done.

---

## 3. Method 2: Start Directly on Windows PC Screen (~1 min)

If you are sitting at your Windows PC:

1. Open **Command Prompt (`cmd`)** on Windows.
2. Go to the repo folder:
   ```cmd
   cd /d %USERPROFILE%\index-tts
   ```
3. Run `run_train.bat` (or paste the `uv run ...` command directly).
4. Leave the Command Prompt window open. You can turn off the monitor, just do **not** put the PC to sleep.

---

## 4. Check Progress Anytime from Mac (~10 sec)

1. **Read the last 30 lines of the training log:**
   ```bash
   ssh win-pc "powershell -Command \"Get-Content %USERPROFILE%\index-tts\outputs\train_v2.log -Tail 30\""
   ```
2. **Check GPU usage, VRAM, and temperature:**
   ```bash
   ssh win-pc "nvidia-smi"
   ```
3. **Check if the background task is still running:**
   ```bash
   ssh win-pc "schtasks /Query /TN KhmerTrain /FO LIST"
   ```

---

## 5. Stop Training Early (If Needed)

1. **Stop the Task Scheduler job:**
   ```bash
   ssh win-pc "schtasks /End /TN KhmerTrain"
   ```
2. **If `python.exe` is still running in `nvidia-smi`, list and kill it:**
   ```bash
   ssh win-pc "tasklist /FI \"IMAGENAME eq python.exe\""
   ```
   Then stop the matching PID (`<PID>`):
   ```bash
   ssh win-pc "taskkill /F /PID <PID>"
   ```

---

## 6. After Training Finishes

1. Best weights are saved automatically at:
   `C:\Users\$\index-tts\outputs\khmer_gpt_ckpt_v2\gpt_best.pth`
2. Copy the new weights into `checkpoints_25\gpt.pth`:
   ```bash
   ssh win-pc "cd /d %USERPROFILE%\index-tts && copy /Y outputs\khmer_gpt_ckpt_v2\gpt_best.pth checkpoints_25\gpt.pth"
   ```
3. Start WebUI on `win-pc` and test in your browser on Mac:
   ```bash
   ssh -L 7860:127.0.0.1:7860 win-pc "cd /d %USERPROFILE%\index-tts && uv run --extra webui python -X utf8 webui.py --model_dir checkpoints_25 --version 2.5 --fp16 --host 127.0.0.1 --port 7860"
   ```
