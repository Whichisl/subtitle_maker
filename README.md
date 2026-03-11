# Caption Maker — Offline Video-to-SRT Subtitle Generator

Fully offline, $0-cost desktop app for Windows. Converts video files to `.srt` subtitle files using local AI (faster-whisper) on CPU — no GPU required.

---

## 1. Python Environment Setup

### Install Python dependencies

```bash
pip install customtkinter faster-whisper ffmpeg-python pyinstaller
```

> **Note:** `faster-whisper` will automatically download the `base.en` Whisper model (~150 MB) on first run and cache it locally. No internet is needed after the first run.

---

## 2. FFmpeg Setup (Required — One-Time)

FFmpeg handles audio extraction from video files. It must be on your system `PATH`.

### Step-by-step:

1. **Download FFmpeg** from the official builds page:
   - Go to → [https://www.gyan.dev/ffmpeg/builds/](https://www.gyan.dev/ffmpeg/builds/)
   - Download **`ffmpeg-release-essentials.zip`** (the essentials build is sufficient).

2. **Extract the archive** — e.g., extract to `C:\ffmpeg`.
   - After extracting you should have a folder like `C:\ffmpeg\bin\` containing `ffmpeg.exe`.

3. **Add FFmpeg to the system PATH:**
   - Press `Win + R`, type `sysdm.cpl`, press Enter.
   - Go to **Advanced** → **Environment Variables**.
   - Under **System variables**, select `Path` and click **Edit**.
   - Click **New** and add `C:\ffmpeg\bin` (adjust if you extracted elsewhere).
   - Click **OK** on all dialogs.

4. **Verify** by opening a new Command Prompt and running:
   ```cmd
   ffmpeg -version
   ```
   You should see FFmpeg version info. If you see an error, recheck the PATH step.

---

## 3. Running the Application

```bash
python app.py
```

### Workflow:
1. Click **"Select Video File"** and choose an `.mp4`, `.mkv`, `.avi`, `.mov`, or `.webm` file.
2. Click **"Generate Subtitles"**.
3. The app will:
   - Extract audio to a temporary WAV file (silently deleted after).
   - Transcribe using `base.en` Whisper model on CPU with `int8` quantization.
   - Save an `.srt` file in the **same directory** as your video, with the same base filename.
4. Status updates and logs appear in the UI throughout the process.

> **Performance note:** On a low-end CPU, a 5-minute video typically takes 2–5 minutes to transcribe with `base.en`. Use `tiny.en` (change `WHISPER_MODEL_SIZE` in `app.py`) for ~2× speed at slightly lower accuracy.

---

## 4. Building a Standalone `.exe` (Packaging)

Use PyInstaller to compile the app into a single executable — no Python installation required on the target machine.

```bash
pyinstaller --onefile --windowed --name "CaptionMaker" --icon NONE app.py
```

| Flag | Purpose |
|------|---------|
| `--onefile` | Bundle everything into a single `.exe` |
| `--windowed` | Suppress the console window (GUI-only app) |
| `--name "CaptionMaker"` | Name of the output executable |
| `--icon NONE` | No custom icon (add `--icon youricon.ico` if you have one) |

### Output:
The compiled executable will be at:
```
dist\CaptionMaker.exe
```

### Important — FFmpeg is NOT bundled:
FFmpeg is an external binary. Users of the `.exe` must still install FFmpeg and add it to their PATH (see Section 2). The app will display a clear error message if FFmpeg is missing.

> **Optional — Bundle FFmpeg inside the .exe:**
> If you want a truly zero-dependency `.exe`, download FFmpeg static binaries, place `ffmpeg.exe` in your project folder, and add:
> ```bash
> --add-binary "ffmpeg.exe;."
> ```
> Then in `app.py`'s `_extract_audio` method, resolve the path using:
> ```python
> import sys, os
> base = getattr(sys, '_MEIPASS', os.path.dirname(__file__))
> ffmpeg_path = os.path.join(base, 'ffmpeg.exe')
> ```
> And pass `cmd=ffmpeg_path` to `ffmpeg.input(...)`.

---

## 5. Model Size Reference

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| `tiny.en` | ~75 MB | Fastest | Good |
| `base.en` | ~145 MB | Fast | Better |
| `small.en` | ~466 MB | Moderate | Best for CPU |

Change `WHISPER_MODEL_SIZE` at the top of `app.py` to switch models.

---

## 6. Troubleshooting

| Problem | Fix |
|---------|-----|
| `FileNotFoundError: ffmpeg` | FFmpeg not on PATH — see Section 2 |
| App is very slow | Switch to `tiny.en` model |
| `OutOfMemoryError` | Ensure `compute_type="int8"` is set (already default) |
| SRT file not created | Check the log box in the app for the specific error |
| `.exe` crashes on launch | Run via `cmd` first to see the error, or remove `--windowed` flag temporarily |
