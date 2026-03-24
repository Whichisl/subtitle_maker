# Captify 🎬

An offline, privacy-first Video-to-SRT Subtitle Generator built with Python. Powered by OpenAI's `faster-whisper` and `ffmpeg`, it processes subtitles entirely locally (no internet connection required) and supports both CPU and NVIDIA GPU acceleration.

## Features ✨
*   **100% Offline & Private:** Your videos never leave your computer.
*   **Hardware Acceleration:** Natively detects and utilizes NVIDIA GPUs (CUDA) for blazing-fast transcription, or falls back to multi-threaded CPU processing.
*   **Precise Syncing:** Uses word-level timestamps to ensure subtitles appear and disappear at the exact spoken word.
*   **Smart Music/Noise Filtering:** Filters out halls, noise, or pure music tracks to prevent hallucinated subtitles.
*   **Multi-Model Support:** Choose your speed/accuracy profile, from `tiny.en` for quick drafts to `large-v3` for Netflix-level accuracy.
*   **Auto-Translation:** Automatically senses foreign languages, or forces English translation.
*   **Drag & Drop UI:** A clean, modern dark-mode GUI built with `customtkinter`. Drop an `.mp4` file anywhere into the window.

## Installation 📦

### Prerequisites
1.  **Python 3.10+**
2.  **FFmpeg:** You must install FFmpeg and add it to your system PATH.

### Setup
```bash
git clone https://github.com/your-username/captify.git
cd captify
pip install -r requirements.txt
```

### Running the App
Start the GUI simply by running:
```bash
pythonw main.py
```
*(Using `pythonw` hides the background terminal window).*

## Technologies 🛠️
*   `faster-whisper`: The core transcription AI engine.
*   `ffmpeg-python`: Used for light, single-pass audio extraction and dynamic volume normalization.
*   `customtkinter`: For generating the sleek, modern interface.
*   `windnd`: Allows native drag-and-drop file support from Windows Explorer.

## License
MIT License.
