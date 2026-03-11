"""
Video-to-Subtitles (SRT) Generator
====================================
A standalone, offline desktop application that transcribes video files
into SRT subtitle files using faster-whisper on CPU with int8 quantization.

Requirements:
    pip install customtkinter faster-whisper ffmpeg-python

FFmpeg must be installed and available on the system PATH.
"""

import os
import sys
import tempfile
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import ffmpeg
from faster_whisper import WhisperModel


# ──────────────────────────────────────────────
#  Application Constants
# ──────────────────────────────────────────────
APP_TITLE = "Caption Maker — Offline Subtitle Generator"
APP_WIDTH = 640
APP_HEIGHT = 520
WHISPER_MODEL_SIZE = "base.en"   # tiny.en | base.en  (swap freely)
SUPPORTED_EXTENSIONS = (
    ("Video Files", "*.mp4 *.mkv *.avi *.mov *.webm"),
    ("All Files", "*.*"),
)

# customtkinter global theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# ──────────────────────────────────────────────
#  Helper: SRT formatting
# ──────────────────────────────────────────────
def _seconds_to_srt_timestamp(seconds: float) -> str:
    """Convert a float number of seconds to the SRT HH:MM:SS,mmm format."""
    assert seconds >= 0, "Timestamp cannot be negative"
    millis = round(seconds * 1000)
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _segments_to_srt(segments) -> str:
    """Convert faster-whisper segment objects into an SRT-formatted string."""
    lines = []
    for idx, segment in enumerate(segments, start=1):
        start = _seconds_to_srt_timestamp(segment.start)
        end = _seconds_to_srt_timestamp(segment.end)
        text = segment.text.strip()
        lines.append(f"{idx}\n{start} --> {end}\n{text}\n")
    return "\n".join(lines)


# ──────────────────────────────────────────────
#  Core Processing Logic  (runs on worker thread)
# ──────────────────────────────────────────────
class TranscriptionWorker:
    """
    Handles all heavy processing off the main GUI thread:
      1. Extract audio from the video file using FFmpeg.
      2. Transcribe the audio with faster-whisper (CPU / int8).
      3. Write the resulting .srt file next to the source video.
      4. Clean up the temporary WAV file regardless of success/failure.
    """

    def __init__(self, video_path: str, on_status, on_progress, on_done, on_error):
        self.video_path = Path(video_path)
        self.on_status = on_status       # callable(str)
        self.on_progress = on_progress   # callable(float | None)  None → indeterminate
        self.on_done = on_done           # callable(str)  receives srt_path
        self.on_error = on_error         # callable(str)  receives error message

    # ── Public entry point ──────────────────────
    def run(self) -> None:
        tmp_wav = None
        try:
            tmp_wav = self._extract_audio()
            segments = self._transcribe(tmp_wav)
            srt_path = self._write_srt(segments)
            self.on_done(str(srt_path))
        except FileNotFoundError as exc:
            # Most likely FFmpeg not found on PATH
            self.on_error(
                f"FFmpeg not found.\n\n"
                f"Please install FFmpeg and add it to your system PATH.\n\n"
                f"Details: {exc}"
            )
        except Exception as exc:  # noqa: BLE001
            self.on_error(f"An unexpected error occurred:\n\n{exc}")
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except OSError:
                    pass  # best-effort cleanup

    # ── Step 1: Extract audio ───────────────────
    def _extract_audio(self) -> str:
        self.on_status("Extracting audio…")
        self.on_progress(None)  # indeterminate

        # Validate that the source file is readable
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        # Create a temporary .wav file (will be deleted after use)
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".wav")
        os.close(tmp_fd)

        try:
            (
                ffmpeg
                .input(str(self.video_path))
                .output(
                    tmp_path,
                    ac=1,          # mono — sufficient for speech recognition
                    ar=16000,      # 16 kHz — whisper's native sample rate
                    acodec="pcm_s16le",
                    vn=None,       # drop video stream
                )
                .overwrite_output()
                .run(quiet=True)
            )
        except ffmpeg.Error as exc:
            # Decode stderr from FFmpeg for a helpful message
            stderr_msg = ""
            if exc.stderr:
                stderr_msg = exc.stderr.decode(errors="replace")
            raise RuntimeError(
                f"FFmpeg failed to extract audio.\n\nFFmpeg output:\n{stderr_msg}"
            ) from exc

        return tmp_path

    # ── Step 2: Transcribe ──────────────────────
    def _transcribe(self, wav_path: str):
        self.on_status("Loading AI model…")
        self.on_progress(None)

        # CPU + int8 quantization = safe for low-end hardware
        model = WhisperModel(
            WHISPER_MODEL_SIZE,
            device="cpu",
            compute_type="int8",
        )

        self.on_status("Transcribing… (this may take a few minutes)")
        self.on_progress(None)

        segments, _info = model.transcribe(
            wav_path,
            beam_size=5,
            vad_filter=True,   # voice-activity detection skips silence
        )

        # Materialise the lazy generator so we can iterate twice if needed
        return list(segments)

    # ── Step 3: Write SRT ───────────────────────
    def _write_srt(self, segments) -> Path:
        self.on_status("Writing subtitle file…")
        self.on_progress(0.95)

        srt_content = _segments_to_srt(segments)
        srt_path = self.video_path.with_suffix(".srt")

        with open(srt_path, "w", encoding="utf-8") as fh:
            fh.write(srt_content)

        return srt_path


# ──────────────────────────────────────────────
#  GUI Application
# ──────────────────────────────────────────────
class CaptionMakerApp(ctk.CTk):
    """
    Main application window.  All UI construction and event handling lives here.
    Processing is always delegated to a background thread via TranscriptionWorker.
    """

    def __init__(self):
        super().__init__()
        self._selected_video: str | None = None
        self._worker_thread: threading.Thread | None = None
        self._progress_job = None  # after() handle for simulated progress

        self._build_ui()
        self._set_idle_state()

    # ── UI Construction ─────────────────────────
    def _build_ui(self) -> None:
        self.title(APP_TITLE)
        self.geometry(f"{APP_WIDTH}x{APP_HEIGHT}")
        self.resizable(False, False)
        self.iconbitmap(default="")  # suppress default icon warning on some systems

        # ── Outer frame ──
        outer = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        outer.pack(fill="both", expand=True, padx=30, pady=30)

        # ── App header ──
        header = ctk.CTkLabel(
            outer,
            text="🎬  Caption Maker",
            font=ctk.CTkFont(size=28, weight="bold"),
        )
        header.pack(pady=(0, 4))

        subtitle = ctk.CTkLabel(
            outer,
            text="Offline AI subtitle generator — no internet required",
            font=ctk.CTkFont(size=13),
            text_color="gray70",
        )
        subtitle.pack(pady=(0, 24))

        # ── Drop zone / file info card ──
        self._file_card = ctk.CTkFrame(outer, corner_radius=12, height=100)
        self._file_card.pack(fill="x", pady=(0, 20))
        self._file_card.pack_propagate(False)

        self._file_icon_label = ctk.CTkLabel(
            self._file_card,
            text="📂",
            font=ctk.CTkFont(size=32),
        )
        self._file_icon_label.place(relx=0.5, rely=0.35, anchor="center")

        self._file_name_label = ctk.CTkLabel(
            self._file_card,
            text="No file selected",
            font=ctk.CTkFont(size=13),
            text_color="gray60",
            wraplength=520,
        )
        self._file_name_label.place(relx=0.5, rely=0.72, anchor="center")

        # ── Buttons row ──
        btn_row = ctk.CTkFrame(outer, fg_color="transparent")
        btn_row.pack(fill="x", pady=(0, 20))
        btn_row.columnconfigure(0, weight=1)
        btn_row.columnconfigure(1, weight=1)

        self._select_btn = ctk.CTkButton(
            btn_row,
            text="📁  Select Video File",
            height=44,
            corner_radius=10,
            font=ctk.CTkFont(size=14),
            command=self._select_video,
        )
        self._select_btn.grid(row=0, column=0, padx=(0, 8), sticky="ew")

        self._generate_btn = ctk.CTkButton(
            btn_row,
            text="⚡  Generate Subtitles",
            height=44,
            corner_radius=10,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#1f6aa5",
            hover_color="#144870",
            command=self._start_transcription,
            state="disabled",
        )
        self._generate_btn.grid(row=0, column=1, padx=(8, 0), sticky="ew")

        # ── Separator ──
        sep = ctk.CTkFrame(outer, height=1, fg_color="gray30")
        sep.pack(fill="x", pady=(0, 20))

        # ── Status label ──
        status_row = ctk.CTkFrame(outer, fg_color="transparent")
        status_row.pack(fill="x")

        ctk.CTkLabel(
            status_row,
            text="Status:",
            font=ctk.CTkFont(size=13, weight="bold"),
            width=60,
            anchor="w",
        ).pack(side="left")

        self._status_label = ctk.CTkLabel(
            status_row,
            text="",
            font=ctk.CTkFont(size=13),
            anchor="w",
        )
        self._status_label.pack(side="left", fill="x", expand=True)

        # ── Progress bar ──
        self._progress_bar = ctk.CTkProgressBar(
            outer,
            height=14,
            corner_radius=7,
        )
        self._progress_bar.pack(fill="x", pady=(12, 0))

        # ── Log / output area ──
        log_label = ctk.CTkLabel(
            outer,
            text="Output Log",
            font=ctk.CTkFont(size=12, weight="bold"),
            anchor="w",
        )
        log_label.pack(fill="x", pady=(20, 4))

        self._log_box = ctk.CTkTextbox(
            outer,
            height=130,
            corner_radius=8,
            font=ctk.CTkFont(family="Consolas", size=12),
            state="disabled",
        )
        self._log_box.pack(fill="x")

    # ── State helpers ────────────────────────────
    def _set_idle_state(self) -> None:
        self._update_status("Idle — select a video file to begin.", color="gray70")
        self._progress_bar.set(0)
        self._select_btn.configure(state="normal")
        if self._selected_video:
            self._generate_btn.configure(state="normal")

    def _set_busy_state(self) -> None:
        self._select_btn.configure(state="disabled")
        self._generate_btn.configure(state="disabled")

    def _update_status(self, text: str, color: str = "white") -> None:
        self._status_label.configure(text=text, text_color=color)

    def _log(self, text: str) -> None:
        self._log_box.configure(state="normal")
        self._log_box.insert("end", text + "\n")
        self._log_box.see("end")
        self._log_box.configure(state="disabled")

    # ── Simulated progress animation ─────────────
    def _start_indeterminate_progress(self) -> None:
        """Animate the progress bar in indeterminate mode (bouncing fill)."""
        self._progress_value = 0.0
        self._progress_direction = 1
        self._animate_progress()

    def _animate_progress(self) -> None:
        self._progress_value += 0.012 * self._progress_direction
        if self._progress_value >= 1.0:
            self._progress_value = 1.0
            self._progress_direction = -1
        elif self._progress_value <= 0.0:
            self._progress_value = 0.0
            self._progress_direction = 1
        self._progress_bar.set(self._progress_value)
        self._progress_job = self.after(30, self._animate_progress)

    def _stop_indeterminate_progress(self) -> None:
        if self._progress_job:
            self.after_cancel(self._progress_job)
            self._progress_job = None

    # ── File selection ───────────────────────────
    def _select_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Select a video file",
            filetypes=SUPPORTED_EXTENSIONS,
        )
        if not path:
            return  # user cancelled

        self._selected_video = path
        filename = Path(path).name

        self._file_icon_label.configure(text="🎥")
        self._file_name_label.configure(
            text=filename,
            text_color="white",
        )
        self._generate_btn.configure(state="normal")
        self._log(f"[File selected] {path}")
        self._update_status(f"Ready — {filename}", color="white")

    # ── Transcription orchestration ──────────────
    def _start_transcription(self) -> None:
        if not self._selected_video:
            messagebox.showwarning("No File", "Please select a video file first.")
            return

        if self._worker_thread and self._worker_thread.is_alive():
            messagebox.showinfo("Busy", "Transcription is already running.")
            return

        self._set_busy_state()
        self._log("[Processing started]")
        self._start_indeterminate_progress()

        worker = TranscriptionWorker(
            video_path=self._selected_video,
            on_status=self._on_worker_status,
            on_progress=self._on_worker_progress,
            on_done=self._on_worker_done,
            on_error=self._on_worker_error,
        )

        self._worker_thread = threading.Thread(target=worker.run, daemon=True)
        self._worker_thread.start()

    # ── Worker callbacks (called from bg thread → schedule on main thread) ──
    def _on_worker_status(self, message: str) -> None:
        self.after(0, lambda: self._update_status(message))
        self.after(0, lambda: self._log(f"[Status] {message}"))

    def _on_worker_progress(self, value) -> None:
        if value is None:
            # already in indeterminate mode — no-op
            return
        self.after(0, self._stop_indeterminate_progress)
        self.after(0, lambda: self._progress_bar.set(value))

    def _on_worker_done(self, srt_path: str) -> None:
        self.after(0, self._stop_indeterminate_progress)
        self.after(0, lambda: self._progress_bar.set(1.0))
        self.after(0, lambda: self._update_status(
            f"✅  Done! Subtitle saved: {Path(srt_path).name}",
            color="#4CAF50",
        ))
        self.after(0, lambda: self._log(f"[Done] SRT file written → {srt_path}"))
        self.after(0, self._set_idle_state)

    def _on_worker_error(self, error_msg: str) -> None:
        self.after(0, self._stop_indeterminate_progress)
        self.after(0, lambda: self._progress_bar.set(0))
        self.after(0, lambda: self._update_status("❌  Error — see log below.", color="#F44336"))
        self.after(0, lambda: self._log(f"[ERROR] {error_msg}"))
        self.after(0, lambda: messagebox.showerror("Error", error_msg))
        self.after(0, self._set_idle_state)


# ──────────────────────────────────────────────
#  Entry Point
# ──────────────────────────────────────────────
def main() -> None:
    app = CaptionMakerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
