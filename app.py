"""
Caption Maker — Offline Video-to-SRT Subtitle Generator  (v4 — Precise Sync)
===============================================================================
Fixes in v4:
  • word_timestamps=True        → subtitle starts/ends at exact spoken word
  • no_speech_prob filter       → music/noise segments silently dropped (no hallucination)
  • log_prob_threshold=-0.8     → low-confidence garbage segments skipped
  • Removed loudnorm            → it was a slow 2-pass FFmpeg filter; now uses dynaudnorm (1-pass)
  • SRT timestamps from words[0].start → words[-1].end (frame-accurate)

Tech stack:
  pip install customtkinter faster-whisper ffmpeg-python
  FFmpeg must be on system PATH.
"""

import os
import sys
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import customtkinter as ctk
import ffmpeg
from faster_whisper import WhisperModel

# ──────────────────────────────────────────────
#  Constants
# ──────────────────────────────────────────────
APP_TITLE  = "Caption Maker  🎬  Netflix Cut"
APP_WIDTH  = 660
APP_HEIGHT = 580
WHISPER_MODEL_SIZE = "base.en"  # tiny.en | base.en | small.en | medium.en

SUPPORTED_EXTENSIONS = (
    ("Video Files", "*.mp4 *.mkv *.avi *.mov *.webm"),
    ("All Files",   "*.*"),
)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


# ──────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────
def _seconds_to_srt(seconds: float) -> str:
    """Convert float seconds → SRT timestamp HH:MM:SS,mmm."""
    ms    = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _fmt_time(seconds: float) -> str:
    """Human-readable duration: 1m 23s  or  45s."""
    seconds = max(0, int(seconds))
    m, s = divmod(seconds, 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"


def _probe_duration(video_path: str) -> float | None:
    """Return video duration in seconds via ffprobe, or None on failure."""
    try:
        info = ffmpeg.probe(video_path)
        return float(info["format"]["duration"])
    except Exception:
        return None


# ──────────────────────────────────────────────
#  Worker  (runs on background thread)
# ──────────────────────────────────────────────
class TranscriptionWorker:
    """
    Pipeline:
      1. Probe video duration  → enables real progress + ETA
      2. Extract audio to temp WAV via FFmpeg
      3. Transcribe with faster-whisper (optimised flags)
         — segments are yielded lazily; each one is written to SRT immediately
      4. Temp WAV deleted in finally block
    """

    def __init__(self, video_path: str, callbacks: dict):
        self.video_path = Path(video_path)
        # callbacks: status(str), progress(float|None), eta(str),
        #            segment(idx,start,end,text), done(str), error(str)
        self.cb = callbacks
        self._stop = False

    def run(self) -> None:
        tmp_wav = None
        try:
            # ── 1. Probe ────────────────────────────────────
            self.cb["status"]("Probing video…")
            self.cb["progress"](None)
            duration = _probe_duration(str(self.video_path))
            if duration:
                self.cb["status"](
                    f"Video duration: {_fmt_time(duration)} — extracting audio…"
                )
            else:
                self.cb["status"]("Extracting audio…")

            # ── 2. Extract audio ────────────────────────────
            tmp_wav = self._extract_audio()

            # ── 3. Load model ────────────────────────────────
            self.cb["status"]("Loading AI model…")
            self.cb["progress"](None)
            cpu_cores = os.cpu_count() or 4
            self.cb["status"](f"Loading AI model… ({cpu_cores} CPU threads)")
            model = WhisperModel(
                WHISPER_MODEL_SIZE,
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_cores,  # use ALL physical cores
                num_workers=2,          # parallel segment decoding workers
            )

            # ── 4. Transcribe (streaming) ────────────────────
            self.cb["status"]("Transcribing…")
            srt_path = self._transcribe_streaming(model, tmp_wav, duration)

            self.cb["done"](str(srt_path))

        except FileNotFoundError as exc:
            self.cb["error"](
                f"FFmpeg not found on PATH.\n\n"
                f"Install FFmpeg and add it to system PATH.\n\nDetails: {exc}"
            )
        except Exception as exc:
            self.cb["error"](f"Unexpected error:\n\n{exc}")
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except OSError:
                    pass

    # ── Audio extraction ────────────────────────
    def _extract_audio(self) -> str:
        if not self.video_path.exists():
            raise FileNotFoundError(f"File not found: {self.video_path}")

        fd, tmp_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

        try:
            (
                ffmpeg
                .input(str(self.video_path))
                .output(
                    tmp_path,
                    ac=1, ar=16000,
                    acodec="pcm_s16le",
                    vn=None,
                    af="dynaudnorm",  # single-pass volume normalisation (faster than loudnorm)
                )
                .overwrite_output()
                .run(quiet=True)
            )
        except ffmpeg.Error as exc:
            stderr = exc.stderr.decode(errors="replace") if exc.stderr else ""
            raise RuntimeError(f"FFmpeg audio extraction failed.\n{stderr}") from exc

        return tmp_path

    # ── Streaming transcription ──────────────────
    def _transcribe_streaming(
        self, model: WhisperModel, wav_path: str, duration: float | None
    ) -> Path:
        srt_path  = self.video_path.with_suffix(".srt")
        start_wall = time.monotonic()
        seg_index  = 0

        # Segments with no_speech_prob above this → pure music/noise → skip
        # 0.90 = only skips segments Whisper is 90%+ sure are NOT speech
        # Relaxed from 0.75 to 0.85 so we don't accidentally cut soft or quiet speech
        NO_SPEECH_LIMIT = 0.85

        # Subtitle aesthetic limits
        MAX_WORDS_PER_SUBTITLE = 8
        MAX_PAUSE_SECONDS = 0.4

        segments_gen, _info = model.transcribe(
            wav_path,
            beam_size=3,                       # balanced — better accuracy than greedy, faster than beam 5
            temperature=0,                     # no fallback retries
            vad_filter=True,                   # strip silence before decode
            vad_parameters=dict(
                min_silence_duration_ms=500,   # increased to 500ms so we don't aggressively cut
                speech_pad_ms=400,             # padded to 400ms so we don't clip the start/end of words
            ),
            condition_on_previous_text=False,  # prevents context drift on music
            no_speech_threshold=0.85,          # relaxed so quiet lines are not thrown out
            log_prob_threshold=-1.0,           # default — don't over-filter
            compression_ratio_threshold=2.8,   # only reject extreme repetition
            word_timestamps=True,              # ← KEY: exact per-word start/end
        )

        with open(srt_path, "w", encoding="utf-8") as fh:
            for segment in segments_gen:

                # ── Hallucination / music filter ──────────────────────
                if segment.no_speech_prob > NO_SPEECH_LIMIT:
                    continue

                if not segment.words:
                    # Fallback for empty word arrays (rare but possible)
                    text = segment.text.strip()
                    if not text:
                        continue
                    
                    seg_index += 1
                    fh.write(
                        f"{seg_index}\n"
                        f"{_seconds_to_srt(segment.start)} --> "
                        f"{_seconds_to_srt(segment.end)}\n"
                        f"{text}\n\n"
                    )
                    fh.flush()
                    continue

                # ── Custom Word Chunking & Pause Splitting ───────────
                # We group words into visual subtitles based on:
                # 1. Max word count
                # 2. Natural gaps/pauses (>0.4s) denoting speaker change or breath
                
                chunks = []         # List of {start, end, text} blocks
                current_chunk = []  # List of current word objects
                
                for i, word in enumerate(segment.words):
                    current_chunk.append(word)
                    
                    # Should we split here?
                    # 1. Did we hit the max word limit?
                    hit_max_words = len(current_chunk) >= MAX_WORDS_PER_SUBTITLE
                    
                    # 2. Is there a big pause after this word?
                    big_pause = False
                    if i < len(segment.words) - 1:
                        next_word = segment.words[i+1]
                        if next_word.start - word.end > MAX_PAUSE_SECONDS:
                            big_pause = True
                            
                    # 3. Is it the last word?
                    is_last_word = (i == len(segment.words) - 1)
                    
                    if hit_max_words or big_pause or is_last_word:
                        # Finalize chunk
                        c_text = "".join(w.word for w in current_chunk).strip()
                        c_start = current_chunk[0].start
                        # Add tiny padding to end time so it disappears cleanly (+0.1s max)
                        c_end = current_chunk[-1].end + 0.1
                        
                        chunks.append({
                            "start": c_start,
                            "end": c_end,
                            "text": c_text
                        })
                        
                        # Reset for next block
                        current_chunk = []

                # Write assembled chunks
                for chunk in chunks:
                    seg_index += 1
                    fh.write(
                        f"{seg_index}\n"
                        f"{_seconds_to_srt(chunk['start'])} --> "
                        f"{_seconds_to_srt(chunk['end'])}\n"
                        f"{chunk['text']}\n\n"
                    )
                    fh.flush()

                    # ── Real progress + ETA (Updates per chunk) ───────────
                    elapsed = time.monotonic() - start_wall
                    
                    # Estimate based on the chunk ending time
                    if duration and duration > 0:
                        ratio    = min(chunk['end'] / duration, 1.0)
                        progress = ratio
                        if ratio > 0.01:
                            total_est = elapsed / ratio
                            remaining = max(0, total_est - elapsed)
                            eta_str   = f"ETA: {_fmt_time(remaining)}"
                        else:
                            eta_str = "ETA: calculating…"
                    else:
                        progress = None
                        eta_str  = f"Elapsed: {_fmt_time(elapsed)}"

                    self.cb["progress"](progress)
                    self.cb["eta"](eta_str)
                    self.cb["segment"](seg_index, chunk['start'], chunk['end'], chunk['text'])
                    self.cb["status"](
                        f"Transcribing… sub {seg_index}  |  "
                        f"{_fmt_time(chunk['end'])} processed  |  {eta_str}"
                    )

        return srt_path


# ──────────────────────────────────────────────
#  GUI
# ──────────────────────────────────────────────
class CaptionMakerApp(ctk.CTk):
    """
    Main window.  All heavy work delegated to TranscriptionWorker on a
    daemon thread.  GUI callbacks are marshalled back to the main thread
    via self.after(0, …).
    """

    def __init__(self):
        super().__init__()
        self._selected_video: str | None = None
        self._worker_thread: threading.Thread | None = None
        self._bouncer_job = None   # handle for indeterminate animation

        self._build_ui()
        self._set_idle()

    # ────────────────────────────────────────────
    #  UI Construction
    # ────────────────────────────────────────────
    def _build_ui(self) -> None:
        self.title(APP_TITLE)
        self.geometry(f"{APP_WIDTH}x{APP_HEIGHT}")
        self.resizable(False, False)

        outer = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        outer.pack(fill="both", expand=True, padx=28, pady=22)

        # ── Header ──────────────────────────────
        ctk.CTkLabel(
            outer, text="🎬  Caption Maker",
            font=ctk.CTkFont(size=28, weight="bold"),
        ).pack(pady=(0, 2))
        ctk.CTkLabel(
            outer,
            text="Offline AI  •  No internet required  •  CPU optimised",
            font=ctk.CTkFont(size=12),
            text_color="gray60",
        ).pack(pady=(0, 18))

        # ── File card ───────────────────────────
        self._file_card = ctk.CTkFrame(outer, corner_radius=12, height=90)
        self._file_card.pack(fill="x", pady=(0, 16))
        self._file_card.pack_propagate(False)

        self._icon_lbl = ctk.CTkLabel(
            self._file_card, text="📂",
            font=ctk.CTkFont(size=28),
        )
        self._icon_lbl.place(relx=0.5, rely=0.32, anchor="center")

        self._file_lbl = ctk.CTkLabel(
            self._file_card, text="No file selected",
            font=ctk.CTkFont(size=12), text_color="gray60",
        )
        self._file_lbl.place(relx=0.5, rely=0.72, anchor="center")

        # ── Buttons ──────────────────────────────
        btn_row = ctk.CTkFrame(outer, fg_color="transparent")
        btn_row.pack(fill="x", pady=(0, 16))
        btn_row.columnconfigure((0, 1), weight=1)

        self._select_btn = ctk.CTkButton(
            btn_row, text="📁  Select Video File",
            height=42, corner_radius=10,
            font=ctk.CTkFont(size=13),
            command=self._select_video,
        )
        self._select_btn.grid(row=0, column=0, padx=(0, 6), sticky="ew")

        self._go_btn = ctk.CTkButton(
            btn_row, text="⚡  Generate Subtitles",
            height=42, corner_radius=10,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#1f6aa5", hover_color="#144870",
            command=self._start,
            state="disabled",
        )
        self._go_btn.grid(row=0, column=1, padx=(6, 0), sticky="ew")

        # ── Status row ───────────────────────────
        ctk.CTkFrame(outer, height=1, fg_color="gray25").pack(fill="x", pady=(0, 10))

        st_row = ctk.CTkFrame(outer, fg_color="transparent")
        st_row.pack(fill="x")
        ctk.CTkLabel(
            st_row, text="Status:", width=58,
            font=ctk.CTkFont(size=12, weight="bold"), anchor="w",
        ).pack(side="left")
        self._status_lbl = ctk.CTkLabel(
            st_row, text="",
            font=ctk.CTkFont(size=12), anchor="w",
        )
        self._status_lbl.pack(side="left", fill="x", expand=True)

        # ── ETA label ────────────────────────────
        self._eta_lbl = ctk.CTkLabel(
            outer, text="",
            font=ctk.CTkFont(size=12), text_color="#4FC3F7", anchor="e",
        )
        self._eta_lbl.pack(fill="x", pady=(2, 0))

        # ── Progress bar ─────────────────────────
        self._pbar = ctk.CTkProgressBar(outer, height=14, corner_radius=7)
        self._pbar.pack(fill="x", pady=(6, 14))

        # ── Live subtitles log ───────────────────
        ctk.CTkLabel(
            outer, text="Live Subtitles",
            font=ctk.CTkFont(size=11, weight="bold"), anchor="w",
        ).pack(fill="x", pady=(0, 3))

        self._log = ctk.CTkTextbox(
            outer, height=160, corner_radius=8,
            font=ctk.CTkFont(family="Consolas", size=11),
            state="disabled",
        )
        self._log.pack(fill="x")

    # ────────────────────────────────────────────
    #  State helpers
    # ────────────────────────────────────────────
    def _set_idle(self) -> None:
        self._set_status("Idle — select a video file to begin.", "gray60")
        self._eta_lbl.configure(text="")
        self._pbar.set(0)
        self._select_btn.configure(state="normal")
        self._go_btn.configure(
            state="normal" if self._selected_video else "disabled"
        )

    def _set_busy(self) -> None:
        self._select_btn.configure(state="disabled")
        self._go_btn.configure(state="disabled")

    def _set_status(self, text: str, color: str = "white") -> None:
        self._status_lbl.configure(text=text, text_color=color)

    def _append_log(self, text: str) -> None:
        self._log.configure(state="normal")
        self._log.insert("end", text + "\n")
        self._log.see("end")
        self._log.configure(state="disabled")

    # ────────────────────────────────────────────
    #  Indeterminate animation (used before duration known)
    # ────────────────────────────────────────────
    def _start_bounce(self) -> None:
        self._bval = 0.0
        self._bdir = 1
        self._bounce()

    def _bounce(self) -> None:
        self._bval += 0.015 * self._bdir
        if self._bval >= 1.0:
            self._bval, self._bdir = 1.0, -1
        elif self._bval <= 0.0:
            self._bval, self._bdir = 0.0, 1
        self._pbar.set(self._bval)
        self._bouncer_job = self.after(25, self._bounce)

    def _stop_bounce(self) -> None:
        if self._bouncer_job:
            self.after_cancel(self._bouncer_job)
            self._bouncer_job = None

    # ────────────────────────────────────────────
    #  File selection
    # ────────────────────────────────────────────
    def _select_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Select video file",
            filetypes=SUPPORTED_EXTENSIONS,
        )
        if not path:
            return
        self._selected_video = path
        name = Path(path).name
        self._icon_lbl.configure(text="🎥")
        self._file_lbl.configure(text=name, text_color="white")
        self._go_btn.configure(state="normal")
        self._set_status(f"Ready — {name}")
        self._append_log(f"[file] {path}")

    # ────────────────────────────────────────────
    #  Start transcription
    # ────────────────────────────────────────────
    def _start(self) -> None:
        if not self._selected_video:
            messagebox.showwarning("No File", "Please select a video first.")
            return
        if self._worker_thread and self._worker_thread.is_alive():
            messagebox.showinfo("Busy", "Transcription is already running.")
            return

        self._set_busy()
        self._start_bounce()

        callbacks = {
            "status":  self._cb_status,
            "progress": self._cb_progress,
            "eta":     self._cb_eta,
            "segment": self._cb_segment,
            "done":    self._cb_done,
            "error":   self._cb_error,
        }
        worker = TranscriptionWorker(self._selected_video, callbacks)
        self._worker_thread = threading.Thread(target=worker.run, daemon=True)
        self._worker_thread.start()

    # ────────────────────────────────────────────
    #  Worker callbacks  (always dispatched via after(0, …))
    # ────────────────────────────────────────────
    def _cb_status(self, msg: str) -> None:
        self.after(0, lambda: self._set_status(msg))

    def _cb_progress(self, value) -> None:
        if value is None:
            return   # still in bounce mode
        self.after(0, self._stop_bounce)
        self.after(0, lambda: self._pbar.set(value))

    def _cb_eta(self, text: str) -> None:
        self.after(0, lambda: self._eta_lbl.configure(text=text))

    def _cb_segment(self, idx: int, start: float, end: float, text: str) -> None:
        ts  = f"{_seconds_to_srt(start)} → {_seconds_to_srt(end)}"
        msg = f"[{idx:>4}] {ts}\n       {text}"
        self.after(0, lambda: self._append_log(msg))

    def _cb_done(self, srt_path: str) -> None:
        self.after(0, self._stop_bounce)
        self.after(0, lambda: self._pbar.set(1.0))
        self.after(0, lambda: self._eta_lbl.configure(text=""))
        self.after(0, lambda: self._set_status(
            f"✅  Done!  →  {Path(srt_path).name}", "#4CAF50"
        ))
        self.after(0, lambda: self._append_log(f"\n[done] SRT saved → {srt_path}"))
        self.after(0, self._set_idle)

    def _cb_error(self, msg: str) -> None:
        self.after(0, self._stop_bounce)
        self.after(0, lambda: self._pbar.set(0))
        self.after(0, lambda: self._eta_lbl.configure(text=""))
        self.after(0, lambda: self._set_status("❌  Error — check log.", "#F44336"))
        self.after(0, lambda: self._append_log(f"[ERROR] {msg}"))
        self.after(0, lambda: messagebox.showerror("Error", msg))
        self.after(0, self._set_idle)


# ──────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────
def main() -> None:
    CaptionMakerApp().mainloop()


if __name__ == "__main__":
    main()
