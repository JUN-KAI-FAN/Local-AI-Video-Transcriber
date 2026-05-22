# Local AI Video Transcriber (Whisper-powered)

> **Platform: Windows 10 / 11 only**  
> Automated setup and launch use `.bat` scripts. The core engine is Python (`transcribe.py`); macOS/Linux users may run it manually but are not officially supported.

A privacy-focused tool that converts video files into local `.txt` transcripts and `.srt` subtitles using [faster-whisper](https://github.com/SYSTRAN/faster-whisper).

## Features

- **Privacy first** — All processing runs locally; no upload of your media.
- **GPU acceleration** — Optional NVIDIA CUDA support for faster inference.
- **Interactive CLI** — Select files and model size from a simple menu.
- **Model sizes** — `tiny` through `large-v3`.
- **VAD** — Skips silent segments to reduce hallucinations.
- **Performance tuning** — CPU thread limits, progress bar, audio cache, buffered writes.

---

## Quick start (Windows — recommended)

### 1. Install

Double-click or run in Command Prompt:

```bat
setup_env.bat
```

This checks Python / FFmpeg, creates `venv`, and installs packages from `requirements.txt`.  
If an NVIDIA GPU is detected, you can optionally install CUDA packages from `requirements-gpu.txt`.

### 2. Transcribe

1. Copy your video files into the project folder.
2. Run:

```bat
run_transcribe.bat
```

3. Choose a file number and model size (1–5).
4. Outputs appear next to the video:
   - `YourVideo.txt`
   - `YourVideo.srt`

---

## Advanced setup (manual / other systems)

Official support is **Windows only**. On macOS or Linux you may try the Python path at your own risk.

```bash
# Python 3.10+ recommended
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt

# Optional GPU (NVIDIA, Windows/Linux with CUDA)
pip install -r requirements-gpu.txt

# FFmpeg must be on PATH
python transcribe.py
```

Place videos in the project directory (or adjust the script to accept paths).

---

## Automated tests

After `setup_env.bat`:

```bat
run_tests.bat
```

Fast unit tests (mocked, no model download).

```bat
run_tests.bat integration
```

End-to-end test with the real `tiny` model (first run may download weights).

Or manually:

```bat
venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

---

## Usage example

```text
========================================
      Whisper Transcription Tool
========================================
Available files:
1. Lecture_01.mp4
0. Exit

Select file number (1-1): 1
...
Enter 1-5 (Default 3): 3

[INFO] Using GPU (CUDA) mode
[SUCCESS] Transcription completed in 120.50 seconds
Output files:
1. Lecture_01.txt
2. Lecture_01.srt
```

---

## Uninstall

1. Run `uninstall_env.bat` to remove `venv` and optional model cache.
2. Delete the project folder.

---

## Performance tuning

| Setting | Default | Purpose |
| --- | --- | --- |
| Process priority | Below Normal (Windows) | Keeps other apps responsive |
| `cpu_threads` | Half of cores, max 4 | Limits CPU usage |
| `beam_size` | 1 | Faster than library default (5) |
| Progress | tqdm bar | Less console I/O than printing every line |
| Model cache | On | Reuse loaded model in one session |
| Audio cache | `.whisper16k.wav` | Skip re-decoding on re-runs |

```bat
set WHISPER_CPU_THREADS=2
set WHISPER_BEAM_SIZE=5
set WHISPER_VERBOSE=1
set WHISPER_NO_PROGRESS=1
set WHISPER_USE_FFMPEG=0
set WHISPER_AUDIO_CACHE=0
```

### Model download issues

The tool tries **huggingface.co** first, then **hf-mirror.com**:

```bat
set HF_ENDPOINT=https://huggingface.co
set WHISPER_HF_ENDPOINTS=https://hf-mirror.com,https://huggingface.co
```

---

## Project layout

| File | Purpose |
| --- | --- |
| `setup_env.bat` | Windows one-click environment setup |
| `run_transcribe.bat` | Windows launcher |
| `run_tests.bat` | Test runner |
| `transcribe.py` | Core transcription logic |
| `requirements.txt` | Python dependencies |
| `requirements-gpu.txt` | Optional NVIDIA CUDA packages |
| `tests/` | Automated tests |

---

## Technical specifications

- **AI core**: OpenAI Whisper  
- **Engine**: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2)  
- **VAD**: Silero VAD  
- **Python**: 3.10+ (3.11 recommended on Windows)

---

## License

This project is licensed under the [MIT License](LICENSE).

---

*For productivity and educational use. Ensure you comply with copyright and privacy regulations when transcribing content.*
