import ctypes
import os
import shutil
import subprocess
import sys
import time

# Suppress Windows symlink warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Model files required by faster-whisper (CTranslate2 format)
_MODEL_FILE_PATTERNS = [
    "model.bin",
    "config.json",
    "tokenizer.json",
    "vocabulary.txt",
    "preprocessor_config.json",
]


def _resolve_cpu_threads():
    """Reserve CPU for the OS and other apps on company laptops."""
    override = os.environ.get("WHISPER_CPU_THREADS")
    if override:
        try:
            return max(1, int(override))
        except ValueError:
            pass
    cores = os.cpu_count() or 4
    # Use at most half of logical cores, capped at 4
    return max(2, min(4, cores // 2))


CPU_THREADS = _resolve_cpu_threads()
os.environ["OMP_NUM_THREADS"] = str(CPU_THREADS)

# beam_size=1 is much faster than the library default (5) with minor accuracy trade-off
BEAM_SIZE = int(os.environ.get("WHISPER_BEAM_SIZE", "1"))
# Show tqdm progress bar during transcription (set WHISPER_NO_PROGRESS=1 to disable)
SHOW_PROGRESS = os.environ.get("WHISPER_NO_PROGRESS", "").strip().lower() not in (
    "1",
    "true",
    "yes",
)
# Set WHISPER_VERBOSE=1 to print each transcribed segment (more console I/O)
VERBOSE_SEGMENTS = os.environ.get("WHISPER_VERBOSE", "").strip().lower() in (
    "1",
    "true",
    "yes",
)
# Prefer ffmpeg for audio decode (often faster than PyAV on large videos)
USE_FFMPEG_AUDIO = os.environ.get("WHISPER_USE_FFMPEG", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)
# Save 16 kHz mono WAV beside the video for faster re-runs (same recognition input)
AUDIO_CACHE = os.environ.get("WHISPER_AUDIO_CACHE", "1").strip().lower() not in (
    "0",
    "false",
    "no",
)
WHISPER_SAMPLE_RATE = 16000
_WRITE_BUFFER_BYTES = 1024 * 1024


def set_low_process_priority():
    """Lower priority so switching to other apps stays responsive (Windows)."""
    if sys.platform != "win32":
        return
    try:
        BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetPriorityClass(handle, BELOW_NORMAL_PRIORITY_CLASS)
        print("[INFO] Process priority set to Below Normal (other apps stay responsive)")
    except Exception:
        pass


def setup_cuda_paths():
    """Add NVIDIA DLL directories to the search path for Windows."""
    if sys.platform == "win32":
        venv_base = os.path.join(os.getcwd(), "venv", "Lib", "site-packages", "nvidia")
        if os.path.exists(venv_base):
            for folder in ["cublas", "cudnn", "cuda_nvrtc"]:
                dll_path = os.path.join(venv_base, folder, "bin")
                if os.path.exists(dll_path):
                    print(f"[INFO] Adding DLL directory: {dll_path}")
                    os.add_dll_directory(dll_path)


setup_cuda_paths()

try:
    import numpy as np
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio
    from huggingface_hub import snapshot_download

    _DEPS_AVAILABLE = True
except ImportError:
    np = None  # type: ignore[assignment]
    WhisperModel = None  # type: ignore[misc, assignment]
    decode_audio = None  # type: ignore[misc, assignment]
    snapshot_download = None  # type: ignore[misc, assignment]
    _DEPS_AVAILABLE = False


def require_dependencies():
    if not _DEPS_AVAILABLE:
        raise ImportError(
            "Required libraries not found. Please run setup_env.bat first."
        )


# Reuse loaded models across multiple videos in one session
_model_cache = {}
_model_path_cache = {}


def clear_model_cache():
    """Clear in-memory model caches (used by tests and long-running sessions)."""
    _model_cache.clear()
    _model_path_cache.clear()


def _hf_download_endpoints():
    """
    Build an ordered list of Hugging Face Hub endpoints to try.
    Official hub first; mirror as fallback for regions where huggingface.co is slow.
    Override with HF_ENDPOINT (single endpoint) or WHISPER_HF_ENDPOINTS (comma-separated).
    """
    custom_list = os.environ.get("WHISPER_HF_ENDPOINTS", "").strip()
    if custom_list:
        return [e.strip().rstrip("/") for e in custom_list.split(",") if e.strip()]

    endpoints = []
    preferred = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if preferred:
        endpoints.append(preferred)

    official = "https://huggingface.co"
    mirror = "https://hf-mirror.com"
    for url in (official, mirror):
        if url not in endpoints:
            endpoints.append(url)
    return endpoints


def _download_model_snapshot(model_repo):
    """Try multiple Hub endpoints until one succeeds."""
    errors = []
    for endpoint in _hf_download_endpoints():
        try:
            print(f"[INFO] Trying download source: {endpoint}")
            return snapshot_download(
                repo_id=model_repo,
                allow_patterns=_MODEL_FILE_PATTERNS,
                endpoint=endpoint,
            )
        except Exception as e:
            errors.append((endpoint, e))
            print(f"[WARN] Download failed from {endpoint}: {e}")

    details = "\n".join(f"  - {ep}: {err}" for ep, err in errors)
    raise RuntimeError(
        "Could not download the Whisper model from any Hugging Face endpoint.\n"
        f"Tried:\n{details}\n"
        "Tips: check network/proxy; set HF_ENDPOINT=https://huggingface.co "
        "or WHISPER_HF_ENDPOINTS=https://hf-mirror.com,https://huggingface.co"
    )


def get_model_path(model_size):
    require_dependencies()
    if model_size in _model_path_cache:
        return _model_path_cache[model_size]

    model_repo = f"Systran/faster-whisper-{model_size}"
    print(f"\n[INFO] Checking/Downloading model: {model_size}...")
    model_path = _download_model_snapshot(model_repo)
    _model_path_cache[model_size] = model_path
    print(f"[INFO] Model path: {model_path}")
    return model_path


def load_whisper_model(model_size):
    if model_size in _model_cache:
        print(f"[INFO] Reusing cached model: {model_size}")
        return _model_cache[model_size]

    model_path = get_model_path(model_size)
    print(f"[INFO] Loading model into memory (cpu_threads={CPU_THREADS})...")

    model = None
    gpu_error = None
    for compute_type in ("int8_float16", "float16"):
        try:
            print(f"[INFO] Attempting GPU acceleration ({compute_type})...")
            model = WhisperModel(
                model_path,
                device="cuda",
                compute_type=compute_type,
                cpu_threads=CPU_THREADS,
                num_workers=1,
            )
            print(f"[INFO] Using GPU (CUDA) mode, compute_type={compute_type}")
            break
        except Exception as e:
            gpu_error = e

    if model is None:
        print(f"[WARN] GPU initialization failed, falling back to CPU. Reason: {gpu_error}")
        model = WhisperModel(
            model_path,
            device="cpu",
            compute_type="int8",
            cpu_threads=CPU_THREADS,
            num_workers=1,
        )
        print(f"[INFO] Using CPU mode, compute_type=int8, cpu_threads={CPU_THREADS}")

    _model_cache[model_size] = model
    return model


def _audio_cache_path(video_path):
    return f"{video_path}.whisper16k.wav"


def _ffmpeg_available():
    return bool(shutil.which("ffmpeg"))


def _decode_audio_ffmpeg(video_path):
    """Decode media to 16 kHz mono float32 via ffmpeg stdout (no temp file)."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        video_path,
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(WHISPER_SAMPLE_RATE),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "pipe:1",
    ]
    result = subprocess.run(cmd, capture_output=True, check=False)
    if result.returncode != 0:
        err = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed: {err or 'unknown error'}")
    audio = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32)
    audio /= 32768.0
    return audio


def _write_wav_cache(video_path, audio):
    cache_path = _audio_cache_path(video_path)
    tmp_path = f"{cache_path}.tmp"
    import wave

    pcm = (audio * 32768.0).clip(-32768, 32767).astype(np.int16)
    with wave.open(tmp_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(WHISPER_SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
    os.replace(tmp_path, cache_path)
    return cache_path


def prepare_audio_input(video_path):
    """
    Prepare audio for Whisper without changing model input format (16 kHz mono).
    - Re-use sidecar WAV cache when up to date (skips re-decoding video).
    - Prefer ffmpeg pipe (less overhead than demuxing video in-process).
    - Fall back to faster_whisper.decode_audio (PyAV).
    """
    require_dependencies()
    video_path = os.path.abspath(video_path)
    cache_path = _audio_cache_path(video_path)

    if AUDIO_CACHE and os.path.isfile(cache_path):
        if os.path.getmtime(cache_path) >= os.path.getmtime(video_path):
            print(f"[INFO] Using cached 16 kHz audio: {cache_path}")
            return decode_audio(cache_path, sampling_rate=WHISPER_SAMPLE_RATE)

    if USE_FFMPEG_AUDIO and _ffmpeg_available():
        print("[INFO] Extracting audio via ffmpeg (16 kHz mono)...")
        audio = _decode_audio_ffmpeg(video_path)
        if AUDIO_CACHE:
            try:
                written = _write_wav_cache(video_path, audio)
                print(f"[INFO] Audio cache saved: {written}")
            except OSError as e:
                print(f"[WARN] Could not save audio cache: {e}")
        return audio

    print("[INFO] Extracting audio via PyAV (embedded decoder)...")
    return decode_audio(video_path, sampling_rate=WHISPER_SAMPLE_RATE)


def write_transcription_outputs(video_path, segments):
    """
    Buffer subtitle text in memory and flush once per file (fewer disk writes).
    Content is identical to incremental per-segment writes.
    """
    output_txt = video_path.rsplit(".", 1)[0] + ".txt"
    output_srt = video_path.rsplit(".", 1)[0] + ".srt"

    txt_parts = []
    srt_parts = []
    segment_count = 0

    for i, segment in enumerate(segments):
        txt_parts.append(segment.text)
        txt_parts.append("\n")

        start = format_timestamp(segment.start)
        end = format_timestamp(segment.end)
        srt_parts.append(f"{i + 1}\n{start} --> {end}\n{segment.text}\n\n")

        segment_count += 1
        if VERBOSE_SEGMENTS:
            print(f"[{start}] {segment.text}")

    txt_body = "".join(txt_parts)
    srt_body = "".join(srt_parts)

    with open(output_txt, "w", encoding="utf-8", buffering=_WRITE_BUFFER_BYTES) as f:
        f.write(txt_body)
    with open(output_srt, "w", encoding="utf-8", buffering=_WRITE_BUFFER_BYTES) as f:
        f.write(srt_body)

    return output_txt, output_srt, segment_count


def transcribe_video(video_path, model_size="small"):
    model = load_whisper_model(model_size)

    print(f"[INFO] Starting transcription: {video_path}")
    print(f"[INFO] Inference settings: beam_size={BEAM_SIZE}, vad_filter=True")
    start_time = time.time()

    audio_input = prepare_audio_input(video_path)

    if SHOW_PROGRESS:
        print("[INFO] Transcribing (progress bar below)...")
    else:
        print("[INFO] Transcribing...")

    segments, info = model.transcribe(
        audio_input,
        beam_size=BEAM_SIZE,
        language="zh",
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=1000),
        condition_on_previous_text=False,
        log_progress=SHOW_PROGRESS,
    )

    print(
        f"[INFO] Detected language: {info.language} "
        f"(probability: {info.language_probability:.2f}, duration: {info.duration:.1f}s)"
    )

    output_txt, output_srt, segment_count = write_transcription_outputs(
        video_path, segments
    )

    end_time = time.time()
    print(f"\n[SUCCESS] Transcription completed in {end_time - start_time:.2f} seconds")
    print(f"[INFO] Total segments: {segment_count}")
    print(f"Output files:\n1. {output_txt}\n2. {output_srt}")


def format_timestamp(seconds):
    td = time.gmtime(seconds)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{time.strftime('%H:%M:%S', td)},{ms:03d}"


def get_video_files():
    extensions = [".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".webm"]
    files = [
        f
        for f in os.listdir(".")
        if os.path.isfile(f) and os.path.splitext(f)[1].lower() in extensions
    ]
    return sorted(files)


if __name__ == "__main__":
    try:
        require_dependencies()
    except ImportError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    set_low_process_priority()
    print(f"[INFO] CPU threads limited to {CPU_THREADS} (set WHISPER_CPU_THREADS to override)")

    while True:
        print("\n" + "=" * 40)
        print("      Whisper Transcription Tool")
        print("=" * 40)

        video_files = get_video_files()

        if not video_files:
            print("[ERROR] No supported video files found in current directory.")
            break

        print("Available files:")
        for i, f in enumerate(video_files, 1):
            print(f"{i}. {f}")
        print("0. Exit")

        file_choice = input(f"\nSelect file number (1-{len(video_files)}): ").strip()

        if file_choice == "0":
            break

        try:
            idx = int(file_choice) - 1
            if idx < 0 or idx >= len(video_files):
                print("[ERROR] Invalid selection.")
                continue
            selected_video = video_files[idx]
        except ValueError:
            print("[ERROR] Please enter a valid number.")
            continue

        print("-" * 30)
        print("Select Model Size (more parameters = higher accuracy but slower):")
        print("1. tiny    (Fastest, lowest accuracy)")
        print("2. base    (Fast, low accuracy)")
        print("3. small   (Balanced, recommended)")
        print("4. medium  (High accuracy, moderate speed)")
        print("5. large-v3 (Best accuracy, slowest)")

        model_choice = input("\nEnter 1-5 (Default 3): ").strip()

        model_map = {
            "1": "tiny",
            "2": "base",
            "3": "small",
            "4": "medium",
            "5": "large-v3",
        }

        selected_model = model_map.get(model_choice, "small")
        print(f"\n[INIT] File: {selected_video} | Model: {selected_model}")

        try:
            transcribe_video(selected_video, model_size=selected_model)
            print("\n" + "-" * 40)
            print(f"[INFO] Process finished for {selected_video}")

            cont = input("\nProcess another file? (Y/N, Default Y): ").strip().upper()
            if cont == "N":
                break
        except Exception as e:
            print(f"\n[FATAL] Transcription failed: {e}")
            print("Please check your network or GPU drivers.")
            input("\nPress Enter to return to menu...")
            continue

    print("\nExiting...")
