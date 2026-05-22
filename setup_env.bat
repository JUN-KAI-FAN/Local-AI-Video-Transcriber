@echo off
setlocal enabledelayedexpansion
chcp 65001 > nul

echo ==============================================
echo    Whisper Transcription Environment Setup
echo ==============================================
echo.

REM --- 1. Detect Python ---
set PYTHON_CMD=python
python --version >nul 2>&1
if !errorlevel! neq 0 (
    set PYTHON_CMD=python3
    python3 --version >nul 2>&1
)
if !errorlevel! neq 0 (
    set PYTHON_CMD=py
    py --version >nul 2>&1
)

if !errorlevel! neq 0 (
    echo [INFO] Python not found. Attempting install...
    winget install --id Python.Python.3.11 --exact --silent --accept-package-agreements --accept-source-agreements
    echo [REBOOT] Please restart this script after installation.
    pause
    exit /b
)
echo [SUCCESS] Python detected: !PYTHON_CMD!

REM --- 2. Detect FFmpeg ---
ffmpeg -version >nul 2>&1
if !errorlevel! neq 0 (
    echo [INFO] FFmpeg not found. Attempting install...
    winget install --id Gyan.FFmpeg --exact --silent --accept-package-agreements --accept-source-agreements
) else (
    echo [SUCCESS] FFmpeg detected.
)

REM --- 3. Create Virtual Environment ---
if not exist "venv" (
    echo [INFO] Creating virtual environment venv...
    !PYTHON_CMD! -m venv venv
)

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment creation failed.
    echo Please try running: !PYTHON_CMD! -m venv venv
    pause
    exit /b
)
echo [SUCCESS] Virtual environment ready.

REM --- 4. Install Dependencies ---
echo [INFO] Installing core packages from requirements.txt...
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt

REM --- 5. GPU Detection ---
nvidia-smi >nul 2>&1
if !errorlevel! equ 0 (
    echo [DETECT] NVIDIA GPU found.
    echo [INFO] GPU acceleration requires ~1.2GB download (requirements-gpu.txt).
    set /p use_gpu="Enable GPU acceleration? [Y/N]: "
    if /i "!use_gpu!"=="Y" (
        .\venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
    )
)

echo.
echo ==============================================
echo    Setup Complete.
echo    You can now run: run_transcribe.bat
echo ==============================================
pause
