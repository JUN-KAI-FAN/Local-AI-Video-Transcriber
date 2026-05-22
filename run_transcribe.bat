@echo off
setlocal
chcp 65001 > nul

echo [INFO] Verifying environment...

REM Check if virtual environment exists
if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Please run setup_env.bat first.
    pause
    exit /b
)

REM Optional: force a specific Hub endpoint (uncomment one line if needed)
REM set HF_ENDPOINT=https://hf-mirror.com
REM set WHISPER_HF_ENDPOINTS=https://hf-mirror.com,https://huggingface.co

echo [INFO] Initializing Whisper Transcription Tool...
echo.

REM Execute Python script and capture exit code
.\venv\Scripts\python.exe transcribe.py
set PY_EXIT_CODE=%ERRORLEVEL%

if %PY_EXIT_CODE% NEQ 0 (
    echo.
    echo [WARN] Application exited with code %PY_EXIT_CODE%.
    pause
) else (
    echo.
    echo [SUCCESS] Process finished successfully.
    pause
)

endlocal
