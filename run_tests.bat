@echo off
setlocal
chcp 65001 > nul

echo ========================================
echo    Whisper Transcription - Test Suite
echo ========================================
echo.

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Please run setup_env.bat first.
    pause
    exit /b 1
)

set HF_HUB_DISABLE_SYMLINKS_WARNING=1

if /i "%~1"=="integration" (
    echo [INFO] Running unit tests + integration tests ^(may download tiny model^)...
    set RUN_WHISPER_INTEGRATION=1
    .\venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
) else (
    echo [INFO] Running fast unit tests ^(mocked, no model download^)...
    set RUN_WHISPER_INTEGRATION=
    .\venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
)

set TEST_EXIT=%ERRORLEVEL%

echo.
if %TEST_EXIT% EQU 0 (
    echo [SUCCESS] All tests passed.
) else (
    echo [FAIL] Some tests failed. Exit code: %TEST_EXIT%
)

echo.
echo Optional: run_tests.bat integration  ^(slow, real Whisper tiny model^)
pause
exit /b %TEST_EXIT%
