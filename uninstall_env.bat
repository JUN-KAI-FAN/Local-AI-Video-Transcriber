@echo off
setlocal enabledelayedexpansion
chcp 65001 > nul

echo ==============================================
echo    Whisper Transcription Cleanup Utility
echo ==============================================
echo.
echo This script will perform the following actions:
echo 1. Remove the Python virtual environment - venv folder
echo 2. Option to clear downloaded AI models - Hugging Face cache
echo.

set /p confirm="Are you sure you want to remove the environment? [Y/N]: "
if /i "!confirm!" neq "Y" (
    echo [INFO] Operation cancelled.
    pause
    exit /b
)

REM --- 1. Delete venv ---
if exist "venv" (
    echo [INFO] Deleting virtual environment venv...
    rmdir /s /q "venv"
    echo [SUCCESS] Virtual environment removed.
) else (
    echo [INFO] venv folder not found. Skipping.
)

REM --- 2. Cleanup model cache ---
echo.
echo [NOTE] AI models are stored in: %USERPROFILE%\.cache\huggingface
echo These files can occupy several GBs of disk space.
set /p clean_models="Delete downloaded models as well? [Y/N]: "

if /i "!clean_models!"=="Y" (
    echo [INFO] Cleaning model cache...
    if exist "%USERPROFILE%\.cache\huggingface\hub" (
        pushd "%USERPROFILE%\.cache\huggingface\hub"
        for /d %%i in (models--Systran--faster-whisper-*) do (
            echo Deleting: %%i
            rmdir /s /q "%%i"
        )
        popd
        echo [SUCCESS] Model cache cleared.
    ) else (
        echo [INFO] Cache directory not found.
    )
)

echo.
echo ==============================================
echo    Cleanup Finished.
echo    You can now delete the remaining project files.
echo ==============================================
pause
