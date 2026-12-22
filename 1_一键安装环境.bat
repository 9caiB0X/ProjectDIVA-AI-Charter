@echo off
setlocal
cd /d "%~dp0"

echo ==================================================================
echo   Project DIVA Mega Mix+ AI Auto-Charter ^& Mod Builder
echo   Created by KuRnTa  ^|  Bilibili: https://space.bilibili.com/431800225
echo   [Setup] One-Click Environment Installer (.venv + PyTorch CUDA)
echo ==================================================================
echo.

set "BASE_PY="
set "BASE_ARGS="

call :try_py py -3.10
call :try_py py -3.11
call :try_py py -3
for /f "delims=" %%P in ('where python 2^>nul') do call :try_py "%%P"
call :try_py "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
call :try_py "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
call :try_py "C:\Python310\python.exe"
call :try_py "C:\Python311\python.exe"
call :try_py "%USERPROFILE%\anaconda3\envs\mapperatorinator\python.exe"
call :try_py "%USERPROFILE%\anaconda3\python.exe"
call :try_py "%USERPROFILE%\miniconda3\python.exe"
call :try_py "C:\ProgramData\anaconda3\python.exe"
call :try_py "C:\ProgramData\miniconda3\python.exe"

if not defined BASE_PY (
    echo [ERROR] Python 3.10+ not found. Please install Python 3.10 and check Add to PATH:
    echo         https://www.python.org/downloads/release/python-31011/
    pause
    exit /b 1
)
echo [OK] Found Python: "%BASE_PY%" %BASE_ARGS%
if "%~1"=="--check-only" exit /b 0

if not exist ".venv\Scripts\python.exe" (
    echo [Step 1/4] Creating isolated virtual environment .venv ...
    "%BASE_PY%" %BASE_ARGS% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv. Please make sure Python 3.10 is installed cleanly.
        pause
        exit /b 1
    )
) else (
    echo [Step 1/4] Reusing existing .venv.
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
"%VENV_PY%" -m pip install --upgrade pip

echo.
echo [Step 2/4] Installing PyTorch + TorchVision + TorchAudio (CUDA 12.4)...
"%VENV_PY%" -c "import torch, torchvision, torchaudio; assert torch.cuda.is_available()" >nul 2>&1
if errorlevel 1 (
    "%VENV_PY%" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    if errorlevel 1 (
        echo [WARN] CUDA 12.4 wheel index failed, trying CUDA 12.1...
        "%VENV_PY%" -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    )
) else (
    echo [OK] CUDA PyTorch + TorchVision + TorchAudio already ready.
)

echo.
echo [Step 3/4] Installing all project dependencies (locking CUDA PyTorch)...
"%VENV_PY%" -c "import importlib.metadata as m; open('.venv\\torch_lock.txt','w').write('\n'.join(f'{p}=={m.version(p)}' for p in ('torch','torchvision','torchaudio')))"
"%VENV_PY%" -m pip install -r requirements.txt -c ".venv\torch_lock.txt"
if errorlevel 1 (
    echo [ERROR] pip install -r requirements.txt failed. Check your network/proxy and retry.
    pause
    exit /b 1
)

echo.
echo [Step 4/4] Verifying core imports, CUDA status, and FFmpeg ...
"%VENV_PY%" -c "import gradio, torch, torchvision, torchaudio, transformers, soundfile, librosa, PIL, wannacri, audio_separator, stable_whisper, nnAudio, einops, hydra, omegaconf, pandas; print('[OK] All Python packages verified! Torch =', torch.__version__, 'CUDA =', torch.cuda.is_available())"
if errorlevel 1 (
    echo [ERROR] Package verification failed. Please check the error above.
    pause
    exit /b 1
)

where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [TIP] ffmpeg not found in PATH. Install it via PowerShell:
    echo       winget install Gyan.FFmpeg
) else (
    echo [OK] FFmpeg is ready.
)

echo.
echo ==================================================================
echo   Setup Complete!
echo   1. Drop DIVA_AI_weights_core.zip into this folder (auto-extracted)
echo   2. Double-click start_diva_gui.bat to launch!
echo ==================================================================
pause
exit /b 0

:try_py
if defined BASE_PY exit /b 0
set "_CAND=%~1"
set "_ARG=%~2"
if "%_CAND%"=="" exit /b 0
if not "%_CAND%"=="py" if not exist "%_CAND%" exit /b 0
"%_CAND%" %_ARG% -c "import sys, venv; assert (3, 10) <= sys.version_info[:2] <= (3, 12)" >nul 2>&1
if errorlevel 1 exit /b 0
set "BASE_PY=%_CAND%"
set "BASE_ARGS=%_ARG%"
exit /b 0