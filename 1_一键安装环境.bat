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

REM 1) Try Windows Python launcher (py -3.10)
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.10 -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
    if %errorlevel%==0 (
        set "BASE_PY=py"
        set "BASE_ARGS=-3.10"
    )
)

REM 2) Try python in PATH (verify it is real Python, not Microsoft Store stub)
if not defined BASE_PY (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        if not defined BASE_PY (
            "%%P" -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
            if not errorlevel 1 set "BASE_PY=%%P"
        )
    )
)

REM 3) Try standard Python 3.10/3.11 and Anaconda/Miniconda install paths (even if not in PATH)
if not defined BASE_PY (
    for %%C in (
        "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
        "C:\Python310\python.exe"
        "C:\Python311\python.exe"
        "%USERPROFILE%\anaconda3\envs\mapperatorinator\python.exe"
        "%USERPROFILE%\anaconda3\python.exe"
        "%USERPROFILE%\miniconda3\python.exe"
        "C:\ProgramData\anaconda3\python.exe"
        "C:\ProgramData\miniconda3\python.exe"
    ) do (
        if not defined BASE_PY if exist %%C (
            %%C -c "import sys; assert sys.version_info >= (3, 10)" >nul 2>&1
            if not errorlevel 1 set "BASE_PY=%%~C"
        )
    )
)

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