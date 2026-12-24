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
call :try_py py -3.12
call :try_py py -3
for /f "delims=" %%P in ('where python 2^>nul') do call :try_py "%%P"
call :try_py "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
call :try_py "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
call :try_py "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
call :try_py "C:\Python310\python.exe"
call :try_py "C:\Python311\python.exe"
call :try_py "C:\Python312\python.exe"
call :try_py "%USERPROFILE%\anaconda3\envs\mapperatorinator\python.exe"
call :try_py "%USERPROFILE%\anaconda3\python.exe"
call :try_py "%USERPROFILE%\miniconda3\python.exe"
call :try_py "C:\ProgramData\anaconda3\python.exe"
call :try_py "C:\ProgramData\miniconda3\python.exe"

if not defined BASE_PY (
    echo [ERROR] Python 3.10-3.12 not found. Please install Python 3.10/3.11/3.12 and check Add to PATH:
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
        echo [ERROR] Failed to create .venv. Please make sure Python 3.10-3.12 is installed cleanly.
        pause
        exit /b 1
    )
) else (
    echo [Step 1/4] Reusing existing .venv.
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"

echo.
echo [NetCheck] Probing PyPI ^& PyTorch connectivity (overseas/VPN stays official; auto-fallback if blocked)...
set "PIP_MIRROR_ARGS="
"%VENV_PY%" -c "exec('import os,urllib.request\ndef ok(u):\n try:\n  urllib.request.urlopen(urllib.request.Request(u,method=\x27HEAD\x27,headers={\x27User-Agent\x27:\x27Mozilla/5.0\x27}),timeout=4)\n  return True\n except Exception:\n  return False\nm=\x27\x27\nif os.environ.get(\x27PIP_INDEX_URL\x27):\n print(\x27[NET] Respecting user PIP_INDEX_URL:\x27,os.environ[\x27PIP_INDEX_URL\x27])\nelif ok(\x27https://pypi.org/simple/\x27):\n print(\x27[NET] Direct PyPI OK (using official PyPI).\x27)\nelif ok(\x27https://pypi.tuna.tsinghua.edu.cn/simple/\x27):\n m=\x27-i https://pypi.tuna.tsinghua.edu.cn/simple\x27\n print(\x27[NET] Direct PyPI unreachable -> auto-fallback to Tsinghua PyPI mirror.\x27)\nelse:\n print(\x27[WARN] Cannot reach PyPI or mirror. Check your network/proxy!\x27)\nif not ok(\x27https://download.pytorch.org/whl/cu124/\x27):\n print(\x27[WARN] Direct download.pytorch.org slow/unreachable. Enable proxy/VPN if PyTorch stalls.\x27)\nopen(\x27.venv\\\\pip_mirror.txt\x27,\x27w\x27,encoding=\x27ascii\x27).write(m)')"
if exist ".venv\pip_mirror.txt" set /p PIP_MIRROR_ARGS=<".venv\pip_mirror.txt"
"%VENV_PY%" -m pip install --upgrade pip --timeout 60 --retries 3 %PIP_MIRROR_ARGS%

echo.
echo [Step 2/4] Detecting NVIDIA GPU architecture for PyTorch CUDA ...
set "TORCH_CUDA_TAG=cu124"
"%VENV_PY%" -c "import re, shutil, subprocess; smi=shutil.which('nvidia-smi'); lines=[]; q=lambda f: [ln.strip() for ln in (subprocess.run([smi,f,'--format=csv,noheader'],capture_output=True,text=True).stdout or '').splitlines() if ln.strip() and 'not a valid' not in ln.lower() and 'failed' not in ln.lower()] if smi else []; lines=q('--query-gpu=name,compute_cap') or q('--query-gpu=name'); info='; '.join(lines) if lines else 'No NVIDIA GPU detected (defaulting to cu124)'; is_50=any(bool(re.search(r'RTX\s*50|Blackwell', ln, re.I)) or (len(ln.split(','))>=2 and bool(re.match(r'^\s*\d+(\.\d+)?\s*$', ln.split(',')[-1])) and float(ln.split(',')[-1])>=12.0) for ln in lines); tag='cu128' if is_50 else 'cu124'; open('.venv\\cuda_tag.txt','w',encoding='ascii').write(tag); print(f'[GPU] Detected: {info} -> PyTorch CUDA channel: {tag}')"
if exist ".venv\cuda_tag.txt" set /p TORCH_CUDA_TAG=<".venv\cuda_tag.txt"
if /i "%TORCH_CUDA_TAG%"=="cu128" goto :install_cu128

:install_cu124
echo [Step 2/4] Checking / Installing PyTorch + TorchVision + TorchAudio (CUDA 12.4)...
"%VENV_PY%" -c "import torch, torchvision, torchaudio; assert torch.cuda.is_available()" >nul 2>&1
if errorlevel 1 (
    "%VENV_PY%" -m pip install --timeout 60 --retries 3 torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
    if errorlevel 1 (
        echo [WARN] CUDA 12.4 wheel index failed, trying CUDA 12.1...
        "%VENV_PY%" -m pip install --timeout 60 --retries 3 torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    )
) else (
    echo [OK] CUDA PyTorch + TorchVision + TorchAudio already ready.
)
goto :step3_deps

:install_cu128
echo [Step 2/4] RTX 50-series / sm_120+ detected! Checking / Installing PyTorch (CUDA 12.8)...
"%VENV_PY%" -c "import torch, torchvision, torchaudio; assert torch.cuda.is_available(); archs=torch.cuda.get_arch_list(); assert any('sm_120' in a for a in archs)" >nul 2>&1
if errorlevel 1 (
    echo [INFO] Installing CUDA 12.8 PyTorch wheels for RTX 50-series sm_120 support...
    "%VENV_PY%" -m pip uninstall -y torch torchvision torchaudio >nul 2>&1
    "%VENV_PY%" -m pip install --timeout 60 --retries 3 torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 (
        echo [WARN] Stable cu128 wheel index failed, trying PyTorch nightly cu128...
        "%VENV_PY%" -m pip install --timeout 60 --retries 3 --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128
    )
) else (
    echo [OK] CUDA 12.8 PyTorch with sm_120 support already ready.
)

:step3_deps
echo.
echo [Step 3/4] Installing all project dependencies (locking CUDA PyTorch)...
"%VENV_PY%" -c "import importlib.metadata as m; open('.venv\\torch_lock.txt','w').write('\n'.join(f'{p}=={m.version(p)}' for p in ('torch','torchvision','torchaudio')))"
"%VENV_PY%" -m pip install --timeout 60 --retries 3 -r requirements.txt -c ".venv\torch_lock.txt" %PIP_MIRROR_ARGS%
if errorlevel 1 (
    echo [ERROR] pip install -r requirements.txt failed. Check your network/proxy and retry.
    pause
    exit /b 1
)

echo.
echo [Step 4/4] Running deep import self-check, CUDA arch check, and FFmpeg check ...
"%VENV_PY%" -c "import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'diva_v32'); import gradio, torch, torchvision, torchaudio, transformers, soundfile, librosa, PIL, wannacri, stable_whisper, nnAudio, einops, hydra, omegaconf, pandas, slider, onnxruntime, diva_mod_builder, infer_diva_full; from audio_separator.separator import Separator; print('[OK] Deep import self-check passed! Torch =', torch.__version__, 'CUDA =', torch.cuda.is_available(), 'GPU =', (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'))"
if errorlevel 1 (
    echo [ERROR] Deep package verification failed. Please check the error above.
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
echo   1. Drop DIVA_AI_weights_core.zip (and optional t0ft zip) into this folder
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
