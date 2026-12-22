@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ==================================================================
echo   Project DIVA Mega Mix+ AI Auto-Charter ^& Mod Builder
echo   Created by KuRnTa  ^|  Bilibili: https://space.bilibili.com/431800225
echo   [Setup] One-Click Environment Installer (.venv + PyTorch CUDA)
echo ==================================================================
echo.

set "BASE_PY="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.10 -c "import sys" >nul 2>&1 && set "BASE_PY=py -3.10"
)
if not defined BASE_PY (
    where python >nul 2>&1
    if %errorlevel%==0 set "BASE_PY=python"
)
if not defined BASE_PY (
    echo [ERROR] Python 3.10 not found! Please install Python 3.10 (check Add to PATH):
    echo         https://www.python.org/downloads/release/python-31011/
    pause
    exit /b 1
)
echo [OK] Found Python: %BASE_PY%

if not exist ".venv\Scripts\python.exe" (
    echo [Step 1/4] Creating virtual environment .venv ...
    %BASE_PY% -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv. Please make sure Python 3.10 is installed.
        pause
        exit /b 1
    )
) else (
    echo [Step 1/4] Reusing existing .venv.
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
"%VENV_PY%" -m pip install --upgrade pip

echo.
echo [Step 2/4] Installing PyTorch CUDA 12.4 (skipped if already installed)...
"%VENV_PY%" -c "import torch; assert torch.cuda.is_available()" >nul 2>&1
if errorlevel 1 (
    "%VENV_PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
    if errorlevel 1 (
        echo [WARN] CUDA 12.4 wheel failed, falling back to default PyPI...
        "%VENV_PY%" -m pip install torch torchaudio
    )
) else (
    echo [OK] CUDA PyTorch is ready.
)

echo.
echo [Step 3/4] Installing requirements.txt ...
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] pip install -r requirements.txt failed. Check network/proxy and retry.
    pause
    exit /b 1
)

echo.
echo [Step 4/4] Checking Mapperatorinator (osuT5) ...
if not exist "osuT5\__init__.py" if not exist "Mapperatorinator\osuT5" (
    where git >nul 2>&1
    if %errorlevel%==0 (
        git clone --depth 1 https://github.com/OliBomby/Mapperatorinator.git Mapperatorinator
    ) else (
        powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://github.com/OliBomby/Mapperatorinator/archive/refs/heads/main.zip' -OutFile 'mapper_tmp.zip'; Expand-Archive -Path 'mapper_tmp.zip' -DestinationPath '.' -Force; Move-Item 'Mapperatorinator-main' 'Mapperatorinator' -Force; Remove-Item 'mapper_tmp.zip' -Force"
    )
) else (
    echo [OK] Built-in osuT5 package is ready.
)

echo.
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [TIP] ffmpeg not found in PATH. Install via PowerShell:
    echo       winget install Gyan.FFmpeg
) else (
    echo [OK] FFmpeg is ready.
)

echo.
echo ==================================================================
echo   Setup Complete!
echo   Drop DIVA_AI_weights_core.zip into this folder, then run 2_启动工作台.bat
echo ==================================================================
pause
