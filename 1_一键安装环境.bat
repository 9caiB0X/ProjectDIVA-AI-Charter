@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
cd /d "%~dp0"

echo ==================================================================
echo   Project DIVA Mega Mix+ AI Auto-Charter ^& Mod Builder
echo   Created by KuRnTa  ^|  Bilibili: https://space.bilibili.com/431800225
echo   [1/1] 一键自动安装运行环境 (.venv + PyTorch CUDA + 依赖 + osuT5)
echo ==================================================================
echo.

REM 1. 检测 Python 3.10+
set "BASE_PY="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.10 -c "import sys" >nul 2>&1 && set "BASE_PY=py -3.10"
)
if not defined BASE_PY (
    where python >nul 2>&1
    if %errorlevel%==0 (
        set "BASE_PY=python"
    )
)
if not defined BASE_PY (
    echo [错误] 未检测到 Python！请先安装 Python 3.10（安装时务必勾选 Add Python to PATH）：
    echo        https://www.python.org/downloads/release/python-31011/
    pause
    exit /b 1
)
echo [OK] 检测到 Python: %BASE_PY%

REM 2. 创建独立虚拟环境 .venv（不污染系统 Python）
if not exist ".venv\Scripts\python.exe" (
    echo [步骤 1/4] 正在创建独立虚拟环境 .venv ...
    %BASE_PY% -m venv .venv
    if errorlevel 1 (
        echo [错误] 创建 .venv 失败，请确认安装的是 Python 3.10。
        pause
        exit /b 1
    )
) else (
    echo [步骤 1/4] 已存在 .venv，直接复用。
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
"%VENV_PY%" -m pip install --upgrade pip

REM 3. 安装 PyTorch (CUDA 12.4)
echo.
echo [步骤 2/4] 正在安装 PyTorch CUDA（若已安装会自动跳过，首次约 2.5GB，请耐心等待）...
"%VENV_PY%" -c "import torch; assert torch.cuda.is_available()" >nul 2>&1
if errorlevel 1 (
    "%VENV_PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
    if errorlevel 1 (
        echo [警告] CUDA 12.4 源安装失败，尝试默认 PyPI 源...
        "%VENV_PY%" -m pip install torch torchaudio
    )
) else (
    echo [OK] 虚拟环境中已具备可用的 CUDA PyTorch。
)

REM 4. 安装项目依赖
echo.
echo [步骤 3/4] 正在安装界面、人声分离、Mod 打包与歌词对齐依赖 ...
"%VENV_PY%" -m pip install -r requirements.txt
if errorlevel 1 (
    echo [错误] requirements.txt 安装失败，请检查网络或代理后重试。
    pause
    exit /b 1
)

REM 5. 自动获取 Mapperatorinator (osuT5 模型骨架代码)
echo.
echo [步骤 4/4] 正在检查 Mapperatorinator (osuT5) 依赖目录 ...
if not exist "Mapperatorinator\osuT5" (
    where git >nul 2>&1
    if %errorlevel%==0 (
        echo   使用 git clone 拉取 Mapperatorinator ...
        git clone --depth 1 https://github.com/OliBomby/Mapperatorinator.git Mapperatorinator
    ) else (
        echo   未检测到 git，改用 PowerShell 直接下载 Mapperatorinator ZIP ...
        powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://github.com/OliBomby/Mapperatorinator/archive/refs/heads/main.zip' -OutFile 'mapper_tmp.zip'; Expand-Archive -Path 'mapper_tmp.zip' -DestinationPath '.' -Force; Move-Item 'Mapperatorinator-main' 'Mapperatorinator' -Force; Remove-Item 'mapper_tmp.zip' -Force"
    )
) else (
    echo [OK] Mapperatorinator\osuT5 已就绪。
)

REM 6. 检查 FFmpeg
echo.
where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo [提示] 未在系统 PATH 中检测到 ffmpeg！
    echo        可以在 PowerShell 中运行以下命令一键安装 FFmpeg，安装完重开终端即可：
    echo        winget install Gyan.FFmpeg
) else (
    echo [OK] FFmpeg 已就绪。
)

echo.
echo ==================================================================
echo   安装完成！
echo   请确认已从 Releases 下载 DIVA_AI_weights_core.zip 放进本文件夹
echo  （直接放压缩包或随意解压都行，程序会自动识别！）
echo   然后双击「2_启动工作台.bat」即可开始自动制谱与打包 Mod！
echo ==================================================================
pause
