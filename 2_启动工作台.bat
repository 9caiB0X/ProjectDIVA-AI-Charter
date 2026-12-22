@echo off
chcp 65001 >nul
cd /d "%~dp0"

set HF_HUB_DISABLE_XET=1

if defined DIVA_PYTHON (
    set "PY_EXE=%DIVA_PYTHON%"
) else if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
) else (
    set "PY_EXE=python"
)

echo ==================================================================
echo   Project DIVA Mega Mix+ AI Auto-Charter ^& Mod Builder
echo   Created by KuRnTa  ^|  Bilibili: https://space.bilibili.com/431800225
echo   Free ^& Open-Source (免费开源工具，严禁付费倒卖)
echo   Python: %PY_EXE%
echo ==================================================================
"%PY_EXE%" diva_pipeline_ui.py
pause
