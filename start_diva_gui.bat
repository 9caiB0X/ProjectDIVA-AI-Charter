@echo off
cd /d "%~dp0"

set "HF_HUB_DISABLE_XET=1"
set "PY_EXE="

if defined DIVA_PYTHON (
    set "PY_EXE=%DIVA_PYTHON%"
)
if not defined PY_EXE if exist "%~dp0.venv\Scripts\python.exe" (
    set "PY_EXE=%~dp0.venv\Scripts\python.exe"
)
if not defined PY_EXE if exist "%USERPROFILE%\anaconda3\envs\diva-ai\python.exe" (
    set "PY_EXE=%USERPROFILE%\anaconda3\envs\diva-ai\python.exe"
)
if not defined PY_EXE if exist "%USERPROFILE%\anaconda3\envs\mug-diffusion\python.exe" (
    set "PY_EXE=%USERPROFILE%\anaconda3\envs\mug-diffusion\python.exe"
)
if not defined PY_EXE (
    set "PY_EXE=python"
)

echo ==================================================================
echo   Project DIVA Mega Mix+ AI Auto-Charter ^& Mod Builder
echo   Created by KuRnTa  ^|  Bilibili: https://space.bilibili.com/431800225
echo   GitHub: https://github.com/9caiB0X/ProjectDIVA-AI-Charter
echo   Python: %PY_EXE%
echo ==================================================================
if "%~1"=="--dry-run" exit /b 0
"%PY_EXE%" diva_pipeline_ui.py
pause
