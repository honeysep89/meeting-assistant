@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0"
title Meeting Assistant - setup
echo ============================================================
echo   Meeting Assistant - one-time setup (needs internet)
echo   Downloads about 5 GB of AI models. After this it works offline.
echo ============================================================
echo.

set "PY="
for %%V in (3.12 3.13 3.11) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>nul && set "PY=py -%%V"
  )
)
if not defined PY (
  echo Python 3.11-3.13 was not found.
  echo Install Python 3.12 from https://www.python.org/downloads/windows/
  echo and tick "Add python.exe to PATH" during installation. Then run setup.bat again.
  pause
  exit /b 1
)
echo Using %PY%

if not exist .venv (
  %PY% -m venv .venv || goto :err
)
call .venv\Scripts\activate.bat || goto :err
python -m pip install --upgrade pip
pip install -r requirements.txt || goto :err

python -m meeting_assistant.setup_models --skip-llm || goto :err

where ollama >nul 2>nul
if errorlevel 1 (
  echo.
  echo Meeting minutes use Ollama, a free local AI runtime.
  choice /M "Install Ollama now with winget"
  if not errorlevel 2 (
    winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements
    set "PATH=%PATH%;%LOCALAPPDATA%\Programs\Ollama"
  )
)
where ollama >nul 2>nul
if not errorlevel 1 (
  for /f "usebackq delims=" %%M in (`python -c "from meeting_assistant.config import Settings; print(Settings.load().llm_model)"`) do set "LLM=%%M"
  echo Downloading the minutes model !LLM! ...
  ollama pull !LLM!
) else (
  echo Skipped Ollama. Install it later from https://ollama.com/download and run: ollama pull qwen3:8b
)

rem Desktop shortcut
powershell -NoProfile -Command "$s=(New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop')+'\Meeting Assistant.lnk'); $s.TargetPath='%~dp0run.bat'; $s.WorkingDirectory='%~dp0'; $s.WindowStyle=7; $s.Save()" >nul 2>nul

echo.
echo Setup complete. Start the app with run.bat or the desktop shortcut.
pause
exit /b 0

:err
echo.
echo Setup failed. Scroll up to see the error, fix it and run setup.bat again.
pause
exit /b 1
