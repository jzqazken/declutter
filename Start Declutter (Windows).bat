@echo off
rem Double-click to start Declutter (Windows). First run sets everything up, which takes a few minutes.
cd /d "%~dp0"
where python >nul 2>nul || (
  echo Python is not installed. Download it from https://www.python.org/downloads/ and double-click this file again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo First run: installing what Declutter needs. This takes a few minutes and downloads a few GB.
  python -m venv .venv || (pause & exit /b 1)
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt || (rmdir /s /q .venv & pause & exit /b 1)
)
.venv\Scripts\python app.py
pause
