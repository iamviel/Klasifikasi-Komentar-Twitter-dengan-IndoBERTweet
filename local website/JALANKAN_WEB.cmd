@echo off
setlocal
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHON_BIN=%~dp0..\venv\Scripts\python.exe"
if not exist "%PYTHON_BIN%" (
  echo Interpreter proyek tidak ditemukan. Lihat README.md untuk menjalankan manual.
  pause
  exit /b 1
)
"%PYTHON_BIN%" -B "%~dp0app.py" --open %*
if errorlevel 1 pause
