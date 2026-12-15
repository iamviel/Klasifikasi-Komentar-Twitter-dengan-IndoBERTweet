@echo off
setlocal
set "PYTHON_BIN=%~dp0..\venv\Scripts\python.exe"
if not exist "%PYTHON_BIN%" (
  echo Python proyek belum tersedia. Jalankan SIAPKAN_ENV.cmd di folder utama.
  pause
  exit /b 1
)
set "HF_HUB_OFFLINE=1"
"%PYTHON_BIN%" -E -s -B "%~dp0app.py" --open %*
if errorlevel 1 (
  pause
  exit /b 1
)
