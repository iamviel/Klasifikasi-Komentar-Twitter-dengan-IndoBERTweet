@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "PYTHON_BIN=%~dp0venv\Scripts\python.exe"
if not exist "%PYTHON_BIN%" (
  py -3.13 -I -m venv "%~dp0venv" || goto gagal
)
"%PYTHON_BIN%" -I -c "import sys; assert sys.version_info[:2] == (3,13), 'Gunakan Python 3.13'" || goto gagal
"%PYTHON_BIN%" -I -m pip install --disable-pip-version-check -r "%~dp0requirements.txt" || goto gagal
"%PYTHON_BIN%" -I -m pip check || goto gagal
"%PYTHON_BIN%" -I -m ipykernel install --sys-prefix --name indobertweet_mandiri --display-name "IndoBERTweet Mandiri" || goto gagal
echo Lingkungan siap. Pilih venv\Scripts\python.exe di VS Code.
exit /b 0

:gagal
echo Periksa Python 3.13, koneksi internet, dan pesan kesalahan di atas.
pause
exit /b 1
