$ErrorActionPreference = 'Stop'
$pythonExe = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw 'Pilih atau buat environment Python project terlebih dahulu.'
}
Push-Location -LiteralPath $PSScriptRoot
try {
    & $pythonExe -m notebook
    if ($LASTEXITCODE -ne 0) { throw 'Jupyter berhenti dengan error.' }
} finally {
    Pop-Location
}
