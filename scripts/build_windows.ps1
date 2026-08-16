param(
    [string]$Python = ".\.venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectDir
& $Python -m pip install -r requirements-windows.txt
& $Python -m PyInstaller --noconfirm --clean --onefile --windowed --name MFSNN-CST-Desktop `
    --add-data "configs;configs" `
    --add-data "windows_cst_runner\cst_worker.py;windows_cst_runner" `
    --collect-all matplotlib windows_gui.py
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE"
}
Write-Host "Built: $ProjectDir\dist\MFSNN-CST-Desktop.exe"
