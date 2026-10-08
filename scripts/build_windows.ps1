param(
    [string]$Python = ".\.venv\Scripts\python.exe",
    [switch]$SkipDependencyInstall
)

$ErrorActionPreference = "Stop"
$ProjectDir = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectDir
if (-not $SkipDependencyInstall) {
    & $Python -m pip install -r requirements-windows.txt
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency installation failed with exit code $LASTEXITCODE"
    }
}
$PythonRoot = (& $Python -c "import sys; print(sys.base_prefix)").Trim()
$TclRoot = Join-Path $PythonRoot "tcl"
$CstTclRoot = "D:\cst2025\Opera\code\bin\tcl"
if (Test-Path (Join-Path $CstTclRoot "tcl8.6\init.tcl")) {
    # The bundled Codex Python can contain a Tcl data tree that imports but
    # cannot initialize. CST 2025 ships a matching, verified Tcl/Tk 8.6 tree.
    $TclRoot = $CstTclRoot
}
$env:TCL_LIBRARY = Join-Path $TclRoot "tcl8.6"
$env:TK_LIBRARY = Join-Path $TclRoot "tk8.6"
$AppVersion = (& $Python -c "from windows_cst_runner.workflow import APP_VERSION; print(APP_VERSION)").Trim()
& $Python -m PyInstaller --noconfirm --clean --onefile --windowed --name "MFSNN-CST-Desktop-v$AppVersion" `
    --add-data "configs;configs" `
    --add-data "windows_cst_runner\cst_worker.py;windows_cst_runner" `
    --add-data "$TclRoot\tcl8.6;_tcl_data" `
    --add-data "$TclRoot\tk8.6;_tk_data" `
    --add-binary "$PythonRoot\DLLs\_tkinter.pyd;." `
    --add-binary "$PythonRoot\DLLs\tcl86t.dll;." `
    --add-binary "$PythonRoot\DLLs\tk86t.dll;." `
    --hidden-import tkinter `
    --hidden-import tkinter.ttk `
    --hidden-import tkinter.filedialog `
    --hidden-import tkinter.messagebox `
    --exclude-module torch `
    --runtime-hook "scripts\pyinstaller_tk_runtime.py" `
    --collect-all matplotlib windows_gui.py
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE"
}
Write-Host "Built: $ProjectDir\dist\MFSNN-CST-Desktop-v$AppVersion.exe"
