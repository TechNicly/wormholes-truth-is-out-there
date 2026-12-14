# One command: setup, render the full video on the GPU, open it, then the interactive diagram.
# With arguments, they go straight to main.py (e.g. .\run.ps1 --render out.mp4 --cam 1920x1440).
Set-Location $PSScriptRoot
if (-not (Test-Path .\.venv\Scripts\python.exe)) {
    $made = $false
    foreach ($v in "3.12", "3.13", "3.11") {
        if (-not $made -and (Get-Command py -ErrorAction SilentlyContinue)) {
            py "-$v" -m venv .venv 2>$null; if ($LASTEXITCODE -eq 0) { $made = $true }
        }
    }
    if (-not $made) { python -m venv .venv }
}
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt
& $py -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing PyTorch with CUDA 12.8 (needed for RTX 50-series)..."
    & $py -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
}
if ($args.Count -gt 0) { & $py main.py @args; exit }
& $py main.py --render wormhole_full.mp4
if (Test-Path .\wormhole_full.mp4) { Start-Process .\wormhole_full.mp4 }
& $py main.py
