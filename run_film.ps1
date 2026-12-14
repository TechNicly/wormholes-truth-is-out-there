# One command: set up, then render "Wormholes: The Truth Is Out There" (1080p, synced to the song).
# Usage: .\run_film.ps1                    (finds *Sonderling*.mp3 here or in Downloads/Desktop/Music)
#        .\run_film.ps1 -Song "C:\path\to\song.mp3"
#        .\run_film.ps1 -Live                (re-ray-traces every wormhole frame: about 10 s per frame, hours)
param([string]$Song = "", [switch]$Live)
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
Write-Host "Checking Python packages..."
& $py -m pip install -q --disable-pip-version-check --upgrade pip
& $py -m pip install -q --disable-pip-version-check -r requirements.txt
& $py -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing PyTorch with CUDA 12.8 (needed for RTX 50-series)..."
    & $py -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu128
}
if (-not $Song) {
    $f = Get-ChildItem $PSScriptRoot, "$env:USERPROFILE\Downloads", "$env:USERPROFILE\Desktop", "$env:USERPROFILE\Music" -Recurse -Depth 3 -Filter "*onderling*.mp3" -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($f) { $Song = $f.FullName }
}
if (-not $Song -or -not (Test-Path $Song)) { Write-Host "Song not found. Run: .\run_film.ps1 -Song 'C:\path\to\song.mp3'"; exit 1 }
$extraArgs = @(); if ($Live) { $extraArgs = @("--live") }
& $py film.py --song "$Song" --out wormholes_film.mp4 @extraArgs
$f = Get-ChildItem .\wormholes_film*.mp4 -ErrorAction SilentlyContinue | Where-Object { $_.Name -notlike "*.tmp.mp4" } | Sort-Object LastWriteTime -Descending | Select-Object -First 1
if ($f) { Start-Process $f.FullName }
