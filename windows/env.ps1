# Per-session environment for this repo on Windows (Claude, 2026-12-03). Dot-source it from the
# repo root, in every new PowerShell window:
#     . .\windows\env.ps1
# Paths are derived from the drive the repo is on, so they work whatever letter Windows gives the
# "New Volume" partition. The folders are the same ones the Linux setup uses:
#     <drive>\twotower                      this repo
#     <drive>\CAD-SEL-Dataset               the dataset          (CADSEL_DATA_ROOT)
#     <drive>\CADSEL_results\us_weights     ultrasound encoders  (CADSEL_US_WEIGHTS)
#     <drive>\CADSEL_results\gutcore        GutCore code+weights (CADSEL_GUTCORE_SRC / _WEIGHTS)
$repo = Split-Path -Parent $PSScriptRoot
$drive = Split-Path -Qualifier $repo

$env:CADSEL_DATA_ROOT       = Join-Path $drive "CAD-SEL-Dataset"
$env:CADSEL_US_WEIGHTS      = Join-Path $drive "CADSEL_results\us_weights"
$env:CADSEL_GUTCORE_SRC     = Join-Path $drive "CADSEL_results\gutcore\GutCore-src\src"
$env:CADSEL_GUTCORE_WEIGHTS = Join-Path $drive "CADSEL_results\gutcore\GutCore-ViT-L.pth"
$env:PYTHONPATH             = $repo
$env:PYTHONUTF8             = "1"     # the scripts read and write UTF-8 text

# HF_TOKEN from the repo's .env, for this PowerShell session only (DINOv3 is a gated download).
# Nothing else in .env is loaded.
$envFile = Join-Path $repo ".env"
if (Test-Path $envFile) {
    foreach ($line in Get-Content $envFile) {
        $key, $value = $line -split "=", 2
        if ($key.Trim() -eq "HF_TOKEN" -and $value) { $env:HF_TOKEN = $value.Trim() }
    }
}

foreach ($p in $env:CADSEL_DATA_ROOT, $env:CADSEL_US_WEIGHTS, $env:CADSEL_GUTCORE_WEIGHTS) {
    if (-not (Test-Path $p)) { Write-Warning "missing: $p" }
}
$activate = Join-Path $repo ".venv-win\Scripts\Activate.ps1"
if (Test-Path $activate) { . $activate } else { Write-Warning "no .venv-win yet: run windows\setup.ps1 first" }
Set-Location $repo
Write-Host "CAD-SEL env ready on $drive (repo $repo)"
