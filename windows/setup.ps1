# One-time Windows setup for this repo (Claude, 2026-12-03). From the repo root in PowerShell:
#     powershell -ExecutionPolicy Bypass -File .\windows\setup.ps1
# Creates .venv-win next to .venv-linux (the Linux one does not run on Windows) and installs the
# same package versions. Needs Python 3.13 (python.org or `winget install Python.Python.3.13`) and,
# for the GPU, an NVIDIA driver that supports CUDA 12.8.
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

if (-not (Test-Path .venv-win)) {
    py -3.13 -m venv .venv-win
    if ($LASTEXITCODE -ne 0) { throw "Python 3.13 not found: install it, then rerun this script." }
}
$py = Join-Path $repo ".venv-win\Scripts\python.exe"
& $py -m pip install --upgrade pip
# CUDA 12.8 build, the same as on Linux. CPU-only: drop the --index-url argument.
& $py -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r windows\requirements-win.txt

# Git settings for this repo on Windows (already set in .git/config; repeated here in case of a re-clone).
git config core.longpaths true    # some committed result paths are ~245 characters
git config core.fileMode false    # NTFS does not keep Unix permission bits
git config core.autocrlf false    # keep LF line endings as committed

& $py -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
Write-Host "Done. In each new PowerShell window run:  . .\windows\env.ps1"
