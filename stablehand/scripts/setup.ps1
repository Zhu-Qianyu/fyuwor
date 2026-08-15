# Run from the stablehand/ folder in Anaconda PowerShell Prompt.
#   cd D:\projects\lunwenppt\<this-repo>\stablehand
#   powershell -ExecutionPolicy Bypass -File .\scripts\setup.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

Write-Host "=== disk / license wall ==="
python .\scripts\check_disk.py

Write-Host "=== creating conda env 'stablehand' (this downloads PyTorch CUDA, several GB) ==="
conda env create -f .\envs\environment.yml
if ($LASTEXITCODE -ne 0) {
  Write-Host "env may already exist; continuing with conda activate"
}

Write-Host "=== activate and install this package editable ==="
conda run -n stablehand pip install -e .
conda run -n stablehand python -c "import stablehand,torch; print('stablehand', stablehand.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"

Write-Host "Done. Next: conda activate stablehand"
Write-Host "Then read README.md section 0 and 4 before downloading any dataset."
