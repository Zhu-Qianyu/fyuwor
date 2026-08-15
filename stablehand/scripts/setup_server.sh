#!/usr/bin/env bash
# Create the `stablehand` conda env and install this package.
# Does not install NVIDIA drivers, CUDA toolkit, or conda itself.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not on PATH. Activate your existing conda, then re-run."
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found. GPU runtime is not visible in this shell."
  exit 1
fi
nvidia-smi -L || true

echo "=== disk / license wall ==="
python scripts/check_disk.py || true

echo "=== conda env 'stablehand' ==="
if conda env list | awk '{print $1}' | grep -qx stablehand; then
  echo "env already exists, skip create"
else
  conda env create -f envs/environment.yml
fi

conda run -n stablehand pip install -e .
conda run -n stablehand python -c "import stablehand,torch; print('stablehand', stablehand.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "Next: source /home/qian/chenyuwen/stablehand/scripts/env_server.sh"
echo "      conda activate stablehand"
echo "Then: pytest -q && python scripts/run_dummy_pipeline.py --device cuda --work \$SH_OUT/dummy"
