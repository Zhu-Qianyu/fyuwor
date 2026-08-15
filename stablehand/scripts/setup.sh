#!/usr/bin/env bash
# Run from the stablehand/ folder.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/check_disk.py
conda env create -f envs/environment.yml || true
conda run -n stablehand pip install -e .
conda run -n stablehand python -c "import stablehand,torch; print('stablehand', stablehand.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "Done. conda activate stablehand"
