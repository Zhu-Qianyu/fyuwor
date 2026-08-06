#!/usr/bin/env bash
# Run the fyuwor fusion (full-additions hands + Scheme C camera) with defaults.
set -eo pipefail
FY="$(cd "$(dirname "$0")/.." && pwd)"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
set +u
conda activate hawor
set -u

python "$FY/run_fyuwor.py" "$@"
