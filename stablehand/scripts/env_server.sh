# Source this. Do not bash it.
#   source /path/to/stablehand/scripts/env_server.sh
#
# REPO is inferred from this file's location so it works wherever the
# repo was cloned. DATA stays on the shared dataset disk.

_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO="$(cd "$_SH_DIR/.." && pwd)"
export PROJECT="$(cd "$REPO/.." && pwd)"
export DATA="${DATA:-/data/vla/datasets}"
export THIRD="${THIRD:-$PROJECT/third_party}"

export SH_MANO=$DATA/mano
export SH_WEIGHTS=$DATA/stablehand_weights
export SH_HOT3D=$DATA/hot3d
export SH_ARCTIC=$DATA/arctic
export SH_CACHE=$DATA/stablehand_cache
export SH_OUT=$DATA/stablehand_outputs

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

mkdir -p "$SH_MANO" "$SH_WEIGHTS" "$SH_HOT3D" "$SH_ARCTIC" \
         "$SH_CACHE/hot3d" "$SH_CACHE/arctic" \
         "$SH_OUT" "$THIRD"

echo "PROJECT=$PROJECT"
echo "REPO=$REPO"
echo "DATA=$DATA"
echo "THIRD=$THIRD"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
unset _SH_DIR
