# Source this on the L40S box. Do not execute.
#   source /home/qian/chenyuwen/stablehand/scripts/env_server.sh
#
# PROJECT = git repo root (this fyuwor checkout)
# DATA    = shared dataset disk

export PROJECT=/home/qian/chenyuwen
export REPO=/home/qian/chenyuwen/stablehand
export DATA=/data/vla/datasets
export THIRD=/home/qian/chenyuwen/third_party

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
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
