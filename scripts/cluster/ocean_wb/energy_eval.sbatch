#!/bin/bash
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --constraint=a100_80
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/b/b381103/oceanwb/logs/%x_%j.out
set -euo pipefail
REPO=/scratch/b/b381103/oceanwb/wt_energy
cd "$REPO"
test "$(git status --porcelain | wc -l)" -eq 0
echo "SHA=$(git rev-parse HEAD) dirty=0"
: "${ENERGY_RUN_ROOT:?Set the immutable training chain run output directory}"
: "${ENERGY_EXPECTED_SHA:?Pin the exact reviewed source commit}"
test "$(git rev-parse HEAD)" = "$ENERGY_EXPECTED_SHA"
case "${1:-}" in before|final|ema) ARM=$1;; *) exit 2;; esac
export PYTHONPATH="$(ls -d "$REPO"/packages/*/ | tr '\n' ':')$REPO"
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OWB_WALL_TIMING=1
W=/work/bb1596/b309178/diffESM/ocean_wb
OUT=$ENERGY_RUN_ROOT/$ARM
test ! -e "$OUT"
mkdir -p "$OUT"
EXTRA=()
if test "$ARM" != before; then EXTRA+=(--energy-before-dir "$ENERGY_RUN_ROOT/before"); fi
nvidia-smi --query-gpu=name,memory.total --format=csv
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python -u scripts/run/train_ocean_wb_physics.py \
  --store "$W/oras5_l75_cons" --clim-dir "$W/climatology_cons" \
  --era5-store "$W/era5_daily" --out "$OUT" --forcing bulk --dz-file "$OUT/dz.txt" \
  --days 6 --n-samples 32 --epochs 0 --stat-epochs 0 --first-year 2018 --last-year 2022 \
  --seed 0 --lr 0.01 --warmup 10 --ema-decay 0.99 --dt 1800 --gate-grad-samples 0 \
  --stat-members 4 --stat-spinup-days 0 --stat-window-days 10 --stat-ic-noise-K 0.001 \
  --tbptt-days 0 --energy-eval-manifest scripts/cluster/ocean_wb/energy_eval_manifest.json \
  --energy-eval-arm "$ARM" --energy-training-dir "$ENERGY_RUN_ROOT/train" "${EXTRA[@]}"
echo "ENERGY_EVAL_SCRIPT_COMPLETE arm=$ARM"
