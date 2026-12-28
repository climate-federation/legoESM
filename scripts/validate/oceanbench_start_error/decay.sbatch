#!/bin/bash
#SBATCH --account=bb1596
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --job-name=ob28_decay
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
# usage: sbatch persist.sbatch            nothing changes, CPU
#        sbatch --account=bb1596_gpu --partition=gpu --gpus=1 --cpus-per-task=32 --mem=240G --constraint=a100_80 --time=01:30:00 persist.sbatch model <training folder> [stride: every n-th date, with the energy score per variable]
set -euo pipefail
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="*"
B=/work/bb1596/b381103/diffESM/oceanbench_retrain; export REPO=/scratch/b/b381103/wt_obheat
cd "$REPO"; test "$(git status --porcelain | wc -l)" -eq 0; test "$(git rev-parse HEAD)" = f6776a66210b865ef7691fc769f11bc1e805fc6c
export PYTHONPATH="$(ls -d "$REPO"/packages/*/ | tr '\n' ':')$REPO/src:$REPO" PYTHONDONTWRITEBYTECODE=1 JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export MODE=${1:-persist} TR=${2:-$B/f6776a6621/train} STRIDE=${3:-1}
if test "$MODE" = persist; then export JAX_PLATFORMS=cpu; ARM=(--energy-eval-arm final --energy-before-dir "$B/f6776a6621/before"); TR=$B/f6776a6621/oldparams/train; OUT=$B/persist27/decay
else export JAX_PLATFORMS=cuda; ARM=(--energy-eval-arm final --energy-before-dir "$B/f6776a6621/before"); OUT=$B/persist27/model_$(basename "$(dirname "$TR")")$(test "$STRIDE" = 1 || echo "_s$STRIDE"); fi
test ! -e "$OUT"; mkdir -p "$OUT"; cp "$B/persist27/decay.py" "$OUT/"   # the version that ran
W=/work/bb1596/b309178/diffESM/ocean_wb
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python -u "$OUT/decay.py" \
  --store "$W/oras5_l75_cons" --clim-dir "$W/climatology_cons" \
  --era5-store "$W/era5_daily" --out "$OUT" --forcing bulk --dz-file "$OUT/dz.txt" \
  --days 6 --n-samples 32 --epochs 0 --stat-epochs 0 --first-year 2018 --last-year 2022 \
  --seed 0 --lr 0.01 --warmup 10 --ema-decay 0.99 --dt 1800 --gate-grad-samples 0 \
  --stat-members 4 --stat-spinup-days 0 --stat-window-days 10 --stat-ic-noise-K 0.001 \
  --tbptt-days 0 --energy-eval-manifest scripts/cluster/ocean_wb/energy_eval_manifest.json \
  --energy-training-dir "$TR" "${ARM[@]}"
