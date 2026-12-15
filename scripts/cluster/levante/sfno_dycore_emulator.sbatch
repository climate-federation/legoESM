#!/bin/bash
# SFNO dycore emulator: remap cube samples to a Gaussian grid, or train.
#   sbatch --array=0-$((N_SHARDS-1)) --export=ALL,TASK=remap,SAMPLES=..,OUT=..,NMAX=..,DEALIAS=..,N_SHARDS=.. \
#       scripts/cluster/levante/sfno_dycore_emulator.sbatch
#   sbatch --export=ALL,TASK=train,DATA=..,EXTRA=..,OUT=..,EMBED=..,BLOCKS=..,SPECTRAL=..,EPOCHS=..,BATCH=..,WARMUP=..,SEED=..,PRECISION=..,SH_GEMM=..,CHECKPOINT_EVERY_STEPS=.. \
#       scripts/cluster/levante/sfno_dycore_emulator.sbatch        (RESUME=1 to continue)
#   EXTRA: space-separated further sample directories, empty for none.
# Every setting is required (no defaults).
#SBATCH --job-name=sfno_dycore_emu
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/b/b381103/duo_era5_pairs/%x-%A_%a.out
set -euo pipefail
WT=${WT:-$SLURM_SUBMIT_DIR}
cd "$WT"
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
export PYTHONPATH="$WT/src:$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "sha $(git -c safe.directory='*' rev-parse --short HEAD) dirty $(git -c safe.directory='*' status --porcelain | wc -l)"
case "$TASK" in
  remap)
    $PY scripts/data/remap_fv3_duo_pairs_to_gaussian.py --samples "$SAMPLES" --out-dir "$OUT" \
        --n-max "$NMAX" --dealiasing "$DEALIAS" \
        --shard "$SLURM_ARRAY_TASK_ID" --n-shards "$N_SHARDS" ;;
  train)
    # 1 = the Legendre sums as matrix products (same sums, regrouped): the
    # default path's (n_lat, n_sh, width) intermediate does not fit at 0.47 deg.
    export LEGOESM_SH_GEMM="$SH_GEMM"
    echo "LEGOESM_SH_GEMM=$LEGOESM_SH_GEMM"
    $PY scripts/run/train_sfno_dycore_emulator.py --data "$DATA" --out-dir "$OUT" \
        --extra-data ${EXTRA?set EXTRA (empty = no further directories)} \
        --embed-dim "$EMBED" --n-blocks "$BLOCKS" --spectral-weights "$SPECTRAL" \
        --epochs "$EPOCHS" --batch-size "$BATCH" --warmup-steps "$WARMUP" --seed "$SEED" \
        --precision "$PRECISION" \
        --checkpoint-every-steps "${CHECKPOINT_EVERY_STEPS?set CHECKPOINT_EVERY_STEPS (0 = epochs only)}" \
        ${RESUME:+--resume} ;;
  *) echo "TASK must be remap or train" >&2; exit 2 ;;
esac
