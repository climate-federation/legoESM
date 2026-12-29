#!/bin/bash
#SBATCH --account=bb1596_gpu --partition=gpu --gpus=1 --constraint=a100_80 --nodes=1 --ntasks=1 --cpus-per-task=32 --mem=120G --time=04:00:00
#SBATCH --job-name=ob28_tripole
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
# the three arms share one GPU (starts sooner than three GPUs on one node); TWIN = the three-GPU job with the same folder: the first to start wins; STEPS, OUT from the environment
if [ -n "${TWIN:-}" ]; then t=$(squeue -h -j "$TWIN" -o %t 2>/dev/null || true); if [ "$t" = R ] || [ "$t" = CF ]; then echo "TWIN $TWIN runs, nothing to do"; exit 0; fi; scancel "$TWIN"; fi
N=/work/bb1596/b381103/diffESM/oceanbench_retrain/nemomean; export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_PREALLOCATE=false; mkdir -p "$OUT"
i=0; for a in explicit old new; do case $a in old) R=/scratch/b/b381103/wt_nemo_old;; *) R=/scratch/b/b381103/wt_nemo_new;; esac
  (cd $R; echo "ARM $a HEAD $(git -c safe.directory='*' rev-parse HEAD) dirty $(git -c safe.directory='*' status --porcelain | wc -l)"; export REPO=$R ARM=$a CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$R/src:$(printf '%s:' $R/packages/*)$R"; cd $N/run
   /work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python ../pair.py > "$OUT/$a.log" 2>&1; echo "PAIR_EXIT $a $?") & i=$((i+1)); done; wait
grep -h 'PAIR_DONE\|^TERM\|Error\|STOP' "$OUT"/*.log | cut -c1-200
