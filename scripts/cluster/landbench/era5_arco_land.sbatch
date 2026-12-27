#!/bin/bash
#SBATCH --account=glab
#SBATCH -p glab1
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 72:00:00
#SBATCH -o /burg/glab/users/pg2328/landbench_inv/era5_arco_land_%x_%A_%a.out
# Run from the worktree root. CMD=init|fill|audit, STORE=path, EXTRA="--start .. --end .." (default full 2000-2023).
#   sbatch --export=ALL,CMD=init,STORE=$S scripts/cluster/landbench/era5_arco_land.sbatch
#   sbatch --array=0-23%8 --dependency=afterok:<init> --export=ALL,CMD=fill,STORE=$S ...   (task N = year 2000+N)
cd "${SLURM_SUBMIT_DIR:?}"
: "${CMD:?}" "${STORE:?}"
if [ "$CMD" = fill ] && [ -n "$SLURM_ARRAY_TASK_ID" ]; then EXTRA="--year $((2000 + SLURM_ARRAY_TASK_ID)) $EXTRA"; fi
export PYTHONPATH="$(ls -d packages/*/ src | tr "\n" ":")"
/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python scripts/data/landbench/download/era5_arco_land.py "$CMD" --store "$STORE" --threads 16 $EXTRA
