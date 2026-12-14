#!/bin/bash
#SBATCH --account=glab
#SBATCH -p glab1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 72:00:00
#SBATCH -o /burg/glab/users/pg2328/landbench_inv/earthdata_%x_%A_%a.out
# Run from a pinned worktree root. Earthdata login comes from ~/.netrc only (never put it here).
# SRC=modis_cmg, CMD=run|parity, EXTRA="--product MOD11C1 [--store S] [--start D --end D]".
#   sbatch --export=ALL,SRC=modis_cmg,CMD=run,EXTRA="--product MOD10C1 --start 2003-07-01 --end 2003-07-31" scripts/cluster/landbench/earthdata.sbatch
#   sbatch --array=0-23%4 --export=ALL,SRC=modis_cmg,CMD=run,EXTRA="--product MOD10C1" ...   (task N = year 2000+N)
cd "${SLURM_SUBMIT_DIR:?}"
: "${SRC:?}" "${CMD:?}"
if [ "$CMD" = run ] && [ -n "$SLURM_ARRAY_TASK_ID" ]; then EXTRA="--year $((2000 + SLURM_ARRAY_TASK_ID)) $EXTRA"; fi
export PYTHONPATH="$(ls -d packages/*/ src | tr "\n" ":")scripts/data/landbench/download"
/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python "scripts/data/landbench/download/$SRC.py" "$CMD" $EXTRA
