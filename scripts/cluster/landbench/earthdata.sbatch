#!/bin/bash
#SBATCH --account=glab
#SBATCH -p glab1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 72:00:00
#SBATCH -o /burg/glab/users/pg2328/landbench_inv/earthdata_%x_%A_%a.out
# Run from a pinned worktree root. Earthdata login comes from ~/.netrc only (never put it here).
# SRC=modis_cmg, CMD=run|parity, EXTRA="--product MOD11C1 [--store S]". A run covers ONE year: YEAR=Y, or an
# array task N = year 2000+N. No full-period default: run the first year alone and report its bytes before the rest.
#   sbatch --export=ALL,SRC=modis_cmg,CMD=run,YEAR=2003,EXTRA="--product MOD10C1" scripts/cluster/landbench/earthdata.sbatch
#   sbatch --array=1-23%4 --export=ALL,SRC=modis_cmg,CMD=run,EXTRA="--product MOD10C1" ...   (after the size gate)
cd "${SLURM_SUBMIT_DIR:?}"
: "${SRC:?}" "${CMD:?}"
if [ "$CMD" = run ]; then
  [ -n "$SLURM_ARRAY_TASK_ID" ] && YEAR=$((2000 + SLURM_ARRAY_TASK_ID))
  : "${YEAR:?run needs YEAR=Y or an array task (one year per job)}"
  EXTRA="--year $YEAR $EXTRA"
fi
export PYTHONPATH="$(ls -d packages/*/ src | tr "\n" ":")scripts/data/landbench/download"
/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python "scripts/data/landbench/download/$SRC.py" "$CMD" $EXTRA
