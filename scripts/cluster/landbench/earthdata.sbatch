#!/bin/bash
#SBATCH --account=glab
#SBATCH -p glab1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 72:00:00
#SBATCH -o /burg/glab/users/pg2328/landbench_inv/earthdata_%x_%A_%a.out
# Run from a pinned worktree root. Earthdata login comes from ~/.netrc only (never put it here).
# SRC=modis_cmg, CMD=run|parity, EXTRA="--product P [--store S]". A run covers ONE year: YEAR=Y, or an array
# task N = year 2000+N. There is no full-period default. Per product, years run from its collection start
# (MOD10C1, MOD11C1, MCD43C3: 2000; MYD10C1, MYD11C1: 2002) through 2023, each year exactly once:
#   1. first year alone:  sbatch --export=ALL,SRC=modis_cmg,CMD=run,YEAR=2000,EXTRA="--product MOD10C1" scripts/cluster/landbench/earthdata.sbatch
#   2. report that year's store bytes and check the quota (all streams + raw temp at the array concurrency); stop
#      here until the size is approved.
#   3. remaining years:   sbatch --array=1-23%4 --export=ALL,SRC=modis_cmg,CMD=run,EXTRA="--product MOD10C1" ...
#      (MYD*: YEAR=2002 first, then --array=3-23%4)
cd "${SLURM_SUBMIT_DIR:?}"
: "${SRC:?}" "${CMD:?}"
if [ "$CMD" = run ]; then
  [ -n "$SLURM_ARRAY_TASK_ID" ] && YEAR=$((2000 + SLURM_ARRAY_TASK_ID))
  : "${YEAR:?run needs YEAR=Y or an array task (one year per job)}"
  EXTRA="--year $YEAR $EXTRA"
fi
export PYTHONPATH="$(ls -d packages/*/ src | tr "\n" ":")scripts/data/landbench/download"
/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python "scripts/data/landbench/download/$SRC.py" "$CMD" $EXTRA
