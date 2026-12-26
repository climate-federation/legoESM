#!/bin/bash
#SBATCH --account=glab
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 60:00
#SBATCH -o /burg/glab/users/pg2328/landbench_inv/%x_%A_%a.out
# Run from a pinned worktree root. CMD=init|mswep|ratio|clim; an array task N is year 2000+N.
#   i=$(sbatch --parsable --export=ALL,CMD=init S); m=$(sbatch --parsable -d afterok:$i --array=0-20%7 --export=ALL,CMD=mswep S)
#   r=$(sbatch --parsable -d afterok:$m --export=ALL,CMD=ratio S); sbatch -d afterok:$r --array=20-23 --export=ALL,CMD=clim S
cd "${SLURM_SUBMIT_DIR:?}"
: "${CMD:?}"
export PYTHONPATH="$(ls -d packages/*/ src | tr "\n" ":")" JAX_PLATFORMS=cpu
/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python scripts/data/landbench/forcing_precip.py "$CMD" ${SLURM_ARRAY_TASK_ID:+--year $((2000 + SLURM_ARRAY_TASK_ID))}
