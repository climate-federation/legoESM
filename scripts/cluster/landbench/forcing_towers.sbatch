#!/bin/bash
#SBATCH --account=glab
#SBATCH -p short
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 60:00
#SBATCH -o /burg/glab/users/pg2328/landbench_inv/%x_%A_%a.out
# Run from a pinned worktree root, after forcing_precip. CMD=era5 (--array=0-6) | rain | init | fill (--array=0-7);
# fill needs the three others. docs/landbench/tower_sites.csv is committed (CMD=sites rebuilds it).
cd "${SLURM_SUBMIT_DIR:?}"
: "${CMD:?}"
export PYTHONPATH="$(ls -d packages/*/ src | tr "\n" ":")" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python scripts/data/landbench/forcing_towers.py "$CMD" ${SLURM_ARRAY_TASK_ID:+--part $SLURM_ARRAY_TASK_ID}
