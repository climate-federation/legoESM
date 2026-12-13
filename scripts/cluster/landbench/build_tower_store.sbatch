#!/bin/bash
#SBATCH --account=glab
#SBATCH -p glab1
#SBATCH -c 2
#SBATCH --mem=48G
#SBATCH -t 24:00:00
#SBATCH -o /burg/glab/users/pg2328/landbench_inv/build_tower_store_%j.out
# Run from the repo (worktree) root: sbatch scripts/cluster/landbench/build_tower_store.sbatch
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONPATH="$(ls -d packages/*/ src | tr '\n' ':')"
/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python scripts/data/landbench/build_tower_store.py /burg/glab/projects/LandBench/towers_hh.zarr
