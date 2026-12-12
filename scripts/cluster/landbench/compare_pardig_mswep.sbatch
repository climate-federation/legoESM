#!/bin/bash
#SBATCH --account=glab
#SBATCH -p glab1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /burg/glab/projects/LandBench/pardig_check/compare_%j.out
# PARDIG-LR vs MSWEP check (network egress from compute node; caches daily 0.25 deg totals).
cd /burg-archive/glab/users/pg2328/wt_landbench || exit 1
export PYTHONPATH="$(ls -d packages/*/ src | tr '\n' ':')" JAX_ENABLE_X64=1
/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python scripts/validate/landbench/compare_pardig_mswep.py --out-dir /burg/glab/projects/LandBench/pardig_check --threads 8
