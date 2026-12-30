#!/bin/bash
#SBATCH --job-name=ob28_wscore2
#SBATCH --account=bb1596
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=00:30:00
#SBATCH --chdir=/work/bb1596/b381103/diffESM/oceanbench_retrain/dec28/weight
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
R=/scratch/b/b381103/wt_obcorr_run
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$(ls -d $R/packages/*/ | tr '\n' ':')$R/src:$R" JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python score.py list_all.txt
