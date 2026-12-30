#!/bin/bash
#SBATCH --job-name=ob28_seams
#SBATCH --account=bb1596
#SBATCH --partition=compute,shared
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --chdir=/work/bb1596/b381103/diffESM/oceanbench_retrain/dec28/snap
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
export MPLCONFIGDIR=$(mktemp -d)
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python seams.py
