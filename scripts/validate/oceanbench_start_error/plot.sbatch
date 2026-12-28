#!/bin/bash
#SBATCH --account=bb1596
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --job-name=ob28_pplot
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
PYTHONDONTWRITEBYTECODE=1 /work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python /work/bb1596/b381103/diffESM/oceanbench_retrain/persist27/${1:-plot}.py
