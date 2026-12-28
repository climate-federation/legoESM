#!/bin/bash
#SBATCH --job-name=ob28_yscore
#SBATCH --account=bb1596
#SBATCH --partition=compute,shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=00:20:00
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
export MPLCONFIGDIR=$(mktemp -d)
/work/bb1596/b381103/legoesm_venv_2026-12-25/bin/python /work/bb1596/b381103/diffESM/oceanbench_retrain/dec28/score.py
