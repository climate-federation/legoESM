#!/bin/bash
#SBATCH --job-name=ob28_lossval
#SBATCH --account=bb1596
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
export MPLCONFIGDIR=$(mktemp -d)
cd /work/bb1596/b381103/diffESM/oceanbench_retrain/dec28; /work/bb1596/b381103/legoesm_venv_2026-12-25/bin/python /work/bb1596/b381103/diffESM/oceanbench_retrain/dec28/loss_val.py
