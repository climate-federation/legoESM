#!/bin/bash
#SBATCH --job-name=ob28_cold
#SBATCH --account=bb1596
#SBATCH --partition=shared
#SBATCH --cpus-per-task=1
#SBATCH --mem=1900M
#SBATCH --time=00:15:00
#SBATCH --chdir=/work/bb1596/b381103/diffESM/oceanbench_retrain/dec28/cold
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
/work/bb1596/b381103/legoesm_venv_2026-12-25/bin/python cold.py
