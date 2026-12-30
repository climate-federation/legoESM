#!/bin/bash
#SBATCH --job-name=ob28_wfig
#SBATCH --account=bb1596
#SBATCH --partition=shared
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --chdir=/work/bb1596/b381103/diffESM/oceanbench_retrain/dec28/weight
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
/work/bb1596/b381103/legoesm_venv_2026-12-25/bin/python fig1.py
