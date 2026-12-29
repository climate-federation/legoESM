#!/bin/bash
#SBATCH -A bb1596 -p shared,compute -N1 -n1 -c 4 --mem=16G --time=00:05:00
#SBATCH --job-name=ob28_tstart
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
cd /work/bb1596/b381103/diffESM/oceanbench_retrain/nemomean
/work/bb1596/b381103/legoesm_venv_2026-12-25/bin/python start.py; echo START_DONE $?
