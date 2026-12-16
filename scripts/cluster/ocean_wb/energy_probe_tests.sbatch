#!/bin/bash
#SBATCH --account=bb1596
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/scratch/b/b381103/oceanwb/logs/%x_%j.out
set -euo pipefail
cd /scratch/b/b381103/oceanwb/wt_energy
export PYTHONPATH="$(ls -d "$PWD"/packages/*/ | tr '\n' ':')$PWD"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python -m pytest -q \
  tests/ml/test_oras5_ocean.py tests/ocean/unit/test_profile_ocean_wb.py
