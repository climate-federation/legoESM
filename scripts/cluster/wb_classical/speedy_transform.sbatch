#!/usr/bin/env bash
#SBATCH --account=bb1596
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --job-name=wb6-transform-stamp
#SBATCH --output=/scratch/b/b381103/nrprof/profile6/transform_%j.out
set -euo pipefail
WT=${1:?checkout}
ROOT=${2:?artifacts}
cd "$WT"
export PYTHONPATH="$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT/src:$WT"
export JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=false LEGOESM_JIT_CACHE_DIR=""
export WB_SCATTER_HLO_DIR="$ROOT/scatter_$SLURM_JOB_ID"
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python -m pytest -q -s -o addopts='' tests/core/test_synthesis_unique_scatter.py
