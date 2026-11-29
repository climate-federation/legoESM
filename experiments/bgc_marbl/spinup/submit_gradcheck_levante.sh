#!/bin/bash
#SBATCH --job-name=marbl_grad
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=marbl_gradcheck_%j.log
#
# Coupled gradient check on a GPU: a larger box (2 degrees, 30 levels) and a two-day window by default.
#   ROOT=/path/to/checkout sbatch experiments/bgc_marbl/spinup/submit_gradcheck_levante.sh
set -uo pipefail
ROOT=${ROOT:?set ROOT to the checkout of ggn/bgc-omip-legacy-2026-11-withcesmcomparison}
PY=${PY:-/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python}
cd "$ROOT" || exit 1
export PYTHONPATH="$ROOT/src:$(ls -d $ROOT/packages/*/ | sed 's:/$::' | tr '\n' ':')$ROOT"
export JAX_ENABLE_X64=1
OUT=${OUT:-$ROOT/experiments/bgc_marbl/results}
mkdir -p "$OUT"
$PY -u experiments/bgc_marbl/gradcheck_coupled.py --resolution ${RES:-90x180} --nlev ${NLEV:-30} --H-max 5000 \
    --dt ${DT:-1800} --every ${EVERY:-2} --blocks ${BLOCKS:-96} --objectives ${OBJ:-chl,npp,export,o2} \
    --out "$OUT/gradcheck_${RES:-90x180}_L${NLEV:-30}_${BLOCKS:-96}blocks"
