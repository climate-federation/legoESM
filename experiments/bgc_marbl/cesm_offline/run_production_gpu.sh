#!/bin/bash
#SBATCH --job-name=jaxprod
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxprod_%j.log
#
# Production run with calibrated parameters: same set-up as the baseline, parameters from PARAMS.
# 10-year spin-up from observations, 1995-2014, comparison with WOA / chlorophyll and with CESM2's own MARBL.
#   sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_production_gpu.sh
set -uo pipefail
export JAXOFF_CESM2=1 JAXOFF_DIURNAL=1 JAXOFF_WO=1
export JAXOFF_FE_TAU=${FE_TAU:-30}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
CHL=/work/bb1596/b384036/b384036/data/occci_v6/occci_v6_chlor_a_1deg_2003-2014.nc
[ -f "$CHL" ] && export MARBL_CHL_FILE=$CHL
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
D=/work/bb1596/b384036/b384036/jax_marbl/jax_offline
TAG=${TAG:-cal1}
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
$PY -u $D/run_global_jax.py --res 1 --dt 0.2 --bgc-substeps 2 --positive clip --tag $TAG --spinup 10 --y0 1995 --y1 2014 --time-budget 5.5 --params ${PARAMS:-$D/output/calibration_1deg_obs_v5.json}
echo "=== evaluation of 2014 ==="
TAG=${TAG}_ $PY -u $D/evaluate_jax.py --res 1 --year 2014
echo "=== against CESM2 ==="
$PY -u $D/compare_cesm2.py $TAG 2014
