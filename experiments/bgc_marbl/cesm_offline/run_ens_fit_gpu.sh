#!/bin/bash
#SBATCH --job-name=jaxensfit
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=01:30:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxensfit_%j.log
#
# Score every member of the ensemble against observations, fit the emulator and the parameters.
#   NAME=ens1 sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_ens_fit_gpu.sh
set -uo pipefail
export JAXOFF_FULLDEPTH=1 JAXOFF_CESM2=1 JAXOFF_DIURNAL=1 JAXOFF_WO=1 JAXOFF_EDDY=1 JAXOFF_FE_TAU=30
export XLA_PYTHON_CLIENT_PREALLOCATE=false
CHL=/work/bb1596/b384036/b384036/data/occci_v6/occci_v6_chlor_a_1deg_2003-2014.nc
[ -f "$CHL" ] && export MARBL_CHL_FILE=$CHL
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
D=/work/bb1596/b384036/b384036/jax_marbl/jax_offline
NAME=${NAME:-ens1}
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
echo "=== members ==="
$PY -u $D/ensemble.py collect --name $NAME --y0 ${Y0:-2003} || { echo "collect failed"; exit 1; }
echo "=== fit, surface and interior targets ==="
$PY -u $D/ensemble.py fit --name $NAME --targets all
echo "=== fit, surface targets only (to see what the interior data change) ==="
$PY -u $D/ensemble.py fit --name $NAME --targets surface
