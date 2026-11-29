#!/bin/bash
#SBATCH --job-name=jaxens
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=06:30:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxens_%A_%a.log
#
# One member of the calibration ensemble (array task = member number). Full-depth model with eddy
# transport, started from the end of the reference run full4, with the member's parameters:
# 15 years on the climatological circulation of the first five scored years, then the scored years
# Y0-2014 one by one (default 2003-2014: 27 model years, about 4.3 h).
# Submitted by /work/bb1596/b384036/b384036/jax_marbl/jax_offline/submit_ens.sh
set -uo pipefail
export JAXOFF_FULLDEPTH=1 JAXOFF_CESM2=1 JAXOFF_DIURNAL=1 JAXOFF_WO=1 JAXOFF_EDDY=1 JAXOFF_FE_TAU=30
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
D=/work/bb1596/b384036/b384036/jax_marbl/jax_offline
NAME=${NAME:-ens1}
Y0=${Y0:-2003}
I=$(printf "%02d" ${SLURM_ARRAY_TASK_ID:-0})
TAG=${NAME}_m$I
SRC=${SRC:-$D/output/jaxglobal_cesm2_1deg_full4_restart.npz}
OWN=$D/output/jaxglobal_cesm2_1deg_${TAG}_restart.npz
LAST=$D/output/jaxglobal_cesm2_1deg_${TAG}_2014.npz
PAR=$D/output/ens/$NAME/m$I.json
[ -f "$LAST" ] && { echo "member $TAG is already complete"; exit 0; }
[ -f "$PAR" ] || { echo "missing $PAR"; exit 1; }
INIT=auto
if [ ! -f "$OWN" ]; then
    [ -f "$SRC" ] || { echo "missing $SRC"; exit 1; }
    INIT=$SRC
fi
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
$PY -u $D/run_global_jax.py --res 1 --dt 0.2 --bgc-substeps 2 --positive clip --tag $TAG --init $INIT \
    --params $PAR --spinup 15 --y0 $Y0 --y1 2014 --time-budget 5.9
rc=$?
if [ -f "$LAST" ]; then rm -f "$OWN"; echo "member $TAG complete"; else echo "member $TAG NOT complete (exit code $rc)"; exit 1; fi
