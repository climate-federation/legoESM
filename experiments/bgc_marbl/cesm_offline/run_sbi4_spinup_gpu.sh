#!/bin/bash
#SBATCH --job-name=jaxsbi0
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxsbi0_%j.log
#
# Control run of the 4 degree model for the simulation-based inference, and a speed test.
#   1. spin-up of SPINUP years (default 150) at 4 degrees, full depth, with the same switches as the
#      1 degree control full4: CESM2 circulation of 1997-2001 with eddy-induced transport, CO2 of 1997
#   2. speed of the batched model for 8, 16, 32 and 64 members per GPU
# The spin-up writes /work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/jaxglobal_cesm2_4deg_sbi4ctl_restart.npz,
# the state every member starts from. The job resubmits itself if it reaches its time budget.
#   sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_sbi4_spinup_gpu.sh
set -uo pipefail
export JAXOFF_FULLDEPTH=1 JAXOFF_CESM2=1 JAXOFF_DIURNAL=1 JAXOFF_WO=1 JAXOFF_EDDY=1 JAXOFF_FE_TAU=30
export XLA_PYTHON_CLIENT_PREALLOCATE=false
CHL=/work/bb1596/b384036/b384036/data/occci_v6/occci_v6_chlor_a_1deg_2003-2014.nc
[ -f "$CHL" ] && export MARBL_CHL_FILE=$CHL
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
D=/work/bb1596/b384036/b384036/jax_marbl/jax_offline
export SPINUP=${SPINUP:-150}
LOG=$D/logs/jaxsbi0_${SLURM_JOB_ID}.log
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
$PY -u $D/run_global_jax.py --res 4 --dt 0.4 --bgc-substeps 4 --positive clip --tag sbi4ctl \
    --spinup $SPINUP --spinup-only --y0 1997 --y1 2014 --time-budget 6.5
rc=$?
if [ $rc -ne 0 ]; then echo "spin-up failed with exit code $rc; not resubmitting"; exit $rc; fi
if grep -q "time budget reached" "$LOG"; then
    NEXT=$(sbatch --parsable $D/run_sbi4_spinup_gpu.sh) && echo "resubmitted as $NEXT"
    exit 0
fi
echo "=== speed of the batched model ==="
$PY -u $D/sbi4.py bench --sizes 8,16,32,64 || echo "speed test failed"
