#!/bin/bash
#SBATCH --job-name=jaxsbi
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxsbi_%A_%a.log
#
# One batch of members of the simulation-based inference (array task = batch number): BSIZE members of the
# 4 degree model advanced together for YEARS years from the end of the control spin-up. Submitted by
# /work/bb1596/b384036/b384036/jax_marbl/jax_offline/submit_sbi4.sh. Resubmits itself at its time budget.
set -uo pipefail
export JAXOFF_FULLDEPTH=1 JAXOFF_CESM2=1 JAXOFF_DIURNAL=1 JAXOFF_WO=1 JAXOFF_EDDY=1 JAXOFF_FE_TAU=30
export XLA_PYTHON_CLIENT_PREALLOCATE=false
CHL=/work/bb1596/b384036/b384036/data/occci_v6/occci_v6_chlor_a_1deg_2003-2014.nc
[ -f "$CHL" ] && export MARBL_CHL_FILE=$CHL
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
D=/work/bb1596/b384036/b384036/jax_marbl/jax_offline
export NAME=${NAME:-sbi1} BSIZE=${BSIZE:-32} YEARS=${YEARS:-20} SCORE=${SCORE:-5}
I=$SLURM_ARRAY_TASK_ID
LOG=$D/logs/jaxsbi_${SLURM_ARRAY_JOB_ID}_${I}.log
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
$PY -u $D/sbi4.py run --name $NAME --block $I --bsize $BSIZE --years $YEARS --score $SCORE --time-budget 7.2
rc=$?
if [ $rc -ne 0 ]; then echo "batch $I failed with exit code $rc; not resubmitting"; exit $rc; fi
if grep -q "time budget reached" "$LOG"; then
    NEXT=$(sbatch --parsable --array=$I $D/run_sbi4_block_gpu.sh) && echo "resubmitted as $NEXT"
fi
