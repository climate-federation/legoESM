#!/bin/bash
#SBATCH --job-name=jaxcal2
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxcal2_%j.log
#
# Calibrated production run "cal2": the same history as the control run full4, with the parameters
# of the ensemble fit. It starts from the state after 200 spin-up years (full3), like full4 did:
#   1. spin-up years 201-250 with CESM2's eddy-induced transport, 1970-1974 circulation, CO2 of 1970
#   2. production run 1970-2014 with the circulation and CO2 of each year
#   3. evaluation of 2014, comparison with CESM2, oxygen minimum zones, interior oxygen and nitrate
# cal2 and full4 therefore differ only in the parameters. About 15 GPU-hours in two or three jobs;
# the job resubmits itself when it reaches its time budget.
#   FIT=surface sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_cal2_chain.sh
# FIT=surface uses /work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/calibration_1deg_ens1_surface.json,
# FIT=all     uses /work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/calibration_1deg_ens1.json.
set -uo pipefail
export JAXOFF_FULLDEPTH=1 JAXOFF_CESM2=1 JAXOFF_DIURNAL=1 JAXOFF_WO=1 JAXOFF_EDDY=1
export JAXOFF_FE_TAU=${FE_TAU:-30}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
CHL=/work/bb1596/b384036/b384036/data/occci_v6/occci_v6_chlor_a_1deg_2003-2014.nc
[ -f "$CHL" ] && export MARBL_CHL_FILE=$CHL
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
D=/work/bb1596/b384036/b384036/jax_marbl/jax_offline
export NAME=${NAME:-ens1} FIT=${FIT:-surface} TAGRUN=${TAGRUN:-cal2}
SFX=""; [ "$FIT" = "surface" ] && SFX=_surface
PAR=$D/output/calibration_1deg_${NAME}${SFX}.json
LOG=$D/logs/jaxcal2_${SLURM_JOB_ID}.log
SRC=$D/output/jaxglobal_cesm2_1deg_full3_restart.npz
DST=$D/output/jaxglobal_cesm2_1deg_${TAGRUN}_restart.npz
[ -f "$PAR" ] || { echo "missing $PAR"; exit 1; }
if [ ! -f "$DST" ]; then
    [ -f "$SRC" ] || { echo "missing $SRC"; exit 1; }
    cp "$SRC" "$DST" && echo "started $TAGRUN from $SRC with the parameters of $PAR"
fi
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
$PY -u $D/run_global_jax.py --res 1 --dt 0.2 --bgc-substeps 2 --positive clip --tag $TAGRUN --params $PAR \
    --spinup 250 --y0 1970 --y1 2014 --time-budget 7.2
rc=$?
if [ $rc -ne 0 ]; then echo "run failed with exit code $rc; not resubmitting"; exit $rc; fi
if grep -q "time budget reached" "$LOG"; then
    NEXT=$(sbatch --parsable $D/run_cal2_chain.sh) && echo "resubmitted as $NEXT"
    exit 0
fi
echo "=== evaluation of 2014 ==="
TAG=${TAGRUN}_ $PY -u $D/evaluate_jax.py --res 1 --year 2014 || echo "evaluation failed"
echo "=== against CESM2 ==="
$PY -u $D/compare_cesm2.py $TAGRUN 2014 || echo "comparison with CESM2 failed"
echo "=== oxygen minimum zones and inventories ==="
$PY -u $D/check_omz.py $TAGRUN || echo "check_omz failed"
echo "=== interior oxygen and nitrate against the atlas ==="
$PY -u $D/check_interior.py $TAGRUN 2014 || echo "check_interior failed"
