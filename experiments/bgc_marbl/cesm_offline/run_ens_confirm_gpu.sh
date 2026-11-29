#!/bin/bash
#SBATCH --job-name=jaxconf
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=06:45:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxconf_%j.log
#
# Confirmation of an ensemble fit: one model run at the fitted parameters, made and scored exactly
# like the ensemble members (start from the end of full4, 15 years on climatological circulation,
# then the scored years Y0-2014), printed next to the emulator's prediction.
#   FIT=surface sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_ens_confirm_gpu.sh
#   FIT=all     sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_ens_confirm_gpu.sh
# FIT=surface uses /work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/calibration_1deg_ens1_surface.json,
# FIT=all     uses /work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/calibration_1deg_ens1.json.
# About 5.5 GPU-hours; the job resubmits itself if it reaches its time budget.
set -uo pipefail
export JAXOFF_FULLDEPTH=1 JAXOFF_CESM2=1 JAXOFF_DIURNAL=1 JAXOFF_WO=1 JAXOFF_EDDY=1 JAXOFF_FE_TAU=30
export XLA_PYTHON_CLIENT_PREALLOCATE=false
CHL=/work/bb1596/b384036/b384036/data/occci_v6/occci_v6_chlor_a_1deg_2003-2014.nc
[ -f "$CHL" ] && export MARBL_CHL_FILE=$CHL
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
D=/work/bb1596/b384036/b384036/jax_marbl/jax_offline
export NAME=${NAME:-ens1} Y0=${Y0:-1997} FIT=${FIT:-surface}
SFX=""; [ "$FIT" = "surface" ] && SFX=_surface
PAR=${PAR:-$D/output/calibration_1deg_${NAME}${SFX}.json}     # any json with a "theta" entry, e.g. the posterior mean of the inference:
TAG=${TAGC:-${NAME}_fit_${FIT}}                               #   PAR=$D/output/calibration_sbi_sbi1.json TAGC=sbi1_post sbatch $D/run_ens_confirm_gpu.sh
export PAR TAGC=$TAG
SRC=$D/output/jaxglobal_cesm2_1deg_full4_restart.npz
OWN=$D/output/jaxglobal_cesm2_1deg_${TAG}_restart.npz
LAST=$D/output/jaxglobal_cesm2_1deg_${TAG}_2014.npz
LOG=$D/logs/jaxconf_${SLURM_JOB_ID}.log
[ -f "$PAR" ] || { echo "missing $PAR"; exit 1; }
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
if [ ! -f "$LAST" ]; then
    INIT=auto
    if [ ! -f "$OWN" ]; then
        [ -f "$SRC" ] || { echo "missing $SRC"; exit 1; }
        INIT=$SRC
    fi
    $PY -u $D/run_global_jax.py --res 1 --dt 0.2 --bgc-substeps 2 --positive clip --tag $TAG --init $INIT \
        --params $PAR --spinup 15 --y0 $Y0 --y1 2014 --time-budget 6.0
    rc=$?
    if [ $rc -ne 0 ]; then echo "run failed with exit code $rc; not resubmitting"; exit $rc; fi
    if [ ! -f "$LAST" ] && grep -q "time budget reached" "$LOG"; then
        NEXT=$(sbatch --parsable $D/run_ens_confirm_gpu.sh) && echo "resubmitted as $NEXT"
        exit 0
    fi
fi
[ -f "$LAST" ] || { echo "run $TAG is NOT complete"; exit 1; }
rm -f "$OWN"
echo "=== confirmation of the $FIT fit ==="
$PY -u $D/ensemble.py confirm --name $NAME --tag $TAG --fit $PAR --y0 $Y0 || echo "confirmation failed"
