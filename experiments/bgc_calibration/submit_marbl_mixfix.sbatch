#!/bin/bash
#SBATCH --job-name=marbl_mix
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/work/bb1596/b384036/diffESM/legoesm_ggn_newcopy/experiments/slurm-L60run-%j.out
#
# Step 3 of 3: coupled 32-tracer MARBL spin-up on the 60-level grid.
# Config copied from marbl_spinup_v4/run_config.json, nlev 35 -> 60 and a
# 60-level IC.  No 60-level restart exists, so the first link starts from
# WOA; later links pick up the newest restart -- resolved HERE at runtime,
# not baked in, which is what went wrong in spinup50.sh.
set -euo pipefail
export JAX_ENABLE_X64=1
export LEGOESM_HEATFLUX=colleague
export LEGOESM_KV=1.0e-4
export LEGOESM_KPP='{"K_bg": 1e-5}'
export LEGOESM_WINDSTRESS=1
export LEGOESM_ITF_STRAIT_DEPTH=700
export XLA_FLAGS="--xla_disable_hlo_passes=constant_folding"

D=/work/bb1596/b384036/diffESM/data
WOA=/work/bd0854/DATA/ESMValTool2/OBS/Tier2/WOA
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
OUT=results/marbl_L60_mixfix
RDIR=/work/bb1596/b384036/diffESM/legoesm_ggn_newcopy/$OUT/latlon/180x360
cd /work/bb1596/b384036/diffESM/legoesm_ggn_newcopy

SEED=/work/bb1596/b384036/diffESM/legoesm_ggn_newcopy/results/marbl_L60_spinup/latlon/180x360/restart_day010950.npz
LATEST=$(ls $RDIR/restart_day*.npz 2>/dev/null | sort | tail -1 || true)
if [ -z "$LATEST" ]; then
  LATEST=$SEED
  echo "seeding from the 30-year spin-up: $LATEST"
else
  echo "continuing from $LATEST"
fi
RESTART="--restart $LATEST"

# --- self-extending chain -------------------------------------------
# ~95 s/model-day means ~196 days per 6 h link and ~50 links to reach 10950.
# Each link queues its successor BEFORE integrating, so a wall-clock kill
# still leaves one queued; the successor exits immediately once the target
# is reached.  Resolving the restart at runtime is what spinup50.sh got wrong.
TARGET=11680
DONE=0
if [ -n "$LATEST" ]; then
  DONE=$(basename "$LATEST" | sed -E 's/restart_day0*([0-9]+)\.npz/\1/')
fi
echo "at day $DONE of $TARGET"
if [ "$DONE" -ge "$TARGET" ]; then
  echo "target reached; nothing to do"; exit 0
fi
sbatch --dependency=afterany:$SLURM_JOB_ID \
  /work/bb1596/b384036/diffESM/data/submit_marbl_L60_run.sbatch

echo "host $(hostname)  start $(date)"
$PY -c "import jax; print('JAX devices:', jax.devices())"

$PY scripts/run_omip.py \
  --grid latlon --resolution 180x360 --nlev 60 --H-max 5500 --dt 300 \
  --bathymetry $D/bathy/bathy_1deg_etopo_mc.nc --H-min 10 \
  --smoothing-passes 0 --r-factor-max 0.99 \
  --north-cap-lat 80 --south-cap-lat -80 \
  --physics full --water-type II --implicit-vertical-mixing \
  --no-gm-redi --gpu-interp \
  --forcing-mode jra55_do_tropical --jra55-cache $D/jra55_ryf9091_1deg_noleap.zarr \
  --jra55-cycle --jra55-no-sponge --jra55-co2-ppmv 373 \
  --restoring-timescale 1095 --sss-piston-velocity 5e-7 \
  --woa-init --woa-t $D/woa13v2_thetao_annual_degC.nc \
  --woa-s $WOA/OBS_WOA_clim_2013v2_Omon_so_200001-200012.nc \
  --biogeo marbl --pco2-atm 400 \
  --marbl-ic $D/marbl_ic_1deg_L60.nc \
  --marbl-forcing $D/marbl_forcing_1deg_v2.nc \
  --marbl-every 12 --marbl-batch-size 16384 --marbl-diag-days 30 \
  --days 11680 --checkpoint-days 30 \
  $RESTART \
  --output $OUT
echo "end $(date)"
