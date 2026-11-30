#!/bin/bash
#SBATCH --account=glab
#SBATCH --job-name=enso_capelmt
#SBATCH --partition=short
#SBATCH --constraint=a100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=96G
#SBATCH --time=11:55:00
#SBATCH --array=0
#SBATCH --output=/burg/glab/users/pg2328/enso_logs/dec97/capelmt/pair_%A_%a.out
# Paired normal-December run: only ZM capelmt differs from run_decclim9100 (70 J/kg).
# arm 0 = capelmt 35 (treatment). Control = existing run_decclim9100 (same sha, deck, inputs).
set -uo pipefail
D=/burg/glab/users/pg2328/enso_logs/dec97; WT=$D/wt_run; C=$D/capelmt
WANT=b58586c9f8
ARMS=(cape35); ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
EXTRA=(); [ "$ARM" = cape35 ] && EXTRA=(--zm-capelmt 35)
export LEGOESM_REPO="$WT"
export PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
export PYTHONPATH="$WT/packages/core:$WT/packages/atmosphere:$WT/packages/coupler:$WT/packages/ice:$WT/packages/land:$WT/packages/ocean:$WT/packages/ml:$WT/packages/tools:$WT/src"
export AMIP_DATA=/burg-archive/glab/users/ac5006/legoESM/data/amip
export AMIP_SURFDATA=/burg-archive/glab/users/pg2328/legoESM/data/legoesm_surfdata_c260716.nc
export CLM_SURFDATA=/burg-archive/glab/users/pg2328/legoESM/data/clm/surfdata_1.9x2.5_16pfts_CMIP6_simyr2000.nc
export ERA5_IC=$D/in/era5_ic_1997-12-01_gproxy_L21.zarr
export SST_FILE=$D/in/sst_decclim9100.nc SIC_FILE=$D/in/sic_decclim9100.nc
export JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1 LEGOESM_JIT_CACHE_DIR=""
OUT=$C/run_${ARM}; mkdir -p "$OUT"
cd "$WT"
HEAD=$(git rev-parse --short=10 HEAD); DIRTY=$(git status --porcelain | grep -v '^??' | wc -l)
[ "$HEAD" = "$WANT" ] && [ "$DIRTY" = 0 ] || { echo "PREFLIGHT FAIL head=$HEAD dirty=$DIRTY"; exit 1; }
grep -q BLOWUP "$OUT/fv3duo_status.txt" 2>/dev/null && { echo "terminal: $(cat $OUT/fv3duo_status.txt)"; exit 1; }
grep -q COMPLETED "$OUT/fv3duo_status.txt" 2>/dev/null && { echo "terminal: $(cat $OUT/fv3duo_status.txt)"; exit 0; }
LAST=$(ls "$OUT"/checkpoint_day_*.npz 2>/dev/null | sort | tail -1)
RST=(); [ -n "$LAST" ] && RST=(--restart-from "$LAST") && echo "resume from $LAST"
echo "sha $HEAD dirty $DIRTY host $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) arm=$ARM extra=${EXTRA[*]:-none}"
md5sum "$ERA5_IC/zarr.json" "$SST_FILE" "$SIC_FILE" $D/in/soil_ic_fv3duo24_era5T_19971201_v3.npz data/amip/sso_stdh_fv3duo_c24_cut2dx.nc
source "$WT/config/amip/amip_production.ginsburg.sh"
"$PY" -u scripts/run/run_amip.py --config config/amip/amip_production_fv3duo_c24.yaml \
  "${AMIP_PATH_FLAGS[@]}" --land-ic $D/in/soil_ic_fv3duo24_era5T_19971201_v3.npz \
  --start-year 1997 --start-day 334 --days 30 --checkpoint-days 1 --diag-days 1 "${EXTRA[@]}" "${RST[@]}" --output "$OUT"
rc=$?; echo "rc=$rc"
grep -q BLOWUP "$OUT/fv3duo_status.txt" 2>/dev/null && { echo "status BLOWUP"; exit 1; }
exit $rc
