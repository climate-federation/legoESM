#!/bin/bash
#SBATCH --account=glab
#SBATCH --job-name=enso_dec97
#SBATCH --partition=short
#SBATCH --constraint=a100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=96G
#SBATCH --time=11:55:00   # one job per arm: 30 days took ~2 h on one A100
#SBATCH --array=0-1
#SBATCH --output=/burg/glab/users/pg2328/enso_logs/dec97/pair_%A_%a.out
set -uo pipefail
D=/burg/glab/users/pg2328/enso_logs/dec97; WT=$D/wt_run
ARMS=(dec1997 decclim9100); ARM=${ARMS[$SLURM_ARRAY_TASK_ID]}
export LEGOESM_REPO="$WT"
export PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
export PYTHONPATH="$WT/packages/core:$WT/packages/atmosphere:$WT/packages/coupler:$WT/packages/ice:$WT/packages/land:$WT/packages/ocean:$WT/packages/ml:$WT/packages/tools:$WT/src"
export AMIP_DATA=/burg-archive/glab/users/ac5006/legoESM/data/amip
export AMIP_SURFDATA=/burg-archive/glab/users/pg2328/legoESM/data/legoesm_surfdata_c260716.nc
export CLM_SURFDATA=/burg-archive/glab/users/pg2328/legoESM/data/clm/surfdata_1.9x2.5_16pfts_CMIP6_simyr2000.nc
export ERA5_IC=$D/in/era5_ic_1997-12-01_gproxy_L21.zarr
export SST_FILE=$D/in/sst_${ARM}.nc SIC_FILE=$D/in/sic_decclim9100.nc
export JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1 LEGOESM_JIT_CACHE_DIR=""
OUT=$D/run_${ARM}
if compgen -G "$OUT/checkpoint_day_*" >/dev/null; then echo "refusing: $OUT already holds checkpoints"; exit 1; fi
mkdir -p "$OUT"
cd "$WT"; echo "sha $(git rev-parse --short HEAD) dirty $(git status --porcelain | grep -v '^??' | wc -l) host $(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) arm=$ARM"
md5sum "$ERA5_IC/zarr.json" "$SST_FILE" "$SIC_FILE" $D/in/soil_ic_fv3duo24_era5T_19971201_v3.npz data/amip/sso_stdh_fv3duo_c24_cut2dx.nc
source "$WT/config/amip/amip_production.ginsburg.sh"
"$PY" -u scripts/run/run_amip.py --config config/amip/amip_production_fv3duo_c24.yaml \
  "${AMIP_PATH_FLAGS[@]}" --land-ic $D/in/soil_ic_fv3duo24_era5T_19971201_v3.npz \
  --start-year 1997 --start-day 334 --days 30 --checkpoint-days 1 --diag-days 1 --output "$OUT"
rc=$?; echo "rc=$rc"; exit $rc
