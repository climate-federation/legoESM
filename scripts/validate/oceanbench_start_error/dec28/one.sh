#!/bin/bash
# one.sh <old|new> <start date>: 365 days, member 0, at the commit of this training; old = parameters of 26 Dec (epoch 42 of 67f67cea76), new = last epoch of this training
set -euo pipefail
ARM=$1; DATE=$2; HERE=/work/bb1596/b381103/diffESM/oceanbench_retrain; REPO=${OB_REPO:?}
cd "$REPO"
test "$(git -c safe.directory='*' status --porcelain | wc -l)" -eq 0
test "$(git -c safe.directory='*' rev-parse HEAD)" = "$ENERGY_EXPECTED_SHA"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$(ls -d "$REPO"/packages/*/ | tr '\n' ':')$REPO/src:$REPO"
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
W=/work/bb1596/b309178/diffESM/ocean_wb
case $ARM in old) P=$HERE/67f67cea76/train;; new) P=$ENERGY_RUN_ROOT/train; test -e "$P/TRAIN_DONE";; *) exit 2;; esac
tail -1 "$P/training_history.jsonl" | grep -q '"epoch": 42,'   # parameters of the last epoch only
OUT=$HERE/dec28/${ARM}_${DATE}; mkdir "$OUT"; cp "$P/training_history.jsonl" "$OUT/history.jsonl"
export OWB_ENSEMBLE=3 OWB_ENS_DATE=$DATE OWB_ENS_DAYS=365 OWB_ENS_MEMBERS=0-0 OWB_ENS_PROFILES=1
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python -u scripts/run/train_ocean_wb_physics.py \
  --store $W/oras5_l75_cons --clim-dir $W/climatology_cons --era5-store $W/era5_daily --out "$OUT" \
  --forcing bulk --dz-file "$OUT/dz.txt" --days 1 --n-samples 1 --epochs 1 --seed 0 --dt 1800 --resume-history "$OUT/history.jsonl"
/work/bb1596/b381103/legoesm_venv_2026-12-25/bin/python - "$OUT" <<'P'
import glob, sys, numpy as np
z = np.load(glob.glob(sys.argv[1] + "/ens_*.npz")[0]); n = len(z["T0"]); v = max(np.abs(z["u0"]).max(), np.abs(z["v0"]).max())
ok = n == 365 and v < 3.0; print(f"YEAR_{'OK' if ok else 'FAIL'} {n} days, top speed {v:.2f} m/s"); sys.exit(not ok)
P
echo RUN_ENDED
