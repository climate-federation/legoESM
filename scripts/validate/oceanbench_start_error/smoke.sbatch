#!/bin/bash
#SBATCH --account=bb1596
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=01:15:00
#SBATCH --job-name=ob28_smoke
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
# full.py (2 dates, 2 steps per day) and year.py (2 days) end to end with every switch on: only to see that they run before they take a graphics slot
set -euo pipefail
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="*"
B=/work/bb1596/b381103/diffESM/oceanbench_retrain; export REPO=/scratch/b/b381103/wt_obheat W=/work/bb1596/b309178/diffESM/ocean_wb
cd "$REPO"; test "$(git status --porcelain | wc -l)" -eq 0; test "$(git rev-parse HEAD)" = f6776a66210b865ef7691fc769f11bc1e805fc6c
export PYTHONPATH="$(ls -d "$REPO"/packages/*/ | tr '\n' ':')$REPO/src:$REPO" PYTHONDONTWRITEBYTECODE=1 JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
export SETUP='{"static": {"A_h_eq_boost": 1.0}, "values": {"A_h": 2e3, "B_h": 1e14, "B_h_barotropic": 1e12}, "smooth": true, "upwind_advective": true, "no_polar_filter": true}'
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python; O=$B/persist27/smoke_$SLURM_JOB_ID; mkdir -p $O/full $O/year; cp $B/persist27/full.py $B/persist27/year.py $O/; cp "$B/67f67cea76/train/training_history.jsonl" "$O/year/history.jsonl"
COUNT=2 STEPS=2 $PY -u $O/full.py --store "$W/oras5_l75_cons" --clim-dir "$W/climatology_cons" --era5-store "$W/era5_daily" --out "$O/full" --forcing bulk --dz-file "$O/full/dz.txt" \
  --days 6 --n-samples 32 --epochs 0 --stat-epochs 0 --first-year 2018 --last-year 2022 --seed 0 --lr 0.01 --warmup 10 --ema-decay 0.99 --dt 1800 --gate-grad-samples 0 --stat-members 4 --stat-spinup-days 0 --stat-window-days 10 --stat-ic-noise-K 0.001 \
  --tbptt-days 0 --energy-eval-manifest scripts/cluster/ocean_wb/energy_eval_manifest.json --energy-training-dir "$B/f6776a6621/oldparams/train" --energy-eval-arm final --energy-before-dir "$B/f6776a6621/before" > $O/full.log 2>&1 &
OWB_ENSEMBLE=3 OWB_ENS_DAYS=5 OWB_ENS_MEMBERS=0-0 OWB_ENS_PROFILES=1 OWB_ENS_DATE=2010-01-01 $PY -u $O/year.py --store $W/oras5_l75_cons --clim-dir $W/climatology_cons --era5-store $W/era5_daily --out "$O/year" \
  --forcing bulk --dz-file "$O/year/dz.txt" --days 1 --n-samples 1 --epochs 1 --seed 0 --dt 1800 --resume-history "$O/year/history.jsonl" > $O/year.log 2>&1 &
wait || true; for f in full year; do echo "== $f"; grep "CONTROL\|HELD OUT\|FRESH\|RULE\|_DONE\|SETUP\|\[ens\]\|Error\|Traceback" $O/$f.log | cut -c1-300; tail -2 $O/$f.log | cut -c1-300; done; ls -la $O/full $O/year | awk '{print $5,$9}'; echo SMOKE_DONE
