#!/bin/bash
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=220G
#SBATCH --constraint=a100_80
#SBATCH --time=01:00:00
#SBATCH --job-name=ob28_year
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
# usage: SETUP='{"static": {...}, "values": {...}}' sbatch --export=ALL year.sbatch <name>; starts 2010-01-01 and 2010-07-01, 365 days each, 26 Dec parameters
set -euo pipefail
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="*" SETUP ARMS
B=/work/bb1596/b381103/diffESM/oceanbench_retrain; export REPO=/scratch/b/b381103/wt_obheat; W=/work/bb1596/b309178/diffESM/ocean_wb
cd "$REPO"; test "$(git status --porcelain | wc -l)" -eq 0; test "$(git rev-parse HEAD)" = f6776a66210b865ef7691fc769f11bc1e805fc6c
export PYTHONPATH="$(ls -d "$REPO"/packages/*/ | tr '\n' ':')$REPO/src:$REPO" PYTHONDONTWRITEBYTECODE=1 JAX_ENABLE_X64=1 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export OWB_ENSEMBLE=3 OWB_ENS_DAYS=365 OWB_ENS_MEMBERS=0-0 OWB_ENS_PROFILES=1
r() { O=$B/persist27/year_$1/$3; mkdir -p "$O"; cp "$B/67f67cea76/train/training_history.jsonl" "$O/history.jsonl"; cp "$B/persist27/year.py" "$O/"
  CUDA_VISIBLE_DEVICES=$2 OWB_ENS_DATE=$3 /work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python -u "$O/year.py" --store $W/oras5_l75_cons --clim-dir $W/climatology_cons --era5-store $W/era5_daily --out "$O" \
  --forcing bulk --dz-file "$O/dz.txt" --days 1 --n-samples 1 --epochs 1 --seed 0 --dt 1800 --resume-history "$O/history.jsonl" > "$O/run.log" 2>&1 || echo "FAILED $1 $3"; }
test ! -e "$B/persist27/year_$1"; r $1 0 2010-01-01 & r $1 1 2010-07-01 &
if [ -n "${ARMS:-}" ]; then          # five 30-day starts of the same setup on card 0
  R=$B/persist27/remedy_long_$1; mkdir -p "$R"; cp "$B/persist27/remedy.py" "$R/"
  WALLS=present SHORT=1 DAYS=30 CUDA_VISIBLE_DEVICES=0 /work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python -u "$R/remedy.py" --store $W/oras5_l75_cons --clim-dir $W/climatology_cons --era5-store $W/era5_daily --out "$R" --forcing bulk --dz-file "$R/dz.txt" \
    --days 6 --n-samples 32 --epochs 0 --stat-epochs 0 --first-year 2018 --last-year 2022 --seed 0 --lr 0.01 --warmup 10 --ema-decay 0.99 --dt 1800 --gate-grad-samples 0 --stat-members 4 --stat-spinup-days 0 --stat-window-days 10 --stat-ic-noise-K 0.001 \
    --tbptt-days 0 --energy-eval-manifest scripts/cluster/ocean_wb/energy_eval_manifest.json --energy-training-dir "$B/f6776a6621/oldparams/train" --energy-eval-arm final --energy-before-dir "$B/f6776a6621/before" > "$R/run.log" 2>&1 || echo "FAILED remedy" &
fi
wait
grep -H '^SETUP\|\[ens\]\|Error' $B/persist27/year_$1/*/run.log; grep '6-day error\|DAYS\|Traceback' $B/persist27/remedy_long_$1/run.log || true; echo YEAR_DONE
