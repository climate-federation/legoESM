#!/bin/bash
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --constraint=a100_80
#SBATCH --time=04:00:00
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
set -euo pipefail
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="*"
REPO=${OB_REPO:?}
cd "$REPO"
test "$(git status --porcelain | wc -l)" -eq 0
echo "SHA=$(git rev-parse HEAD) dirty=0"
: "${ENERGY_RUN_ROOT:?Set the immutable training chain run output directory}"
: "${ENERGY_EXPECTED_SHA:?Pin the exact reviewed source commit}"
test "$(git rev-parse HEAD)" = "$ENERGY_EXPECTED_SHA"
case "${1:-}" in before|final) ARM=$1;; handset) ARM=$1; CK=$ENERGY_RUN_ROOT/train/checkpoint.pkl;; *) exit 2;; esac
# "before" runs beside the training: it needs only the start values and the loss scales, written once the start-up check passed
for i in $(seq 120); do test -s "$ENERGY_RUN_ROOT/train/energy_scales.json" && break; sleep 30; done
test -s "$ENERGY_RUN_ROOT/train/energy_scales.json"
export PYTHONPATH="$(ls -d "$REPO"/packages/*/ | tr '\n' ':')$REPO/src:$REPO"
export PYTHONDONTWRITEBYTECODE=1 JAX_ENABLE_X64=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OWB_WALL_TIMING=1
W=/work/bb1596/b309178/diffESM/ocean_wb
if test "$ARM" = handset; then   # last epoch with four values set by hand (snap/hand_prereg.txt), same dates and scales: a "final" scoring of a copy of the training folder
  R2=$ENERGY_RUN_ROOT/$ARM; test ! -e "$R2"; mkdir -p "$R2/train"; cp "$ENERGY_RUN_ROOT"/train/{run_meta,energy_scales}.json "$R2/train/"; ln -s ../before "$R2/before"
  /work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python - "$R2" "$CK" <<'P'
import json, pickle, sys
from pathlib import Path
import numpy as np
from legoesm.training.trainable_ocean_params import LATLON_DYNAMICS_TRAINABLE, TrainableOceanParams
ck = pickle.load(open(sys.argv[2], "rb")); new = json.load(open(sys.argv[1] + "/train/run_meta.json"))
last = json.loads(Path(sys.argv[2]).with_name("training_history.jsonl").read_text().splitlines()[-1])
assert ck["epoch"] == last["epoch"] == 42 and ck["end_epoch"] == 43 and ck["dates"] == new["dates"], (ck["epoch"], ck["end_epoch"])
want = json.loads(open("/work/bb1596/b381103/diffESM/oceanbench_retrain/dec28/snap/hand_2018-01-05/history.jsonl").read())["params"]
assert {k for k in want if abs(want[k] / last["params"][k] - 1) > 1e-9} == {"K_h", "C_smag_lap", "A_v", "K_v"}
for raw, key in (("raw", want), ("ema_raw", want)):
    q = TrainableOceanParams.from_values(key, LATLON_DYNAMICS_TRAINABLE); ck[raw] = np.asarray(q.raw)
    assert all(abs(float(v) / key[k] - 1) < 1e-9 for k, v in q.as_dict().items()), (key, q.as_dict())
ck["model_setup"] = new["model_setup"]; ck["stat_scale"] = json.load(open(sys.argv[1] + "/train/energy_scales.json"))["scales"]
pickle.dump(ck, open(sys.argv[1] + "/train/checkpoint.pkl", "wb")); print("HAND-SET PARAMETERS", want)
P
  ENERGY_RUN_ROOT=$R2; ARM=final
fi
OUT=$ENERGY_RUN_ROOT/$ARM
test ! -e "$OUT"
mkdir -p "$OUT"
EXTRA=()
if test "$ARM" != before; then EXTRA+=(--energy-before-dir "$ENERGY_RUN_ROOT/before"); fi
nvidia-smi --query-gpu=name,memory.total --format=csv
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python -u scripts/run/train_ocean_wb_physics.py \
  --store "$W/oras5_l75_cons" --clim-dir "$W/climatology_cons" \
  --era5-store "$W/era5_daily" --out "$OUT" --forcing bulk --dz-file "$OUT/dz.txt" \
  --days 6 --n-samples 32 --epochs 0 --stat-epochs 0 --first-year 2018 --last-year 2022 \
  --seed 0 --lr 0.01 --warmup 10 --ema-decay 0.99 --dt 1800 --gate-grad-samples 0 \
  --stat-members 4 --stat-spinup-days 0 --stat-window-days 10 --stat-ic-noise-K 0.001 \
  --tbptt-days 0 --energy-eval-manifest scripts/cluster/ocean_wb/energy_eval_manifest.json \
  --energy-eval-arm "$ARM" --energy-training-dir "$ENERGY_RUN_ROOT/train" "${EXTRA[@]}"
echo "ENERGY_EVAL_SCRIPT_COMPLETE arm=$ARM"
