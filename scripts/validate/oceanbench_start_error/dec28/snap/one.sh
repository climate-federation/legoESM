#!/bin/bash
# one.sh <untrained|start|trained> <start date>: 10-day forecast on CPU, daily surface fields, model of the 28 Dec training
# untrained = the model's own default parameters; start = values the training started from (an older training's average); trained = last epoch
set -euo pipefail
ARM=$1; DATE=$2; H=/work/bb1596/b381103/diffESM/oceanbench_retrain; REPO=/scratch/b/b381103/wt_obcorr_run; P=$H/abd92b3274/train
cd "$REPO"; export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="*"
test "$(git status --porcelain | wc -l)" -eq 0; [[ "$(git rev-parse HEAD)" == abd92b3274* ]]
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$(ls -d "$REPO"/packages/*/ | tr '\n' ':')$REPO/src:$REPO" JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
W=/work/bb1596/b309178/diffESM/ocean_wb; OUT=$H/dec28/snap/${ARM}_$DATE; mkdir "$OUT"
case $ARM in
  untrained) echo '{"epoch": 0, "params": null, "ema_params": null}' > "$OUT/history.jsonl";;
  start)     cp "$P/start_ema.jsonl" "$OUT/history.jsonl";;
  trained)   test -e "$P/TRAIN_DONE"; tail -1 "$P/training_history.jsonl" | grep -q '"epoch": 42,'; cp "$P/training_history.jsonl" "$OUT/history.jsonl";;
  hand)      /work/bb1596/b381103/legoesm_venv_2026-12-25/bin/python -c "
import json; p = dict(json.loads(open('$P/training_history.jsonl').read().strip().split(chr(10))[-1])['params'])
n = dict(K_h=1000.0, C_smag_lap=0.15, A_v=1e-3, K_v=3.3e-5); assert set(n) <= set(p); p.update(n)
print(json.dumps(dict(epoch=0, params=p, ema_params=None)))" > "$OUT/history.jsonl";;
  *) exit 2;;
esac
export OWB_ENSEMBLE=3 OWB_ENS_DATE=$DATE OWB_ENS_DAYS=10 OWB_ENS_MEMBERS=0-0
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python -u scripts/run/train_ocean_wb_physics.py \
  --store $W/oras5_l75_cons --clim-dir $W/climatology_cons --era5-store $W/era5_daily --out "$OUT" \
  --forcing bulk --dz-file "$OUT/dz.txt" --days 1 --n-samples 1 --epochs 1 --seed 0 --dt 1800 --resume-history "$OUT/history.jsonl"
test -e "$OUT/ens_${DATE}_m00.npz"; echo RUN_ENDED
