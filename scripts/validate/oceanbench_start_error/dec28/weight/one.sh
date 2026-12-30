#!/bin/bash
# one.sh <trained|start|untrained|back_PARAM> <date>
set -euo pipefail
ARM=$1; DATE=$2; H=/work/bb1596/b381103/diffESM/oceanbench_retrain; export REPO=/scratch/b/b381103/wt_obcorr_run
cd "$REPO"; export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="*"
test "$(git status --porcelain | wc -l)" -eq 0; [[ "$(git rev-parse HEAD)" == abd92b3274* ]]
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$(ls -d "$REPO"/packages/*/ | tr '\n' ':')$REPO/src:$REPO" JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python; W=/work/bb1596/b309178/diffESM/ocean_wb; OUT=/scratch/b/b381103/ob_weight/${ARM}_$DATE; mkdir "$OUT"
$PY - "$ARM" "$H/abd92b3274/train" "$OUT/history.jsonl" <<'P'
import json, sys
arm, src, out = sys.argv[1:]
UN = {"A_h": 2e5, "B_h": 5e9, "C_smag_lap": 0.15, "K_h": 1000.0, "A_v": 1e-3, "K_v": 1e-4, "bottom_drag_r": 0.0025, "bottom_drag_bg_velocity": 0.1}
last = lambda f: json.loads([l for l in open(f"{src}/{f}") if l.strip()][-1])
tr = last("training_history.jsonl"); assert tr["epoch"] == 42; p = dict(tr["params"]); assert set(p) == set(UN), p
if arm == "start": p = dict(last("start_ema.jsonl")["params"])
elif arm == "untrained": p = None
elif arm.startswith("back_"): p[arm[5:]] = {**UN}[arm[5:]]
elif arm.startswith("mix_"):
    new = {k: float(v) for k, v in (x.split("=") for x in arm[4:].split(","))}; assert set(new) <= set(p); p.update(new)
else: assert arm == "trained"
json.dump({"epoch": 0, "params": p, "ema_params": None}, open(out, "w"))
P
if [[ $ARM == trained ]]; then export TARGET=1; fi
export OWB_ENSEMBLE=3 OWB_ENS_DATE=$DATE
$PY -u $H/dec28/weight/probe.py --store $W/oras5_l75_cons --clim-dir $W/climatology_cons --era5-store $W/era5_daily --out "$OUT" \
  --forcing bulk --dz-file "$OUT/dz.txt" --days 1 --n-samples 1 --epochs 1 --seed 0 --dt 1800 --resume-history "$OUT/history.jsonl"
test -s "$OUT/stat.npz"; echo RUN_ENDED
