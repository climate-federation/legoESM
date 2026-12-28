#!/bin/bash
# Started by remedy.py inside its GPU job: the final setup (weak friction, corrected vertical form, smoothed start in the score)
# on 32 training + 32 held-out + 16 fresh dates and two one-year runs, on the same card.
B=/work/bb1596/b381103/diffESM/oceanbench_retrain; W=/work/bb1596/b309178/diffESM/ocean_wb
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python; cd "$REPO"
export SETUP='{"static": {"A_h_eq_boost": 1.0}, "values": {"A_h": 2e3, "B_h": 1e14, "B_h_barotropic": 1e12}, "smooth": true, "upwind_advective": true}'
F=$B/persist27/full_weak; mkdir -p "$F"; cp $B/persist27/full.py "$F/"
$PY -u "$F/full.py" --store "$W/oras5_l75_cons" --clim-dir "$W/climatology_cons" --era5-store "$W/era5_daily" --out "$F" --forcing bulk --dz-file "$F/dz.txt" \
  --days 6 --n-samples 32 --epochs 0 --stat-epochs 0 --first-year 2018 --last-year 2022 --seed 0 --lr 0.01 --warmup 10 --ema-decay 0.99 --dt 1800 \
  --gate-grad-samples 0 --stat-members 4 --stat-spinup-days 0 --stat-window-days 10 --stat-ic-noise-K 0.001 --tbptt-days 0 \
  --energy-eval-manifest scripts/cluster/ocean_wb/energy_eval_manifest.json --energy-training-dir "$B/f6776a6621/oldparams/train" \
  --energy-eval-arm final --energy-before-dir "$B/f6776a6621/before" > "$F/run.log" 2>&1 &
for D in 2010-01-01 2010-07-01; do
  Y=$B/persist27/year_weak/$D; mkdir -p "$Y"; cp $B/persist27/year.py "$Y/"; cp "$B/67f67cea76/train/training_history.jsonl" "$Y/history.jsonl"
  OWB_ENSEMBLE=3 OWB_ENS_DAYS=365 OWB_ENS_MEMBERS=0-0 OWB_ENS_PROFILES=1 OWB_ENS_DATE=$D $PY -u "$Y/year.py" \
    --store $W/oras5_l75_cons --clim-dir $W/climatology_cons --era5-store $W/era5_daily --out "$Y" --forcing bulk --dz-file "$Y/dz.txt" \
    --days 1 --n-samples 1 --epochs 1 --seed 0 --dt 1800 --resume-history "$Y/history.jsonl" > "$Y/run.log" 2>&1 &
done
wait
for f in $F/run.log $B/persist27/year_weak/*/run.log; do echo "PARTNER $f"; tail -1 $f | cut -c1-200; done
echo PARTNERS_DONE
