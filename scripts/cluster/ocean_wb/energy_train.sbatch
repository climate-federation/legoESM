#!/bin/bash
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --constraint=a100_80
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/b/b381103/oceanwb/logs/%x_%j.out
set -euo pipefail
REPO=/scratch/b/b381103/oceanwb/wt_energy
cd "$REPO"
test "$(git status --porcelain | wc -l)" -eq 0
echo "SHA=$(git rev-parse HEAD) dirty=0"
: "${ENERGY_RUN_ROOT:?Set one immutable run output directory for the whole chain}"
: "${ENERGY_EXPECTED_SHA:?Pin the exact reviewed source commit}"
test "$(git rev-parse HEAD)" = "$ENERGY_EXPECTED_SHA"
export PYTHONPATH="$(ls -d "$REPO"/packages/*/ | tr '\n' ':')$REPO"
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false
export OWB_WALL_TIMING=1
W=/work/bb1596/b309178/diffESM/ocean_wb
OUT=$ENERGY_RUN_ROOT/train
# An existing output is evidence, not an invitation to overwrite/retry.
test ! -e "$OUT"
mkdir -p "$OUT"
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python - <<'PY'
import hashlib
import json
from pathlib import Path
row = json.loads(Path("scripts/cluster/ocean_wb/energy_start_ema.jsonl").read_text())
digest = hashlib.sha256(Path(row["source_history"]).read_bytes()).hexdigest()
assert digest == row["source_history_sha256"], "run-5 source history changed"
print("SOURCE_HISTORY_SHA256=" + digest, flush=True)
PY
cp scripts/cluster/ocean_wb/energy_start_ema.jsonl "$OUT/start_ema.jsonl"
nvidia-smi --query-gpu=name,memory.total --format=csv
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python -u scripts/run/train_ocean_wb_physics.py \
  --store "$W/oras5_l75_cons" --clim-dir "$W/climatology_cons" \
  --era5-store "$W/era5_daily" --out "$OUT" --forcing bulk --dz-file "$OUT/dz.txt" \
  --days 6 --n-samples 4 --epochs 0 --stat-epochs 8 --first-year 1993 --last-year 2017 \
  --seed 0 --lr 0.01 --warmup 10 --ema-decay 0.99 --dt 1800 --gate-grad-samples 0 \
  --stat-members 4 --stat-spinup-days 0 --stat-window-days 10 --stat-ic-noise-K 0.001 \
  --tbptt-days 0 --resume-history "$OUT/start_ema.jsonl" --energy-stage2
echo ENERGY_TRAIN_SCRIPT_COMPLETE
