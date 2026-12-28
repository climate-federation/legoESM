#!/usr/bin/env bash
#SBATCH --account=bb1596
#SBATCH --partition=compute,shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --job-name=wb6-remaining-controls
#SBATCH --output=/scratch/b/b381103/nrprof/profile6/remaining_%j.out
set -uo pipefail
ulimit -c 0
WT=${1:?frozen controls checkout}
OUT=${2:?original control output directory}
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
cd "$WT"
export PYTHONPATH="$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT/src:$WT"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=false LEGOESM_JIT_CACHE_DIR="" PYTHONUNBUFFERED=1
for MODE in fd parity budget; do
  if [[ -f "$OUT/${MODE}_exitcode.txt" ]]; then continue; fi
  "$PY" scripts/validate/wb_speedy_coupled_controls.py --mode "$MODE" --out "$OUT/$MODE.json"
  printf '%s\n' "$?" > "$OUT/${MODE}_exitcode.txt"
done
"$PY" scripts/validate/wb_speedy_coupled_controls.py --mode compare \
 --budget "$OUT/budget.json" --ad "$OUT/ad.json" --fd "$OUT/fd.json" --out "$OUT/cam6_budgets.json"
printf '%s\n' "$?" > "$OUT/compare_exitcode.txt"
for MODE in ad fd parity budget compare; do
  if [[ $(cat "$OUT/${MODE}_exitcode.txt") != 0 ]]; then exit 1; fi
done
