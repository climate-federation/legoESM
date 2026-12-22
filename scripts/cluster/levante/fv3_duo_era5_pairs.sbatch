#!/bin/bash
# Dycore-only training pairs (ERA5 start, NH FV3 duo advance), one array
# task per shard:
#   sbatch --array=0-$((N_SHARDS-1)) --export=ALL,N_SHARDS=..,FIRST=..,LAST=..,GAP_HOURS=..,OUT=.. \
#       scripts/cluster/levante/fv3_duo_era5_pairs.sbatch
# Every setting is required (no defaults): RES ETA KM DT KSPLIT NSPLIT
# TERRAIN HOURS DCON DCLOSE PLEVS (space-separated hPa) DELTA_T_K (K, 0 = ERA5); LIMIT is the dry-run cap;
# CONSV_FLAGS, e.g. "--consv-te 1 --consv-te-adiabatic --consv-te-include-lid --w-limiter-heat-return";
# YEARS (space-separated) keeps only start times in those years.
# DATE_MANIFEST=<json> replaces FIRST, LAST, GAP_HOURS and YEARS: the training
# starts of the requested DELTA_T_K in that file.
#SBATCH --job-name=duo_era5_pairs
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/scratch/b/b381103/duo_era5_pairs/%x-%A_%a.out
set -euo pipefail
WT=${WT:-$SLURM_SUBMIT_DIR}
cd "$WT"
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
export PYTHONPATH="$WT/src:$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$OUT"
if [ -n "${DATE_MANIFEST:-}" ]; then
  [ -z "${FIRST:-}${LAST:-}${GAP_HOURS:-}${YEARS:-}" ] || {
    echo "DATE_MANIFEST excludes FIRST, LAST, GAP_HOURS and YEARS" >&2; exit 2; }
  SCHEDULE=(--date-manifest "$DATE_MANIFEST")
else
  # shellcheck disable=SC2206
  SCHEDULE=(--first "$FIRST" --last "$LAST" --gap-hours "$GAP_HOURS" ${YEARS:+--years $YEARS})
fi
# shellcheck disable=SC2086
$PY scripts/data/generate_fv3_duo_era5_pairs.py \
    "${SCHEDULE[@]}" \
    --shard "$SLURM_ARRAY_TASK_ID" --n-shards "$N_SHARDS" ${LIMIT:+--limit "$LIMIT"} \
    --out-dir "$OUT" --resolution "$RES" --eta "$ETA" --km "$KM" --dt "$DT" \
    --k-split "$KSPLIT" --n-split "$NSPLIT" --terrain-filter-iter "$TERRAIN" \
    --hours "$HOURS" --d-con "$DCON" --d-con-nh-closure "$DCLOSE" --plevs-hpa $PLEVS \
    ${CONSV_FLAGS:?set the energy-fixer flags, see the header} \
    --delta-t-k "${DELTA_T_K:?set DELTA_T_K (0 = unshifted ERA5)}"
