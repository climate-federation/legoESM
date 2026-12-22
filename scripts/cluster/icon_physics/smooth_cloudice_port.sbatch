#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --job-name=icon_ci_smooth
#SBATCH --output=/burg/glab/users/pg2328/_icon_1mom_build/logs/cloudice-smooth-%j.out

set -euo pipefail
WT=/burg-archive/glab/users/pg2328/_icon_1mom_wt
B=/burg/glab/users/pg2328/_icon_1mom_build/cloudice
PV=$WT/.physics-validator/icon_oracle/cloudice_1mom
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
OUT=$B/smooth/${SLURM_JOB_ID:-manual}
mkdir -p "$OUT"
cd "$OUT"
export PYTHONPATH="$WT/src:$(printf '%s:' "$WT"/packages/*/)$WT"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$OUT"

case ${STAGE:-measure} in
  measure)
    "$PY" "$PV/port/smooth_gaps.py" "$PV/banked/fixtures" \
      --write "$OUT/icon_cloudice_smooth_gaps.json"
    ;;
  test)
    "$PY" -m pytest -q -p no:cacheprovider --basetemp="$OUT/pytest" \
      "$WT"/tests/atmosphere/microphysics/unit/test_icon_cloudice*.py
    ;;
  *)
    printf 'Unknown STAGE %s\n' "$STAGE" >&2
    exit 2
    ;;
esac
