#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --job-name=icon_ci_port
#SBATCH --output=/burg/glab/users/pg2328/_icon_1mom_build/logs/cloudice-port-%j.out

set -euo pipefail
WT=/burg-archive/glab/users/pg2328/_icon_1mom_wt
B=/burg/glab/users/pg2328/_icon_1mom_build/cloudice
PV=$WT/.physics-validator/icon_oracle/cloudice_1mom
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
OUT=$B/compare/${SLURM_JOB_ID:-manual}
mkdir -p "$OUT"
cd "$OUT"
export PYTHONPATH="$WT/src:$(printf '%s:' "$WT"/packages/*/)$WT"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$OUT"
export XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'

"$PY" "$PV/port/ftz_control.py" "$PV/banked/fixtures" "$B/build/oracle/liboracle.so" "$OUT"

# The fresh process test checks every fixture and the planted rain-evaporation
# mutation. It retains the strict verdict and checks the R16 range separately.
"$PY" -m pytest -q -p no:cacheprovider --basetemp="$OUT/pytest" \
  "$WT/tests/atmosphere/microphysics/unit/test_icon_cloudice.py" -k compiled_hard_limit
