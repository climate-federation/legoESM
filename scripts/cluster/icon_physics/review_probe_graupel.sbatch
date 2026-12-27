#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=icon_gr_review
#SBATCH --output=/burg/glab/users/pg2328/_icon_oracle_build/port_logs/review-%j.out
#
# Review measurements for the ICON graupel port (port/review_probe.py).
#   sbatch --export=ALL,EXPECT_SHA=$(git -C <wt> rev-parse HEAD)[,ONLY=a,b] review_probe_graupel.sbatch
set -euo pipefail
WT=/burg-archive/glab/users/pg2328/_icon_phys_wt
B=/burg/glab/users/pg2328/_icon_oracle_build
PV=$WT/.physics-validator/icon_oracle/graupel_1mom
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain -- "$PV" packages tests/atmosphere/microphysics)" ] || { echo "tracked files dirty"; exit 2; }
export PYTHONPATH="$WT/src:$(ls -d $WT/packages/*/ | sed 's:/$::' | tr '\n' ':')$WT"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
echo "node $(hostname) sha $EXPECT_SHA only ${ONLY:-all}"
cd "$B"
$PY "$PV/port/review_probe.py" "$PV/banked/fixtures" --lib "$B/build/oracle/liboracle.so" \
  --input "$B/data/input-data.nc" ${ONLY:+--only "$ONLY"}
echo "REVIEW_PROBE_EXIT $?"
