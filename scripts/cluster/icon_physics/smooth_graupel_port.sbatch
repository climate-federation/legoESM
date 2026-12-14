#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=icon_gr_smooth
#SBATCH --output=/burg/glab/users/pg2328/_icon_oracle_build/port_logs/smooth-%j.out
#
# RULE 5 stage of the ICON graupel port.
#   sbatch --export=ALL,EXPECT_SHA=$(git -C <wt> rev-parse HEAD),STAGE=measure|test smooth_graupel_port.sbatch
#   measure: hard-limit bitwise compare + per-field gaps -> $OUT/icon_graupel_smooth_gaps.json
#   test:    hard-limit bitwise compare + the RULE 5 pytest + ratchets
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
echo "node $(hostname) $(lscpu | grep 'Model name' | sed 's/.*: *//') sha $EXPECT_SHA stage ${STAGE:-measure}"
OUT=$B/port_out/smooth_${SLURM_JOB_ID:-manual}; mkdir -p "$OUT"; cd "$OUT"
FX=$PV/banked/fixtures
echo "== hard limit: glibc exp + SSE4_2 + no algsimp (bitwise)"
XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp" $PY "$PV/port/compare_port.py" "$FX" --libm-exp 2>&1 | grep RESULT || echo "hard rc=$?"
if [ "${STAGE:-measure}" = measure ]; then
  echo "== gaps"; /usr/bin/time -v $PY "$PV/port/smooth_gaps.py" "$FX" --write "$OUT/icon_graupel_smooth_gaps.json" 2>&1 | grep -E "RESULT|Elapsed|Traceback|Error" || echo "gaps rc=$?"
  echo "== smoke"; cd "$WT" && $PY -m pytest -q -p no:cacheprovider -x tests/atmosphere/microphysics/unit/test_icon_graupel_smooth.py -k "literal or end_to_end or eager" -s 2>&1 | tail -30
else
  cd "$WT" && $PY -m pytest -q -p no:cacheprovider -s tests/atmosphere/microphysics/unit/test_icon_graupel_smooth.py \
    tests/atmosphere/microphysics/unit/test_icon_graupel.py tests/test_no_hardcoded_constants.py \
    tests/test_physics_contracts.py tests/test_param_specs.py tests/test_no_inline_physics_coeffs.py \
    tests/test_dispatch_hardening.py 2>&1 | grep -vE "^RESULT gap" | tail -40
fi
