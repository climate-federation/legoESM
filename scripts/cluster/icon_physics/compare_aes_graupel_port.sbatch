#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --job-name=icon_aes_port
#SBATCH --output=/burg/glab/users/pg2328/_icon_oracle_build/port_logs/aes-port-%j.out
#
# ICON AES graupel port vs the banked compiled-oracle fixtures (CLAUDE.md RULE 6).
# sbatch --export=ALL,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) compare_aes_graupel_port.sbatch
#   A  hard limit, glibc exp/log/pow, SSE4_2, algsimp off  -> expected bitwise
#   B  default widths (RULE 5 gap json, no verdict)
#   C  A with a mutated _pow (x**y -> exp(y log x))        -> must NOT be bitwise
#   D  pytest ($PYTEST_TARGETS; default: NWP graupel refactor regression)
#   E  RULE 5 per-column gaps (port/smooth_gaps.py) -> $OUT json
#   F  cloud_mig KNOWN DIFFERENCE (port/sequence_gap.py) -> $OUT json
set -euo pipefail
F_B="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
WT=${WT:-/burg-archive/glab/users/pg2328/_icon_aes_job}   # pinned job worktree (detached at EXPECT_SHA)
B=/burg/glab/users/pg2328/_icon_oracle_build
PV=$WT/.physics-validator/icon_oracle/aes_muphys
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain -- .physics-validator packages tests)" ] || { echo "tree dirty"; exit 2; }
export PYTHONPATH="$WT/src:$(ls -d $WT/packages/*/ | sed 's:/$::' | tr '\n' ':')$WT"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
echo "node $(hostname) $(lscpu | grep 'Model name' | sed 's/.*: *//') sha $EXPECT_SHA $(ldd --version | head -1)"
OUT=$B/port_out/aes_${SLURM_JOB_ID:-manual}; mkdir -p "$OUT"
FX=$PV/banked/fixtures
cd "$OUT"
echo "== A hard + glibc + SSE4_2 + no algsimp"; XLA_FLAGS="$F_B" $PY "$PV/port/compare_port.py" "$FX" --libm --gap-json "$OUT/hard_gap.json" || { echo "A rc=$? (hard form not bitwise or crashed)"; exit 6; }
echo "== B default widths"; $PY "$PV/port/compare_port.py" "$FX" --widths default --gap-json "$OUT/default_widths_gap.json" || echo "B rc=$?"
echo "== C mutant"; XLA_FLAGS="$F_B" $PY -c "
import sys; sys.argv=['x','$FX','--libm']; sys.path.insert(0,'$PV/port')
import compare_port
from legoesm.atmosphere.physics.microphysics import icon_aes_graupel as ag
h = compare_port.glibc_hook
compare_port.glibc_hook = lambda n, k: (lambda x, y: h('exp',1)(y * h('log',1)(x))) if n == 'pow' else h(n, k)
sys.exit(compare_port.main())" && rc=0 || rc=$?
case $rc in
  4) echo "C rc=4 (mutant not bitwise, expected)" ;;
  0) echo "C MUTANT BITWISE: the control cannot fail"; exit 3 ;;
  *) echo "C MUTANT CRASHED rc=$rc: the control did not run"; exit 5 ;;
esac
echo "== E RULE 5 gaps"; $PY "$PV/port/smooth_gaps.py" "$FX" --write "$OUT/icon_aes_graupel_smooth_gaps.json" | tail -40 || echo "E rc=$?"
echo "== F cloud_mig sequence gap"; $PY "$PV/port/sequence_gap.py" "$FX" --json "$OUT/sequence_gap.json" 2>&1 | grep -E "RESULT|provenance" || echo "F rc=$?"
echo "== D pytest"
cd "$WT" && $PY -m pytest -q -p no:cacheprovider ${PYTEST_TARGETS:-tests/atmosphere/microphysics/unit/test_icon_graupel.py tests/atmosphere/microphysics/unit/test_icon_graupel_smooth.py tests/atmosphere/microphysics/unit/test_icon_graupel_scheme.py} 2>&1 | tail -25
echo AES_PORT_JOB_DONE
