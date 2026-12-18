#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --job-name=icon_gr_port
#SBATCH --output=/burg/glab/users/pg2328/_icon_oracle_build/port_logs/port-%j.out
#
# Compare the JAX ICON graupel port with the banked compiled-oracle fixtures
# (CLAUDE.md RULE 6).  sbatch --export=ALL,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) compare_graupel_port.sbatch
#   A  default path (XLA exp, default ISA)             -> banked gap json
#   B  glibc exp + SSE4_2 ISA cap + algsimp off          -> expected bitwise
#   C  glibc exp + SSE4_2, algsimp ON (control)          -> shows the compare can fail
#   D  B with a mutated _powi4 (operation-order mutant) -> must NOT be bitwise
set -euo pipefail
F_B="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
WT=/burg-archive/glab/users/pg2328/_icon_phys_wt
B=/burg/glab/users/pg2328/_icon_oracle_build
PV=$WT/.physics-validator/icon_oracle/graupel_1mom
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain -- "$PV" packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_graupel.py)" ] || { echo "port files dirty"; exit 2; }
export PYTHONPATH="$WT/src:$(ls -d $WT/packages/*/ | sed 's:/$::' | tr '\n' ':')$WT"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
echo "node $(hostname) $(lscpu | grep 'Model name' | sed 's/.*: *//') sha $EXPECT_SHA $(ldd --version | head -1)"
OUT=$B/port_out/${SLURM_JOB_ID:-manual}; mkdir -p "$OUT"
FX=$PV/banked/fixtures; IN=$B/data/input-data.nc
cd "$OUT"
echo "== A default path"; $PY "$PV/port/compare_port.py" "$FX" --input "$IN" --gap-json "$OUT/default_path_gap.json" || echo "A rc=$?"
echo "== B glibc exp + SSE4_2 + no algsimp"; XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp" $PY "$PV/port/compare_port.py" "$FX" --input "$IN" --libm-exp --gap-json "$OUT/libm_sse42_gap.json" || echo "B rc=$?"
echo "== C glibc exp + SSE4_2, algsimp on"; XLA_FLAGS=--xla_cpu_max_isa=SSE4_2 $PY "$PV/port/compare_port.py" "$FX" --libm-exp || echo "C rc=$?"
echo "== D mutant"; XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp" $PY -c "
import sys; sys.argv=['x','$FX','--libm-exp']; sys.path.insert(0,'$PV/port')
from legoesm.atmosphere.physics.microphysics import icon_graupel as ig
ig._powi4 = lambda x: x * x * x * x
import compare_port; sys.exit(compare_port.main())" || echo "D rc=$?"
echo "== gfortran MIN lowering"
d=$(mktemp -d); echo '== XLA denormal probe'; XLA_FLAGS="$F_B" $PY "$PV/port/xla_denormal_probe.py" 2>&1 | grep RESULT; echo '== XLA division probe'; XLA_FLAGS=--xla_cpu_max_isa=SSE4_2 $PY "$PV/port/xla_division_probe.py" 2>&1 | grep RESULT; XLA_FLAGS="$F_B" $PY "$PV/port/xla_division_probe.py" 2>&1 | grep RESULT
cp "$PV/port/fortran_lowering_probe.f90" "$d/"; (cd "$d" && /usr/bin/gfortran -O0 -ffp-contract=off -fdump-tree-original -c fortran_lowering_probe.f90 && sed -n '/(\*r)\[0\]/,+0p;1,30p' fortran_lowering_probe.f90.*original | grep -A3 -B6 "r)\[0\]")
echo "== E pytest: new tests + guardrail ratchets"
cd "$WT" && $PY -m pytest -q -p no:cacheprovider tests/atmosphere/microphysics/unit/test_icon_graupel.py \
  tests/test_no_hardcoded_constants.py tests/test_physics_contracts.py tests/test_param_specs.py \
  tests/test_no_inline_physics_coeffs.py tests/test_dispatch_hardening.py tests/unit/test_param_collector.py 2>&1 | tail -25
