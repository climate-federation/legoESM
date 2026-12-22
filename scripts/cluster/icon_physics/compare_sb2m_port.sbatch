#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --job-name=icon_sb2m_port
#SBATCH --output=/burg/glab/users/pg2328/_icon_oracle_build/sb2m/logs/port-%j.out
#
# Compare the JAX ICON 2-mom port with the banked compiled-oracle fixtures
# (CLAUDE.md RULE 6).  sbatch --export=ALL,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) compare_sb2m_port.sbatch
#   A  default path (XLA exp/log/pow/tanh, default ISA)   -> gap only
#   B  glibc hooks + SSE4_2 ISA cap + algsimp off         -> expected bitwise
#   C  glibc hooks + SSE4_2, algsimp ON (control)         -> shows the compare can fail
#   D  B with autoconversion au_k1 x (1+2^-50)           -> must NOT be bitwise
#   F  B with one S2 coefficient moved by 1 ulp (vote V27) -> must NOT be bitwise
#   G  B with c3ies x (1+2^-50) in the S3 ice processes only (vote V56) -> an S3 process
#      fixture must NOT be bitwise
#   H  B with pi4 x (1+2^-50) in the S4 processes only (vote V69) -> an S4 process fixture
#      must NOT be bitwise
#   I  B with the snow coeff_alfa_q x (1+2^-50) in the S5 sedimentation velocity (vote V77)
#      -> a whole-call ice fixture must NOT be bitwise
#   S  smooth default (RULE 5, stage S6): per-column gaps vs the hard limit -> recorded, not gated
#      here (asserted by test_icon_2mom_smooth.py)
#   E  pytest: new tests + guardrail ratchets
set -euo pipefail
F_B="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
WT=/burg-archive/glab/users/pg2328/_icon_sb2m_wt
PV=$WT/.physics-validator/icon_oracle/sb2m
PORT=packages/atmosphere/legoesm/atmosphere/physics/microphysics
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain -- "$PV" "$WT/$PORT" "$WT/tests/atmosphere/microphysics/unit")" ] || { echo "port files dirty"; exit 2; }
export PYTHONPATH="$WT/src:$(ls -d $WT/packages/*/ | sed 's:/$::' | tr '\n' ':')$WT"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
echo "node $(hostname) $(lscpu | grep 'Model name' | sed 's/.*: *//') sha $EXPECT_SHA $(ldd --version | head -1)"
FX=$PV/banked/fixtures
C=$PV/port/compare_port.py
echo "== A default path"; $PY "$C" "$FX" || echo "A rc=$?"
echo "== B glibc + SSE4_2 + no algsimp"; rcB=0; XLA_FLAGS="$F_B" $PY "$C" "$FX" --libm || rcB=$?; echo "B rc=$rcB"
echo "== C glibc + SSE4_2, algsimp on"; XLA_FLAGS=--xla_cpu_max_isa=SSE4_2 $PY "$C" "$FX" --libm || echo "C rc=$?"
TMPDIR_F=$(mktemp -d)
echo "== D mutant"; rcD=0; XLA_FLAGS="$F_B" $PY -c "
import sys; sys.argv=['x','$FX','--libm']; sys.path.insert(0,'$PV/port')
import compare_port
m = compare_port.m
orig = m._autoconversion_sb
def mut(c, dt, rhocld, qc, nc, qr, nr, *a, **kw):
    c = dict(c); c['au_k1'] = c['au_k1'] * (1.0 + 2.0**-50)
    return orig(c, dt, rhocld, qc, nc, qr, nr, *a, **kw)
m._autoconversion_sb = mut
sys.exit(compare_port.main())" > "$TMPDIR_F/d.log" 2>&1 || rcD=$?
grep -E "RESULT (proc proc_1_autoconversionSB|port-vs)" "$TMPDIR_F/d.log" || true
grep -qE "^RESULT proc proc_1_autoconversionSB.*cells differ" "$TMPDIR_F/d.log" || rcD=99
echo "D rc=$rcD"
echo "== F S2 1-ulp mutant"; rcF=0; XLA_FLAGS="$F_B" $PY -c "
import sys; sys.argv=['x','$FX','--libm']; sys.path.insert(0,'$PV/port')
import numpy as np, compare_port
orig = compare_port.s2_port_values
def mut():
    d = orig(); k = 'gsc_delta_q_ab'
    d['s2_coefficients'][k] = np.nextafter(d['s2_coefficients'][k], np.inf)
    return d
compare_port.s2_port_values = mut
sys.exit(compare_port.main())" > "$TMPDIR_F/f.log" 2>&1 || rcF=$?
grep -E "RESULT (s2_coefficients|port-vs)" "$TMPDIR_F/f.log" || true
grep -qE "^RESULT s2_coefficients: [0-9]+/[0-9]+ bitwise differ " "$TMPDIR_F/f.log" || rcF=99
echo "F rc=$rcF"
echo "== G S3 mutant (c3ies x (1+2^-50))"; rcG=0; XLA_FLAGS="$F_B" $PY -c "
import sys; sys.argv=['x','$FX','--libm']; sys.path.insert(0,'$PV/port')
import compare_port
orig = compare_port.proc3
def mut(pid, c, g, dt):
    c = dict(c); c['c3ies'] = c['c3ies'] * (1.0 + 2.0**-50)
    return orig(pid, c, g, dt)
compare_port.proc3 = mut
compare_port._PROC3_JIT = compare_port.jax.jit(mut, static_argnums=0)
sys.exit(compare_port.main())" > "$TMPDIR_F/g.log" 2>&1 || rcG=$?
grep -E "RESULT (proc proc_(1[1-9]|20)_|port-vs)" "$TMPDIR_F/g.log" || true; echo "G rc=$rcG"
grep -qE "RESULT proc proc_(1[1-9]|20)_.*cells differ" "$TMPDIR_F/g.log" || rcG=99
echo "== H S4 mutant (pi4 x (1+2^-50))"; rcH=0; XLA_FLAGS="$F_B" $PY -c "
import sys; sys.argv=['x','$FX','--libm']; sys.path.insert(0,'$PV/port')
import compare_port
orig = compare_port.proc4
def mut(pid, c, g, dt):
    c = dict(c); c['pi4'] = c['pi4'] * (1.0 + 2.0**-50)
    return orig(pid, c, g, dt)
compare_port.proc4 = mut
compare_port._PROC4_JIT = compare_port.jax.jit(mut, static_argnums=0)
sys.exit(compare_port.main())" > "$TMPDIR_F/h.log" 2>&1 || rcH=$?
grep -E "RESULT (proc proc_(2[1-9]|3[0-6])_|port-vs)" "$TMPDIR_F/h.log" || true; echo "H rc=$rcH"
grep -qE "RESULT proc proc_(2[1-9]|3[0-6])_.*cells differ" "$TMPDIR_F/h.log" || rcH=99
echo "== I S5 mutant (snow alfa_q x (1+2^-50))"; rcI=0; XLA_FLAGS="$F_B" $PY -c "
import sys; sys.argv=['x','$FX','--libm']; sys.path.insert(0,'$PV/port')
import compare_port
m = compare_port.m
orig = m._sedi_vel_sphere
def mut(c, sp, q, n, rhocorr, *a, **kw):
    if sp == 'snow':
        c = dict(c); c['snow_alfa_q'] = c['snow_alfa_q'] * (1.0 + 2.0**-50)
    return orig(c, sp, q, n, rhocorr, *a, **kw)
m._sedi_vel_sphere = mut
sys.exit(compare_port.main())" > "$TMPDIR_F/i.log" 2>&1 || rcI=$?
grep -E "RESULT (whole call|port-vs)" "$TMPDIR_F/i.log" || true; echo "I rc=$rcI"
grep -qE "RESULT whole call mcrph_ice_.*cells differ" "$TMPDIR_F/i.log" || rcI=99
echo "== S smooth-default gaps"; $PY "$PV/port/smooth_gaps.py" "$FX" ${GAPS_OUT:+--write "$GAPS_OUT"} || echo "S rc=$?"
echo "== E pytest: new tests + guardrail ratchets"
cd "$WT"; rcE=0
$PY -m pytest -q -p no:cacheprovider tests/atmosphere/microphysics/unit/test_icon_2mom.py \
  tests/atmosphere/microphysics/unit/test_icon_2mom_smooth.py 2>&1 | tail -15 || rcE=$?
# ratchets: recorded, not gated here (pre-existing failures in files this branch does not touch)
$PY -m pytest -q -p no:cacheprovider tests/test_no_hardcoded_constants.py tests/test_physics_contracts.py \
  tests/test_no_inline_physics_coeffs.py tests/test_no_private_cross_imports.py tests/test_param_specs.py \
  tests/unit/test_param_collector.py 2>&1 | grep -E "^FAILED|passed|failed" || true
[ "$rcE" = 0 ] || { echo "GATE FAILED: test_icon_2mom rc=$rcE"; exit 1; }
[ "$rcB" = 0 ] || { echo "GATE FAILED: bitwise lane B rc=$rcB"; exit 1; }
[ "$rcD" = 4 ] || { echo "GATE FAILED: mutant lane D rc=$rcD (expected 4 = caught in autoconversion)"; exit 1; }
[ "$rcF" = 4 ] || { echo "GATE FAILED: S2 mutant lane F rc=$rcF (expected 4 = caught in s2_coefficients)"; exit 1; }
[ "$rcG" = 4 ] || { echo "GATE FAILED: S3 mutant lane G rc=$rcG (expected 4 = caught in an S3 process)"; exit 1; }
[ "$rcH" = 4 ] || { echo "GATE FAILED: S4 mutant lane H rc=$rcH (expected 4 = caught in an S4 process)"; exit 1; }
[ "$rcI" = 4 ] || { echo "GATE FAILED: S5 mutant lane I rc=$rcI (expected 4 = caught in a whole-call ice fixture)"; exit 1; }
echo PORT_JOB_DONE
