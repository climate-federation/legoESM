#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --job-name=icon_gr_mutants
#SBATCH --output=/burg/glab/users/pg2328/_icon_oracle_build/port_logs/mutants-%j.out
#
# Non-vacuity of the tests added for the codex/GLM review: each mutant reverts one
# fix (or disables one checked property) in a throwaway worktree at EXPECT_SHA and
# runs the test that should catch it.  Expected line per mutant: "test FAILED".
# The same -k selection must first pass on the unedited commit (>= 1 test
# selected), else the mutant is VOID (review round 3, C10, vote V26).  A kill counts only when
# pytest exits 1 with "N failed" AND an assertion failure in its log (an exception raised by
# the mutation is reported as ERROR, not a kill); VOID, ERROR, NOT CAUGHT, a missing edit
# anchor or a failed worktree make the job exit 1 (review round 4, codex 7 / GLM C).
#   sbatch --export=ALL,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) mutants_graupel_review.sbatch
set -uo pipefail
WT=/burg-archive/glab/users/pg2328/_icon_phys_wt
B=/burg/glab/users/pg2328/_icon_oracle_build
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
MOD=packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_graupel.py
T1=tests/atmosphere/microphysics/unit/test_icon_graupel.py
T2=tests/atmosphere/microphysics/unit/test_icon_graupel_smooth.py
SWITCH=packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_switches.py
MUTANT_TIMEOUT=1800  # seconds per baseline / mutant pytest invocation
BAD=0
run_tests() {
  timeout --kill-after=10s "$MUTANT_TIMEOUT" "$PY" -m pytest -q --tb=short -p no:cacheprovider "$1" -k "$2"
}
mutant_outcome() {
  local rc=$1 log=$2
  # In pytest --tb=short, exception headlines use E + three spaces; NumPy
  # ACTUAL/DESIRED diagnostics are indented further. Consume the full pipeline
  # (no grep -q) so pipefail cannot hide an exception behind SIGPIPE.
  if [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; then echo TIMEOUT
  elif [ "$rc" -eq 0 ]; then echo SURVIVED
  elif [ "$rc" -eq 1 ] && tail -1 "$log" | grep -qE '[0-9]+ failed' &&
       ! tail -1 "$log" | grep -qE '[0-9]+ errors?' &&
       ! grep -E '^E   [[:alnum:]_.]+(:|$)' "$log" | grep -Ev '^E +(AssertionError(:|$)|Failed: DID NOT RAISE)' >/dev/null &&
       grep -qE '^E +(AssertionError|assert |Failed: DID NOT RAISE)' "$log"; then echo KILLED
  else echo ERROR; fi
}
mutant() {  # mutant <name> <test file> <-k expr> <python edit script>
  local name=$1 tf=$2 k=$3 edit=$4 M=$B/mut/$1
  LAST_OUTCOME=VOID
  rm -rf "$M" "$M.log" "$M.base.log"; git -C "$WT" worktree remove --force "$M" 2>/dev/null; git -C "$WT" worktree prune
  git -C "$WT" worktree add -q --detach "$M" "$EXPECT_SHA" || { echo "MUTANT $name: worktree failed"; BAD=$((BAD+1)); return; }
  local log=$M.log pp="$M/src:$(ls -d $M/packages/*/ | sed 's:/$::' | tr '\n' ':')$M"
  (cd "$M" && PYTHONPATH="$pp" run_tests "$tf" "$k" > "$M.base.log" 2>&1)
  local brc=$?
  if [ $brc -ne 0 ] || ! tail -1 "$M.base.log" | grep -qE '[0-9]+ passed'; then
    LAST_OUTCOME=VOID
    echo "MUTANT $name [$k]: VOID, unedited baseline rc=$brc; $(tail -1 "$M.base.log")"
    git -C "$WT" worktree remove --force "$M"; BAD=$((BAD+1)); return
  fi
  (cd "$M" && $PY -c "$edit") || { echo "MUTANT $name: edit anchor missing"; git -C "$WT" worktree remove --force "$M"; BAD=$((BAD+1)); return; }
  (cd "$M" && PYTHONPATH="$pp" run_tests "$tf" "$k" > "$log" 2>&1)
  local rc=$?
  LAST_OUTCOME=$(mutant_outcome "$rc" "$log")
  if [ "$LAST_OUTCOME" = KILLED ]; then
    echo "MUTANT $name [$k]: test FAILED (non-vacuous); $(tail -1 "$log")"
  else
    echo "MUTANT $name [$k]: $LAST_OUTCOME rc=$rc; $(tail -1 "$log")"
    BAD=$((BAD+1))
  fi
  git -C "$WT" worktree remove --force "$M"
}
sub() {  # python one-liner replacing exactly one occurrence of $2 by $3 in file $1
  printf 'import pathlib;p=pathlib.Path(%s);s=p.read_text();a=%s;assert s.count(a)==1,a;p.write_text(s.replace(a,%s))' "$1" "$2" "$3"
}
if [ -n "${CTRL:-}" ]; then  # expected ERROR, survivor, and assertion kill
CONTROL_BAD=0
mutant C1_exception_not_assertion $T2 cold_warm_deposition "$(sub "'$MOD'" "'def _cold_warm_dep(l4, t_le_t0, mw, evm, dep_cold, dep_melt, dep_evap):\n'" "'def _cold_warm_dep(l4, t_le_t0, mw, evm, dep_cold, dep_melt, dep_evap):\n    raise RuntimeError(\"ctrl\")\n'")"
[ "$LAST_OUTCOME" = ERROR ] || CONTROL_BAD=$((CONTROL_BAD+1))
mutant C2_noop_survives $T2 cold_warm_deposition "$(sub "'$MOD'" "'# --- elementwise primitives'" "'# --- elementwise  primitives'")"
[ "$LAST_OUTCOME" = SURVIVED ] || CONTROL_BAD=$((CONTROL_BAD+1))
mutant C3_assertion_killed $T2 cold_warm_deposition "$(sub "'$MOD'" "'    return _w(l4, _w(t_le_t0, dep_cold, _w(mw, _w(evm, dep_melt, zero), dep_evap)), zero)'" "'    return zero'")"
[ "$LAST_OUTCOME" = KILLED ] || CONTROL_BAD=$((CONTROL_BAD+1))
echo "MUTANTS_DONE bad=$BAD (expected 2), control_bad=$CONTROL_BAD"; [ $BAD -eq 2 ] && [ $CONTROL_BAD -eq 0 ]; exit $?
fi
if [ -n "${R4:-}" ]; then  # round 4 (codex + GLM review of 3bad640c36..26d2430087): one mutant per fix / new test
mutant M25_revert_n0_c1 $T2 rain_n0_multiplier_gradient "$(sub "'$MOD'" "'1.0 - sw.min(1.0 - factor, 1.0 - sw.min(1.0, x)))'" "'_fmin(1.0, sw.max(factor, sw.min(1.0, x))))'")"
mutant M26_revert_dtype_guard $T2 mixed_float_dtypes "$(sub "'$MOD'" "'    if mixed:\n'" "'    if False:\n'")"
mutant M27_revert_conversion_gate_only $T2 while_shedding "$(sub "'$MOD'" "'_and(warm3, _not(t_ge_t0), qc_ge_qc0)'" "'_and(warm3, _not(_and(warm3, t_ge_t0)), qc_ge_qc0)'")"
mutant M28_revert_riming_gates_only $T2 while_shedding "$(sub "'$MOD'" "'    sshed = w(t_ge_t0, srim + srim2, zero)\n    srim, srim2 = w(t_ge_t0, zero, srim), w(t_ge_t0, zero, srim2)'" "'    shed = _and(warm3, t_ge_t0)\n    sshed = w(shed, srim + srim2, zero)\n    srim, srim2 = w(shed, zero, srim), w(shed, zero, srim2)'")"
mutant M19r_revert_cold_warm_nesting $T2 cold_warm_deposition "$(sub "'$MOD'" "'    return _w(l4, _w(t_le_t0, dep_cold, _w(mw, _w(evm, dep_melt, zero), dep_evap)), zero)'" "'    warm = _and(l4, _not(t_le_t0))\n    return _w(_and(l4, t_le_t0), dep_cold, _w(_and(warm, mw), _w(evm, dep_melt, zero), _w(warm, dep_evap, zero)))'")"
# a nesting the former single (1, 0.5, 1, 1) point could not see: evaporation also gated by NOT evm
mutant M29_evap_gated_by_evm $T2 cold_warm_deposition "$(sub "'$MOD'" "'_w(mw, _w(evm, dep_melt, zero), dep_evap)'" "'_w(mw, _w(evm, dep_melt, zero), _w(evm, zero, dep_evap))'")"
# forward-identical, a small diagnostic's derivative zeroed: only the per-array FD normalisation can see it
mutant M30_prs_grad_zeroed $T2 "gradients_at_the_default and comparison" "$(sub "'$MOD'" "'    prs = 0.5 * (rhog * qsg * zvzs + zpks)'" "'    prs = jax.lax.stop_gradient(0.5 * (rhog * qsg * zvzs + zpks))'")"
# the former relative presence band (0.01 of max(floor, zqmin)) at the new field value 1e-9
mutant M31_presence_relative_band $T2 "default_gap_per_column and presence and base" "$(sub "'$SWITCH'" "'q - floor, 1.0)'" "'q - floor, 1e7 * jnp.maximum(floor, 1e-15))'")"
# a float32-only 1e-3 error in the fall-speed implicit factor: only the f32-vs-f64 bound sees it
mutant M32_float32_drift $T2 float32_state "$(sub "'$MOD'" "'    zdtdh = 0.5 * zdt / x[\"dz\"]\n'" "'    zdtdh = 0.5 * zdt / x[\"dz\"] * (1.001 if x[\"dz\"].dtype == jnp.float32 else 1.0)\n'")"
echo "MUTANTS_DONE bad=$BAD"; [ $BAD -eq 0 ]; exit $?
fi
if [ -n "${R3:-}" ]; then  # round 3 (codex review of 3bad640c36): one mutant per fix
mutant M18_revert_dtype $T2 float32_state "$(sub "'$SWITCH'" "'    return jnp.result_type(*fl) if fl else None'" "'    return None'")"
mutant M19_revert_cold_warm_nesting $T2 cold_warm_deposition "$(sub "'$MOD'" "'    return _w(l4, _w(t_le_t0, dep_cold, _w(mw, _w(evm, dep_melt, zero), dep_evap)), zero)'" "'    warm = _and(l4, _not(t_le_t0))\n    return _w(_and(l4, t_le_t0), dep_cold, _w(_and(warm, mw), _w(evm, dep_melt, zero), _w(warm, dep_evap, zero)))'")"
mutant M20_revert_shed_exclusive $T2 while_shedding "$(sub "'$MOD'" "'    sshed = w(t_ge_t0, srim + srim2, zero)\n    srim, srim2 = w(t_ge_t0, zero, srim), w(t_ge_t0, zero, srim2)'" "'    shed = _and(warm3, t_ge_t0)\n    sshed = w(shed, srim + srim2, zero)\n    srim, srim2 = w(shed, zero, srim), w(shed, zero, srim2)'");$(sub "'$MOD'" "'_and(warm3, _not(t_ge_t0), qc_ge_qc0)'" "'_and(warm3, _not(shed), qc_ge_qc0)'")"
mutant M21_revert_n0_cap $T2 never_above_one "$(sub "'$MOD'" "'    return jnp.where(factor >= 1.0, 1.0, 1.0 - sw.min(1.0 - factor, 1.0 - sw.min(1.0, x)))'" "'    return sw.max(factor, sw.min(1.0, x))'")"
mutant M22_revert_ddt_tie $T2 ddt_tend_zero_tie "$(sub "'$MOD'" "'            tend = _fmax(dq, lo) if'" "'            tend = _fmax(lo, dq) if'")"
# forward-identical, diagnostic derivative zeroed: only the diagnostics in the FD check can catch it
mutant M23_diag_grad_zeroed $T2 "gradients_at_the_default and presence" "$(sub "'$MOD'" "'.at[cs, ks].set(tend)'" "'.at[cs, ks].set(jax.lax.stop_gradient(tend))'")"
mutant M24_diag_grad_zeroed_convergence $T2 "gradients_at_the_default and comparison" "$(sub "'$MOD'" "'.at[cs, ks].set(tend)'" "'.at[cs, ks].set(jax.lax.stop_gradient(tend))'")"
echo "MUTANTS_DONE bad=$BAD"; [ $BAD -eq 0 ]; exit $?
fi
if [ -n "${R2:-}" ]; then  # round 2 (codex review of 38057edc3e): one mutant per fix
mutant M11_revert_flag_structure $T1 flag_mismatch_raises_under_jit "$(sub "'$MOD'" "'(\"rain_n0_variable\" in coefs) != bool(lvariable_rain_n0)'" "'False'")"
mutant M12_revert_empty_k_flux_reset $T1 empty_range "$(sub "'$MOD'" "'    if k_start >= nlev:      # ICON still'" "'    if k_start >= nlev:\n        return f\n    if False:      # ICON still'")"
mutant M13_revert_qnc3d_optional $T1 qnc3d_optional "$(sub "'$MOD'" "'+ ((\"qnc3d\",) if use3dcdnc else ())'" "'+ (\"qnc3d\",)'")"
mutant M14_revert_n0_multiplier $T2 rain_n0_multiplier "$(sub "'$MOD'" "'    if sw.w[\"limiter_rel_width\"] == 0:\n        return sw.min(1.0'" "'    if True:\n        return sw.min(1.0'")"
mutant M15_revert_snow_cap_blend $T2 snow_deposition "$(sub "'$MOD'" "'    return sw.min(ssdep, sw.pos(_fmax(cap, 0.0), cap, jnp.abs(zsvmax) + jnp.abs(zsvidep)))'" "'    return _w(sw.gt(\"comparison_rel_width\", ssdep > 0.0, ssdep, 1e-3), sw.min(ssdep, cap), ssdep)'")"
mutant M16_revert_zero_band_passthrough $T2 zero_species "$(sub "'$SWITCH'" "'    return jnp.where(scale == 0.0, x, p) if sw.w[\"positive_part_rel_width\"] > 0 else p'" "'    return p'");$(sub "'$MOD'" "'        return jnp.where(q == 0.0, q, _fmax(0.0, q)) if sw.w[\"positive_part_rel_width\"] > 0 else _fmax(0.0, q)'" "'        return _fmax(0.0, q)'")"
mutant M17_revert_sedimentation_tie $T2 zero_species "$(sub "'$SWITCH'" "'    return jnp.where(jnp.abs(a) + jnp.abs(b) == 0.0, a, m)'" "'    return m'")"
echo "MUTANTS_DONE bad=$BAD"; [ $BAD -eq 0 ]; exit $?
fi
[ -n "${ONLY_M:-}" ] || {
mutant M5_revert_G1 $T2 tiny_cloud_water "$(sub "'$MOD'" "'ok = (qcr > 0.0) & _on(sb)'" "'ok = qcr > 0.0'")"
mutant M6_revert_G2 $T2 tiny_cloud_water "$(sub "'$MOD'" "'okd = (den > 0.0) & _on(llqc)'" "'okd = den > 0.0'")"
}
mutant M7_revert_empty_noop $T1 empty_range "$(sub "'$MOD'" "'if iv_start >= iv_end:'" "'if False:'")"
mutant M8_revert_flag_check $T1 flag_mismatch "$(sub "'$MOD'" "'(\"rain_n0_variable\" in coefs) != bool(lvariable_rain_n0)'" "'False'")"
mutant M9_cold_warm_band $T2 "all_default and base" "$(sub "'$SWITCH'" "'        return self.le(\"temperature_width_K\", hard, x, 1.0)'" "'        return self.le(\"temperature_width_K\", hard, x, 2.0)'")"
# presence smoothing made hard inside the default; check_grads removed so only the new VJP assertion can fail
[ -n "${ONLY_M:-}" ] || mutant M10_presence_inert $T2 "gradients_at_the_default and presence" "$(sub "'$SWITCH'" "'        return self.gt(\"presence_width\", hard, q - floor, 1.0)'" "'        return hard'");$(sub "'$T2'" "'    check_grads(f, (u,), order=1'" "'    0 and check_grads(f, (u,), order=1'")"
echo "MUTANTS_DONE bad=$BAD"
[ $BAD -eq 0 ]
