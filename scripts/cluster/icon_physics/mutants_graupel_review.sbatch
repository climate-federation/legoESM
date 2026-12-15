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
mutant() {  # mutant <name> <test file> <-k expr> <python edit script>
  local name=$1 tf=$2 k=$3 edit=$4 M=$B/mut/$1
  rm -rf "$M"; git -C "$WT" worktree remove --force "$M" 2>/dev/null; git -C "$WT" worktree prune
  git -C "$WT" worktree add -q --detach "$M" "$EXPECT_SHA" || { echo "MUTANT $name: worktree failed"; return; }
  (cd "$M" && $PY -c "$edit") || { echo "MUTANT $name: edit anchor missing"; return; }
  local log=$M.log
  (cd "$M" && PYTHONPATH="$M/src:$(ls -d $M/packages/*/ | sed 's:/$::' | tr '\n' ':')$M" \
     $PY -m pytest -q -p no:cacheprovider "$tf" -k "$k" > "$log" 2>&1)
  local rc=$?
  if [ $rc -eq 1 ]; then echo "MUTANT $name [$k]: test FAILED (non-vacuous); $(grep -m1 -E '^E .*(Error|assert|carries)' "$log")"
  else echo "MUTANT $name [$k]: rc=$rc NOT CAUGHT; $(tail -1 "$log")"; fi
  git -C "$WT" worktree remove --force "$M"
}
sub() {  # python one-liner replacing exactly one occurrence of $2 by $3 in file $1
  printf 'import pathlib;p=pathlib.Path(%s);s=p.read_text();a=%s;assert s.count(a)==1,a;p.write_text(s.replace(a,%s))' "$1" "$2" "$3"
}
if [ -n "${R2:-}" ]; then  # round 2 (codex review of 38057edc3e): one mutant per fix
mutant M11_revert_flag_structure $T1 flag_mismatch_raises_under_jit "$(sub "'$MOD'" "'(\"rain_n0_variable\" in coefs) != bool(lvariable_rain_n0)'" "'False'")"
mutant M12_revert_empty_k_flux_reset $T1 empty_range "$(sub "'$MOD'" "'    if k_start >= nlev:      # ICON still'" "'    if k_start >= nlev:\n        return f\n    if False:      # ICON still'")"
mutant M13_revert_qnc3d_optional $T1 qnc3d_optional "$(sub "'$MOD'" "'+ ((\"qnc3d\",) if use3dcdnc else ())'" "'+ (\"qnc3d\",)'")"
mutant M14_revert_n0_multiplier $T2 rain_n0_multiplier "$(sub "'$MOD'" "'    if sw.w[\"limiter_rel_width\"] == 0:\n        return sw.min(1.0'" "'    if True:\n        return sw.min(1.0'")"
mutant M15_revert_snow_cap_blend $T2 snow_deposition "$(sub "'$MOD'" "'    return sw.min(ssdep, sw.pos(_fmax(cap, 0.0), cap, jnp.abs(zsvmax) + jnp.abs(zsvidep)))'" "'    return _w(sw.gt(\"comparison_rel_width\", ssdep > 0.0, ssdep, 1e-3), sw.min(ssdep, cap), ssdep)'")"
mutant M16_revert_zero_band_passthrough $T2 zero_species "$(sub "'$MOD'" "'    return jnp.where(scale == 0.0, x, p) if sw.w[\"positive_part_rel_width\"] > 0 else p'" "'    return p'");$(sub "'$MOD'" "'        return jnp.where(q == 0.0, q, _fmax(0.0, q)) if sw.w[\"positive_part_rel_width\"] > 0 else _fmax(0.0, q)'" "'        return _fmax(0.0, q)'")"
mutant M17_revert_sedimentation_tie $T2 zero_species "$(sub "'$MOD'" "'    return jnp.where(jnp.abs(a) + jnp.abs(b) == 0.0, a, m)'" "'    return m'")"
echo "MUTANTS_DONE"; exit 0
fi
[ -n "${ONLY_M:-}" ] || {
mutant M5_revert_G1 $T2 tiny_cloud_water "$(sub "'$MOD'" "'ok = (qcr > 0.0) & _on(sb)'" "'ok = qcr > 0.0'")"
mutant M6_revert_G2 $T2 tiny_cloud_water "$(sub "'$MOD'" "'okd = (den > 0.0) & _on(llqc)'" "'okd = den > 0.0'")"
}
mutant M7_revert_empty_noop $T1 empty_range "$(sub "'$MOD'" "'if iv_start >= iv_end or k_start >= nlev:'" "'if False:'")"
mutant M8_revert_flag_check $T1 flag_mismatch "$(sub "'$MOD'" "'bool(flag) != bool(lvariable_rain_n0)'" "'False'")"
mutant M9_cold_warm_band $T2 "all_default and base" "$(sub "'$MOD'" "'        return self.le(\"temperature_width_K\", hard, x, 1.0)'" "'        return self.le(\"temperature_width_K\", hard, x, 2.0)'")"
# presence smoothing made hard inside the default; check_grads removed so only the new VJP assertion can fail
[ -n "${ONLY_M:-}" ] || mutant M10_presence_inert $T2 "gradients_at_the_default and presence" "$(sub "'$MOD'" "'        return self.gt(\"presence_rel_width\", hard, q - floor, jnp.maximum(floor, zqmin))'" "'        return hard'");$(sub "'$T2'" "'    check_grads(f, (u,), order=1'" "'    0 and check_grads(f, (u,), order=1'")"
echo "MUTANTS_DONE"
