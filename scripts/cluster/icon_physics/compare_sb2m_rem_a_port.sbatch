#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --job-name=icon_sb2m_rem_a_port
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon_2mom-rem-a_build/build/port-rem-a-%j.out
# Submit with EXPECT_SHA set to the rem-a worktree base revision.
set -euo pipefail
WT=/burg-archive/glab/users/pg2328/_icon_2mom-rem-a_wt
PV=$WT/.physics-validator/icon_oracle/sb2m
BUILD=/burg-archive/glab/users/pg2328/_icon_2mom-rem-a_build/build
OUT=$BUILD/port-${SLURM_JOB_ID:-manual}
FX=$PV/banked/fixtures_rem_a
LWF_FX=$PV/banked/fixtures_rem_a_lwf
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
mkdir -p "$OUT/tmp"
export TMPDIR="$OUT/tmp" PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export PYTHONPATH="$WT/src:$(ls -d "$WT"/packages/*/ | sed 's:/$::' | tr '\n' ':')$WT"
export XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'
(cd "$FX" && sha256sum -c ../MANIFEST_rem_a.txt)
(cd "$LWF_FX" && sha256sum -c ../MANIFEST_rem_a_lwf.txt)
"$PY" "$PV/port/compare_port_rem_a.py" "$FX" --lwf-fixtures "$LWF_FX" | tee "$OUT/lane-b.log"
rc=0
"$PY" "$PV/port/compare_port_rem_a.py" "$FX" --mutant > "$OUT/mutant.log" 2>&1 || rc=$?
cat "$OUT/mutant.log"
[ "$rc" = 4 ] && grep -qE '^RESULT proc_accretionKB: [1-9][0-9]* cells differ' "$OUT/mutant.log" ||
  { echo "GATE FAILED: KB accretion mutant rc=$rc"; exit 1; }
echo "RESULT rem-a mutant caught (rc=$rc)"
rc=0
"$PY" "$PV/port/compare_port_rem_a.py" "$FX" --sedi-mutant > "$OUT/sedi-mutant.log" 2>&1 || rc=$?
cat "$OUT/sedi-mutant.log"
[ "$rc" = 4 ] && grep -qE '^RESULT sedi_box_core: [1-9][0-9]* cells differ' "$OUT/sedi-mutant.log" ||
  { echo "GATE FAILED: sedimentation flux-divergence mutant rc=$rc"; exit 1; }
echo "RESULT rem-a sedimentation mutant caught (rc=$rc)"
rc=0
"$PY" "$PV/port/compare_port_rem_a.py" "$FX" --mu-mutant > "$OUT/mu-mutant.log" 2>&1 || rc=$?
cat "$OUT/mu-mutant.log"
[ "$rc" = 4 ] && grep -qE '^RESULT proc_sedi_vel_rain_mu_no_cloud_arg: [1-9][0-9]* cells differ' "$OUT/mu-mutant.log" ||
  { echo "GATE FAILED: rain mu-Dm coefficient mutant rc=$rc"; exit 1; }
echo "RESULT rem-a rain mu-Dm mutant caught (rc=$rc)"
rc=0
"$PY" "$PV/port/compare_port_rem_a.py" "$FX" --lwf-fixtures "$LWF_FX" --lwf-mutant > "$OUT/lwf-mutant.log" 2>&1 || rc=$?
cat "$OUT/lwf-mutant.log"
[ "$rc" = 4 ] && grep -qE '^RESULT lwf_melting_graupel: [1-9][0-9]* cells differ' "$OUT/lwf-mutant.log" ||
  { echo "GATE FAILED: LWF melting-fit coefficient mutant rc=$rc"; exit 1; }
echo "RESULT rem-a LWF melting-fit mutant caught (rc=$rc)"
"$PY" "$PV/port/compare_port.py" "$PV/banked/fixtures" --libm | tee "$OUT/default-lane-b.log"
grep -q '^RESULT port-vs-oracle (libm=True): ALL BITWISE$' "$OUT/default-lane-b.log"
echo "REM_A_PORT_DONE $OUT"
