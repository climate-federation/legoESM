#!/bin/bash
# Runs when the last segment of a cycle has ended, well or not (afterany): checks and
# records the cycle, then submits the next one with its own controller.
# See docs/land/gcb2026_trendy_spinup_loop.md for the first command.
set -euo pipefail
: "${SLURM_JOB_ID:?run this driver in a SLURM allocation}"
: "${REPO:?set REPO to the reviewed checkout}"
: "${SPINUP_ROOT:?set SPINUP_ROOT to the directory containing the cycles}"
: "${CYCLE:?set CYCLE to the cycle to check}"
: "${MAX_CYCLE:?set an explicit maximum cycle number}"
: "${LOOP_SBATCH_ARGS:?set explicit follow-up sbatch resource arguments}"
export PY="${PY:-/work/bb1596/b381103/diffESM/venv_gcb2026/bin/python}"
cd "${REPO}"
export PYTHONPATH="${REPO}:${REPO}/src:${REPO}/packages/core:${REPO}/packages/land:${REPO}/packages/atmosphere:${REPO}/packages/coupler:${REPO}/packages/tools:${REPO}/packages/ml:${REPO}/packages/ocean:${REPO}/packages/ice${PYTHONPATH:+:${PYTHONPATH}}"
export JAX_ENABLE_X64=1
export JAX_PLATFORMS=cpu
# One controller per root. Refuse concurrent controllers instead of queueing a
# second hand-off which could resubmit the same next cycle.
exec 9>"${SPINUP_ROOT}/.spinup_loop.lock"
flock -n 9 || { echo 'FAIL: another spin-up controller holds the root lock' >&2; exit 1; }
# Preserve the best recovery pointer even if a duplicate directory, mkdir, or
# partial sbatch failure stops the hand-off after scoring. Install only while
# holding the root lock, so the failure reporter cannot race another controller.
checked_cycle="${CYCLE}"
record_failure() {
  result=$?
  if (( result != 0 )); then
    "${PY}" -u scripts/validate/trendy_spinup_acceptance.py \
      --root "${SPINUP_ROOT}" --cycle "${checked_cycle}" --max-cycle "${MAX_CYCLE}" \
      --failure "controller hand-off failed (exit ${result}); inspect submission receipts" || true
  fi
}
trap record_failure EXIT
[[ "${CYCLE}" =~ ^[1-9][0-9]*$ ]] || { echo 'FAIL: invalid CYCLE' >&2; exit 1; }
if [[ -e "${SPINUP_ROOT}/cycle$((CYCLE + 1))" ]]; then
  echo 'FAIL: next cycle already exists; inspect prior submissions before retrying' >&2
  exit 1
fi
set +e
"${PY}" -u scripts/validate/trendy_spinup_acceptance.py \
  --root "${SPINUP_ROOT}" --cycle "${CYCLE}" --max-cycle "${MAX_CYCLE}" \
  --drift-method cycle-means
status=$?
set -e
case "${status}" in
  0) exit 0 ;;
  3) ;;  # valid physical cycle, next restart recorded, continue
  *) echo "FAIL: cycle ${CYCLE} check/reset stopped the loop (${status})" >&2; exit "${status}" ;;
esac
next=$((CYCLE + 1))
next_dir="${SPINUP_ROOT}/cycle${next}"
# mkdir is also the persistent submission guard. A partial sbatch failure leaves
# the directory in place and FAILS; operator must inspect queued jobs to recover.
mkdir "${next_dir}" || { echo "FAIL: ${next_dir} already exists; inspect prior submissions" >&2; exit 1; }
export CYCLE_DIR="${next_dir}"
read -r RESTART < "${SPINUP_ROOT}/cycle${CYCLE}/next_restart.txt"
export RESTART
export FINAL_JOB_FILE="${next_dir}/final_segment_job_id"
# CPU selection is only for this check/reset. Integrations use the unchanged
# GPU wrapper and must not inherit JAX_PLATFORMS=cpu.
unset JAX_PLATFORMS
bash scripts/cluster/gcb2026/trendy_spinup_cycle.sh
read -r last < "${FINAL_JOB_FILE}"
[[ "${last}" =~ ^[0-9]+$ ]] || { echo 'FAIL: invalid terminal segment job ID' >&2; exit 1; }
export CYCLE="${next}"
# Retain this driver's actual resource request on every follow-up. The submitter
# supplies LOOP_SBATCH_ARGS once, identically for the first driver and successors.
# Intentional word splitting: this variable contains sbatch options, no shell eval.
# Clear the parent allocation's SLURM environment before exporting to the follow-up.
for v in $(compgen -e | grep '^SLURM_'); do unset "$v"; done
followup=$(sbatch --parsable ${LOOP_SBATCH_ARGS} --dependency="afterany:${last}" \
  --export=ALL --output="${next_dir}/loop-%j.out" \
  "${REPO}/scripts/cluster/gcb2026/trendy_spinup_loop.sbatch")
printf '%s\n' "${followup}" > "${next_dir}/followup_job_id"
echo "cycle ${next}: terminal segment ${last}; controller ${followup}"
