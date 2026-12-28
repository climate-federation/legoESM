#!/bin/bash
# Submit one GCB2026/TRENDY spin-up cycle (1901-1920 climate at 1700 CO2) as four
# chained 5-year segments (vote N8: 6 h walltime each, afterok) of the offline land
# driver, through the shared LMIP wrapper (scripts/cluster/levante/lmip_land_spinup.sbatch).
#
#   CYCLE_DIR=/work/bb1596/b381103/diffESM/data/gcb2026/runs/trendy_spinup/cycle1 \
#   RESTART=/path/to/start_restart.npz \     # "" = the config's restart.from
#   bash scripts/cluster/gcb2026/trendy_spinup_cycle.sh
#
# Each segment k gets CYCLE_DIR/segK/config.yaml (the committed spin-up config with
# forcing.year_start/year_end and restart.from set) and resumes from the previous
# segment's restart_<year>_d000h00.npz.  The cycle's annual tapes then feed
# scripts/data/spinup_slow_pool_reset.py.  Prints the job ids; submits nothing else.
# The first restart must hold carbon pools (the one of a carbon run); checked before submitting.
# Optional STARTS replaces the four 5-year segment start years (default 1901..1916).
# Optional JOBS_FILE receives the job IDs of all segments, joined by ":", for the
# controller that waits for them. It is written only after all submissions succeed.
# A failed segment cancels the later ones, so all end and the controller can record it.
set -euo pipefail
: "${CYCLE_DIR:?set CYCLE_DIR}"
REPO="${REPO:-$(cd "$(dirname "$0")/../../.." && pwd)}"
TEMPLATE="${TEMPLATE:-${REPO}/config/lmip/gcb2026_trendy_spinup.yaml}"
export PY="${PY:-/work/bb1596/b381103/diffESM/venv_gcb2026/bin/python}"   # the job wrapper reads it too
restart="${RESTART:-}"
dep=""
jobs=""
# Clear the parent allocation's SLURM environment before exporting to segment jobs.
for v in $(compgen -e | grep '^SLURM_'); do unset "$v"; done
for start in ${STARTS:-1901 1906 1911 1916}; do
  end=$((start + 4))
  seg="${CYCLE_DIR}/seg${start}"
  mkdir -p "${seg}"
  "${PY}" - "${TEMPLATE}" "${seg}/config.yaml" "${start}" "${end}" "${restart}" "${dep}" <<'EOF'
import sys
import zipfile
import yaml
src, dst, y0, y1, restart, previous_job = sys.argv[1:7]
cfg = yaml.safe_load(open(src))
cfg["forcing"]["year_start"], cfg["forcing"]["year_end"] = int(y0), int(y1)
cfg["time"]["n_steps"] = round((int(y1) - int(y0) + 1) * 365 * 86400 / float(cfg["time"]["dt"]))
if restart:
    cfg["restart"]["from"] = restart
first = cfg["restart"]["from"]
if not previous_job and "carbon_C_wood.npy" not in zipfile.ZipFile(first).namelist():
    sys.exit(f"{first}: no carbon pools; set RESTART to the restart of a carbon run")
yaml.safe_dump(cfg, open(dst, "w"), sort_keys=False)
EOF
  jid=$(REPO="${REPO}" CONFIG="${seg}/config.yaml" OUTDIR="${seg}" sbatch --parsable \
        --time=06:00:00 --job-name="trendy_spin_${start}" \
        --output="${seg}/slurm-%j.out" ${dep:+--dependency=afterok:${dep} --kill-on-invalid-dep=yes} \
        --export=ALL "${REPO}/scripts/cluster/levante/lmip_land_spinup.sbatch")
  jid="${jid%%;*}"  # sbatch --parsable may include a federation cluster suffix
  echo "segment ${start}-${end}: job ${jid}"
  dep="${jid}"
  jobs="${jobs:+${jobs}:}${jid}"
  restart="${seg}/restart_$((end + 1))_d000h00.npz"
done
if [[ -n "${JOBS_FILE:-}" ]]; then
  printf '%s\n' "${jobs}" > "${JOBS_FILE}"
fi
