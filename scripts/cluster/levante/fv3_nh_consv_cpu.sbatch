#!/usr/bin/env bash
#SBATCH --account=bb1596
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --job-name=fv3-consv-cpu
#SBATCH --output=/scratch/b/b381103/dycore_conservation/fv3-consv-%j.out
set -euo pipefail
WT=/work/bd1083/b309178/diffESM/legoesm_pg/wt_fv3_consv
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
cd "$WT"
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$WT"
export PYTHONPATH="$WT/src:$(printf '%s:' "$WT"/packages/*/)$WT"
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export FV3_CONSV_RESULTS="/scratch/b/b381103/dycore_conservation/fv3-consv-${SLURM_JOB_ID}.json"
report() {
    rc=$?
    trap - EXIT
    if [ -f "$FV3_CONSV_RESULTS" ]; then
        "$PY" scripts/plot/plot_fv3_nh_consv.py "$FV3_CONSV_RESULTS" "${FV3_CONSV_RESULTS%.json}.png" || rc=1
    fi
    echo "FV3_CONSV_CPU_EXIT=$rc"
    exit "$rc"
}
trap report EXIT
git -c safe.directory='*' rev-parse HEAD
git -c safe.directory='*' diff --exit-code
"$PY" - <<'PY'
import legoesm
import legoesm.core.fv3_dynamics as d
print('namespace:', list(legoesm.__path__))
print('dynamics:', d.__file__)
assert '/wt_fv3_consv/' in d.__file__
PY
"$PY" -m pytest -xq tests/grids/test_fv3_nh_consv_te.py -s
"$PY" -m pytest -xq tests/grids/test_fv3_dynamics.py -k 'unported_arms' 
