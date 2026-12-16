#!/usr/bin/env bash
#SBATCH --account=bb1596
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --job-name=fv3-consv-cpu
#SBATCH --output=/scratch/b/b381103/dycore_conservation/fv3-consv-%j.out
set -euo pipefail
WT=/work/bd1083/b309178/diffESM/legoesm_pg/wt_fv3_consv
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
cd "$WT"
export PYTHONPATH="$WT/src:$(printf '%s:' "$WT"/packages/*/)$WT"
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export FV3_CONSV_RESULTS="/scratch/b/b381103/dycore_conservation/fv3-consv-${SLURM_JOB_ID}.json"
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
