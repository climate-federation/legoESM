#!/usr/bin/env bash
#SBATCH --account=bb1596
#SBATCH --partition=compute,shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:35:00
#SBATCH --job-name=wb6-species-controls
#SBATCH --output=/scratch/b/b381103/nrprof/profile6/species_%j.out
set -uo pipefail
ulimit -c 0
MODEL=${1:?frozen model checkout}
INSTRUMENT=${2:?instrument checkout}
ROOT=${3:?artifacts}
SIGMA_RECORD=${4:-}
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
cd "$MODEL"
export PYTHONPATH="$(ls -d "$MODEL"/packages/*/ | tr '\n' ':')$MODEL/src:$INSTRUMENT:$MODEL"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=false LEGOESM_JIT_CACHE_DIR="" PYTHONUNBUFFERED=1
mkdir -p "$ROOT/species_$SLURM_JOB_ID"
EXTRA=()
if [[ -n "$SIGMA_RECORD" ]]; then EXTRA=(--sigma-record "$SIGMA_RECORD"); fi
"$PY" "$INSTRUMENT/scripts/validate/wb_speedy_coupled_controls.py" --mode budget --out "$ROOT/species_$SLURM_JOB_ID/budget.json" "${EXTRA[@]}"
STATUS=$?
printf '%s\n' "$STATUS" > "$ROOT/species_$SLURM_JOB_ID/budget_exitcode.txt"
cd "$INSTRUMENT"
export PYTHONPATH="$(ls -d "$INSTRUMENT"/packages/*/ | tr '\n' ':')$INSTRUMENT/src:$INSTRUMENT"
"$PY" -m pytest -q -o addopts='' tests/bench/test_classical_profile_probes.py::test_cam6_control_compare_protocol_and_detach
TEST_STATUS=$?
if [[ "$STATUS" != 0 ]]; then exit "$STATUS"; fi
exit "$TEST_STATUS"
