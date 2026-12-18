#!/usr/bin/env bash
#SBATCH --account=bb1596
#SBATCH --partition=compute,shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --job-name=wb6-field-codec
#SBATCH --output=/scratch/b/b381103/nrprof/profile6/codec_%j.out
set -euo pipefail
MODEL=${1:?frozen runtime}
INSTRUMENT=${2:?instrument checkout}
ROOT=${3:?artifacts}
PREP=${4:?original preparation job}
SOURCE_SHA=${5:?reviewed codec probe SHA}
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=false LEGOESM_JIT_CACHE_DIR="" PYTHONUNBUFFERED=1
cd "$INSTRUMENT"
export PYTHONPATH="$(ls -d "$INSTRUMENT"/packages/*/ | tr '\n' ':')$INSTRUMENT/src:$INSTRUMENT"
"$PY" -m pytest -q -o addopts='' tests/bench/test_wb_speedy_forecasts.py
PROBE="$ROOT/forecast_probe_codec_$SLURM_JOB_ID.py"
git show "$SOURCE_SHA:scripts/bench/wb_speedy_forecasts.py" > "$PROBE"
cd "$MODEL"
export PYTHONPATH="$(ls -d "$MODEL"/packages/*/ | tr '\n' ':')$MODEL/src:$INSTRUMENT:$MODEL"
"$PY" "$PROBE" --mode verify --cases "$ROOT/forecast_cases_$PREP" \
 --out "$ROOT/codec_$SLURM_JOB_ID.json"
