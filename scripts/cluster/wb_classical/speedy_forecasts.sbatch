#!/usr/bin/env bash
# Requested eight-date, three-lead forecast pair. No optimizer or updates.
# Expected12 / capped16 allocated GPU-hours, 2 GPUs x up to8h.
#SBATCH --account=bb1596
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --constraint=a100_80
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=08:00:00
#SBATCH --job-name=wb6-seasonal-forecasts
#SBATCH --output=/scratch/b/b381103/nrprof/profile6/forecasts_%j.out
set -uo pipefail
ulimit -c 0
MODEL=${1:?frozen runtime}
EVALUATION=${2:?frozen evaluation package root}
ROOT=${3:?artifacts}
PREP=${4:?completed preparation job}
SHA=${5:?frozen runtime SHA}
PROBE=${6:?verified immutable run probe}
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
cd "$MODEL"
test "$(git rev-parse HEAD)" = "$SHA" || exit 1
test -z "$(git status --porcelain --untracked-files=no)" || exit 1
export PYTHONPATH="$(ls -d "$MODEL"/packages/*/ | tr '\n' ':')$MODEL/src:$EVALUATION:$MODEL"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.9
unset XLA_PYTHON_CLIENT_MEM_FRACTION
export LEGOESM_JIT_CACHE_DIR="" JAX_ENABLE_COMPILATION_CACHE=false PYTHONUNBUFFERED=1
export XLA_FLAGS="--xla_gpu_autotune_level=0"
printf 'WB_FORECAST_EVALUATION_SNAPSHOT %s\n' "$EVALUATION"
OUT="$ROOT/forecasts_$SLURM_JOB_ID"
mkdir -p "$OUT"
for ARM in spectral_pe speedy; do
  sha256sum --check "$EVALUATION/source_sha256.txt" || exit 1
  "$PY" -u "$PROBE" --mode run \
    --cases "$ROOT/forecast_cases_$PREP" --dycore "$ARM" --out "$OUT/$ARM"
  printf '%s\n' "$?" > "$OUT/${ARM}_exitcode.txt"
done
printf 'WB_SPEEDY_FORECAST_BOTH_ARMS_TERMINAL\n'
# Complete finite diagnostic files are retained even when native feasibility
# fails. Completion never repaints physical acceptance green.
for ARM in spectral_pe speedy; do
  if [[ $(cat "$OUT/${ARM}_exitcode.txt") != 0 ]]; then exit 1; fi
done
