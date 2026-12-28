#!/usr/bin/env bash
# Conditional continuation: never repeat a completed arm or a model failure.
# If allocation expiry interrupts SPEEDY, expected 2 / capped 4 GPU-hours.
#SBATCH --account=bb1596
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --constraint=a100_80
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --job-name=wb6-speedy-continuation
#SBATCH --output=/scratch/b/b381103/nrprof/profile6/continuation_%j.out
set -euo pipefail
WT=${1:?frozen runtime}
ROOT=${2:?artifacts}
SHA=${3:?runtime SHA}
PRIMARY=${4:?primary pair job}
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
cd "$WT"
test "$(git rev-parse HEAD)" = "$SHA"
test -z "$(git status --porcelain --untracked-files=no)"
export PYTHONPATH="$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT/src:$WT"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.9
unset XLA_PYTHON_CLIENT_MEM_FRACTION
export LEGOESM_JIT_CACHE_DIR="" JAX_ENABLE_COMPILATION_CACHE=false PYTHONUNBUFFERED=1
OUT="$ROOT/$SLURM_JOB_ID"
mkdir -p "$OUT" "$ROOT/matched_pair"
SPEEDY_DIR="$ROOT/$PRIMARY"
PROFILE_STATUS=0
if [[ ! -f "$SPEEDY_DIR/speedy_rank0.json" ]]; then
  STATE=$(sacct -X -n -P -j "$PRIMARY" --format=State | head -n 1 | cut -d '|' -f 1)
  if [[ -f "$SPEEDY_DIR/speedy_exitcode.txt" && "$STATE" != TIMEOUT ]]; then
    printf 'SPEEDY_MODEL_FAILURE_RETAINED; no repeat of a terminal failed arm\n'
    PROFILE_STATUS=$(cat "$SPEEDY_DIR/speedy_exitcode.txt")
  else
    export XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_dump_to=$OUT/hlo_speedy --xla_dump_hlo_as_text --xla_dump_hlo_module_re=jit_loss_fn"
    if "$PY" -u scripts/bench/profile_wb_classical.py \
      --deck config/wb/campaign/spectral_t63_cam6_tier3_v9.yaml \
      --model-sha "$SHA" --devices 2 --mode vg --stage 1 --adjoint-steps 6 \
      --repeats 5 --dycore speedy --out "$OUT/speedy.json"; then
      PROFILE_STATUS=0
    else
      PROFILE_STATUS=$?
    fi
    printf '%s\n' "$PROFILE_STATUS" > "$OUT/speedy_exitcode.txt"
    SPEEDY_DIR="$OUT"
  fi
fi
for ARM in spectral_pe speedy; do
  SOURCE="$ROOT/$PRIMARY"
  if [[ "$ARM" == speedy ]]; then SOURCE="$SPEEDY_DIR"; fi
  for SUFFIX in rank0 setup_rank0 compiled_rank0; do
    FILE="${ARM}_${SUFFIX}.json"
    if [[ -f "$SOURCE/$FILE" ]]; then ln -s "$SOURCE/$FILE" "$ROOT/matched_pair/$FILE"; fi
  done
done
ln -s "$ROOT/$PRIMARY/controls_exitcode.txt" "$ROOT/matched_pair/controls_exitcode.txt"
printf 'MATCHED_PAIR_SOURCE spectral_pe=%s speedy=%s\n' "$ROOT/$PRIMARY" "$SPEEDY_DIR"
# This completes computational evidence only; native physics acceptance HOLD.
exit "$PROFILE_STATUS"
