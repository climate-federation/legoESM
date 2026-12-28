#!/usr/bin/env bash
# Review-required profile, NEVER a training launcher.
# Usage: sbatch profile16.sbatch fwd|vg ABSOLUTE_INSTRUMENT_ROOT ABSOLUTE_OUTPUT_ROOT
# Owner resumed profiling 2026-12-17; detail votes/review follow in handoff 4.
# Expected ~20 GPU-hours per arm, hard ceiling 32 (16 GPUs x 2 h); revise from pilot.
#SBATCH --account=bb1596
#SBATCH --partition=gpu
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --constraint=a100_80
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/b/b381103/nrprof/profile4/profile16_%j.out
set -euo pipefail
export PROFILE_MODE=${1:?fwd or vg}
case "$PROFILE_MODE" in fwd|vg) ;; *) exit 2 ;; esac
export INSTRUMENT_ROOT=${2:?absolute instrument checkout}
export PROFILE_OUT=${3:?absolute output root}/$SLURM_JOB_ID
SNAP=/work/bd1083/b309178/diffESM/legoesm_pg/wbsurface_frozen/cls_7e641f9efd
cd "$SNAP"
export PYTHONPATH="$(ls -d "$SNAP"/packages/*/ | tr '\n' ':')$SNAP/src:$SNAP:$INSTRUMENT_ROOT"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export LEGOESM_JIT_CACHE_DIR="" PYTHONUNBUFFERED=1
export JAX_ENABLE_COMPILATION_CACHE=false
mkdir -p "$PROFILE_OUT"
sha256sum "$INSTRUMENT_ROOT/scripts/bench/profile_wb_classical.py" config/wb/campaign/spectral_t63_cam6_tier3_v9.yaml > "$PROFILE_OUT/inputs.sha256"
srun --nodes=4 --ntasks=4 --ntasks-per-node=1 --gpus-per-node=4 bash -c '
export XLA_FLAGS="--xla_gpu_autotune_level=0"
if [[ "$SLURM_PROCID" == 0 ]]; then
  export XLA_FLAGS="$XLA_FLAGS --xla_dump_to=$PROFILE_OUT/hlo_0 --xla_dump_hlo_as_text --xla_dump_hlo_module_re=jit_loss_fn"
fi
exec /work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python -u "$INSTRUMENT_ROOT/scripts/bench/profile_wb_classical.py" \
  --deck config/wb/campaign/spectral_t63_cam6_tier3_v9.yaml \
  --model-sha 7e641f9efd3c853f68369f9ff1f91e1b7ad6f9d8 \
  --devices 16 --mode "$PROFILE_MODE" --stage 1 --adjoint-steps 6 --repeats 3 \
  --out "$PROFILE_OUT/$PROFILE_MODE.json"
'
printf 'PROFILE16_COMPLETE\n'
