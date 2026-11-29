#!/bin/bash
#SBATCH --job-name=jaxsens
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxsens_%j.log
#
# Five two-year experiments from the spun-up state, to find what makes production
# too high and iron too low:
#   sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_sensitivity_gpu.sh
# Results:  grep -h "experiment\|PgC/yr" /work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxsens_<jobid>.log
set -euo pipefail
RES=${RES:-1}; DT=${DT:-0.2}; YEARS=${YEARS:-2}
export MARBL_FORCING_SRC=cesm2
export NUMPY_MODEL_DIR=/work/bb1596/b384036/b384036/CESM_1dcolumn
export LEGOESM_ROOT=/work/bb1596/b384036/diffESM/legoesm_main_nov10
export JAX_OFFLINE_OUT=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/output
export XLA_PYTHON_CLIENT_PREALLOCATE=false
START=$JAX_OFFLINE_OUT/sensitivity_start_${RES}deg.npz
[ -f "$START" ] || cp "$JAX_OFFLINE_OUT/jaxglobal_cesm2_${RES}deg_restart.npz" "$START"
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
run () {   # run <tag> <extra options>
    tag=$1; shift
    rm -f "$JAX_OFFLINE_OUT"/jaxglobal_cesm2_${RES}deg_${tag}_*restart.npz
    /work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python -u \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_global_jax.py \
        --res "$RES" --dt "$DT" --spinup "$YEARS" --spinup-only --init "$START" --tag "$tag" "$@" 2>&1 \
        | grep -v "month\|Warning\|warn"
}
run control    --bgc-substeps 2
run clip       --bgc-substeps 2 --positive clip
run shortstep  --bgc-substeps 8 --positive clip
run light      --bgc-substeps 2 --transmissivity 0.50
run iron       --bgc-substeps 2 --fe-sed 0.3 --dust-scale 3
