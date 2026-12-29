#!/bin/bash
#SBATCH -A bb1596_gpu -p gpu -N2 --ntasks=4 --ntasks-per-node=2 --gpus-per-node=2 --constraint=a100_80 --cpus-per-task=16 --mem=200G -t 02:15:00 -J landsw_jan10 -o /scratch/b/b381103/issue_logs/campaign_2026-12-29/landswitch/logs/jan10-%j.out
# Production's deck at full resolution, ten January days of 1979 from ERA5 and production's land start file: arm new = the branch's deck (five layers), arm old = one store of snow. Same code, same start, two GPUs on a node each, side by side.  COMMIT=sha OUT=folder [DAYS]
D=/scratch/b/b381103/issue_logs/campaign_2026-12-29/landswitch; export REPO=/scratch/b/b381103/wt29_landswitch_t1; cd $REPO || exit 2
[ "$(git rev-parse HEAD)" = "${COMMIT:?}" ] && [ -z "$(git status --porcelain)" ] || { echo "FATAL: code is not clean $COMMIT"; exit 7; }
export PATH=/work/bb1596/b309178/mambaforge/envs/diffesm/bin:$PATH PYTHONPATH=$REPO/src:$(ls -d $REPO/packages/*/ | tr '\n' ':') JAX_ENABLE_X64=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*' LEGOESM_ALLOW_VERSION_DRIFT=1
export ERA5_IC=/work/bb1596/b309178/diffESM/legoesm_ap_main/data/era5_ic_1979-01-01.zarr AMIP_SURFDATA=/work/bb1596/b309178/diffESM/legoesm_ap_main/data/legoesm_surfdata_c260716.nc
source config/amip/amip_production.sh; amip_require_forcing_files || exit 3
export JAX_PLATFORMS=cuda,cpu EQX_ON_ERROR=nan XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 MPI4JAX_USE_CUDA_MPI=0 LEGOESM_JIT_CACHE_DIR=/scratch/b/b381103/legoesm_jit_cache
unset SLURM_CPUS_PER_TASK SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU SLURM_MEM_PER_NODE
mapfile -t H < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
arm() { local a=$1 h=$2; shift 2; mkdir $OUT/$a || return 4; REC=$OUT/$a/rec srun --mpi=pmi2 -N1 --nodelist=$h --ntasks=2 --ntasks-per-node=2 --gpus-per-node=2 --gpu-bind=single:1 --cpus-per-task=16 --mem=200G --kill-on-bad-exit=1 python -u $D/record.py --config config/amip/amip_production.yaml "${AMIP_PATH_FLAGS[@]}" --distributed \
  --land-ic $D/soil_ic_mpas6_era5T_19790101_v3.npz --days ${DAYS:-10} --checkpoint-days 1 "$@" --output $OUT/$a > $OUT/$a.log 2>&1; echo "arm $a rc=$? $(date)"; grep -E "^ *Day +[0-9]+\.0:" $OUT/$a.log | tail -1; grep -i "blowup" $OUT/$a.log | head -2; }
echo "commit $COMMIT node $(hostname) $(date)"; arm new ${H[0]} & arm old ${H[1]} --land-snow-scheme bulk --land-snow-layers equal_mass & wait; echo "PAIR_END $(date)"
