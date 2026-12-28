#!/bin/bash
# Train the SFNO dycore emulator on one GPU; the arguments are the trainer's:
#   sbatch scripts/cluster/levante/sfno_dycore_emulator.sbatch --data DIR --out-dir DIR ...     (--resume to go on)
# As used for FV3 at C192 with 64 levels (75 GB, 1.8 s per update; --stages 2 is closer over a day and 1.3 times slower):
#   --embed-dim 512 --n-blocks 8 --spectral-weights per_degree_complex --precision single --batch-size 1
#   --epochs 6 --warmup-steps 500 --gradient-checkpoint --checkpoint-every-steps 500 --full-truncation
#   --conserve-q-width 1e-8 --wind-scalars both --carry-hours 3
#SBATCH --job-name=sfno_dycore_emu
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --constraint=a100_80
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
WT=${WT:-$SLURM_SUBMIT_DIR}
cd "$WT"
export PYTHONPATH="$WT/src:$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1 XLA_PYTHON_CLIENT_MEM_FRACTION=0.97
# the Legendre sums as matrix products (the same sums, regrouped): the default
# path's (n_lat, n_sh, width) intermediate does not fit at 0.47 degrees
export LEGOESM_SH_GEMM=1
exec /work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python scripts/run/train_sfno_dycore_emulator.py "$@"
