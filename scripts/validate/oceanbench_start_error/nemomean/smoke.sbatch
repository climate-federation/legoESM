#!/bin/bash
#SBATCH -A bb1596 -p shared,compute -N1 -n1 -c 16 --mem=40G --time=00:15:00
#SBATCH --job-name=ob28_tripole
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
# ARM=explicit|old|new STEPS=n sbatch --export=ALL,... pair.sbatch
case $ARM in old) export REPO=/scratch/b/b381103/wt_nemo_old;; *) export REPO=/scratch/b/b381103/wt_nemo_new;; esac
cd $REPO || exit 9
export PATH="/work/bb1596/b381103/legoesm_venv_2026-12-25/bin:$PATH" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="/sw/spack-levante/gcc-13.4.0-c4mgfk/lib64:/sw/spack-levante/openmpi-4.1.2-mnmady/lib:${LD_LIBRARY_PATH:-}" PYTHONPATH="$REPO/src:$(printf '%s:' $REPO/packages/*)$REPO"
echo "ARM $ARM HEAD $(git -c safe.directory='*' rev-parse HEAD) dirty $(git -c safe.directory='*' status --porcelain | wc -l) on $(hostname)"
python -c "import legoesm,sys; bad=[p for p in legoesm.__path__ if not p.startswith('$REPO/')]; print('FOREIGN',bad); sys.exit(bool(bad))" || exit 8
cd /work/bb1596/b381103/diffESM/oceanbench_retrain/nemomean/run; python ../pair.py; echo "PAIR_EXIT $?"
