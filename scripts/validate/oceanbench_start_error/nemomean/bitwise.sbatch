#!/bin/bash
#SBATCH -A bb1596 -p shared,compute -N1 -n1 -c 8 --mem=24G --time=00:12:00
#SBATCH --job-name=ob28_part
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/ob28_bitwise_%j.out
D=/work/bb1596/b381103/diffESM/oceanbench_retrain/nemomean
export PATH="/work/bb1596/b381103/legoesm_venv_2026-12-25/bin:$PATH" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 LIB="/sw/spack-levante/gcc-13.4.0-c4mgfk/lib64:/sw/spack-levante/openmpi-4.1.2-mnmady/lib:${LD_LIBRARY_PATH:-}"
for w in old new; do (R=/scratch/b/b381103/wt_nemo_$w; cd $R; echo "$w $(git -c safe.directory='*' rev-parse --short=10 HEAD) dirty $(git -c safe.directory='*' status --porcelain | wc -l)"
  LD_LIBRARY_PATH="$LIB" PYTHONPATH="$R/src:$(printf '%s:' $R/packages/*)$R" python $D/bitwise.py run $D/bitwise_$w.npz | sed "s/^/$w: /") & done; wait
python $D/bitwise.py compare $D/bitwise_old.npz $D/bitwise_new.npz; echo BITWISE_DONE
