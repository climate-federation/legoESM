#!/bin/bash
#SBATCH -A bb1596 -p shared,compute -N1 -n1 -c 16 --mem=40G --time=00:15:00
#SBATCH --job-name=ob28_tripole
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
# four steps in one go against two + two through the restart file: must be the same to the last bit
export N=/work/bb1596/b381103/diffESM/oceanbench_retrain/nemomean REPO=/scratch/b/b381103/wt_nemo_new ARM=new JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 XLA_FLAGS=--xla_disable_hlo_passes=constant_folding
export PATH="/work/bb1596/b381103/legoesm_venv_2026-12-25/bin:$PATH" LD_LIBRARY_PATH="/sw/spack-levante/gcc-13.4.0-c4mgfk/lib64:/sw/spack-levante/openmpi-4.1.2-mnmady/lib:${LD_LIBRARY_PATH:-}" PYTHONPATH="$REPO/src:$(printf '%s:' $REPO/packages/*)$REPO"
cd $N/run; rm -rf ../rt_one ../rt_two
(STEPS=4 OUT=$N/rt_one KEEP=1000 python ../pair.py > ../rt_one.log 2>&1) & (STEPS=2 OUT=$N/rt_two KEEP=2 python ../pair.py > ../rt_two.log 2>&1; STEPS=4 OUT=$N/rt_two KEEP=2 python ../pair.py >> ../rt_two.log 2>&1) & wait
grep -h 'GOES ON\|PAIR_DONE\|Error\|MODULES' ../rt_one.log ../rt_two.log | cut -c1-160
python -c "
import numpy as np
a, b = np.load('../rt_one/new_00004.npz'), np.load('../rt_two/new_00004.npz')
for k in ('U', 'V', 'eta', 'us', 'vs', 'sst'): print(k, 'identical' if np.array_equal(a[k], b[k]) else 'DIFFERENT %.3e' % np.abs(a[k] - b[k]).max())"
echo RESTART_TEST_DONE
