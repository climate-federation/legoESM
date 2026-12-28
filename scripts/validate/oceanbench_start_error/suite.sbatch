#!/bin/bash
#SBATCH -A bb1596 -p compute -N1 -n1 -c 128 --mem=0 --time=02:00:00
#SBATCH --job-name=ob28_suite
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
# usage: sbatch suite.sbatch <worktree> <name>   the ocean tests and every other test that uses the lat-lon or MPAS ocean; result list in vertmom/<name>.txt
W=$1; cd $W || exit 9
export PATH="/work/bb1596/b381103/legoesm_venv_2026-12-25/bin:$PATH" JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 JAX_ENABLE_X64=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
export LD_LIBRARY_PATH="/sw/spack-levante/gcc-13.4.0-c4mgfk/lib64:/sw/spack-levante/openmpi-4.1.2-mnmady/lib:${LD_LIBRARY_PATH:-}" PYTHONPATH="$W/src:$(printf '%s:' $W/packages/*)$W"
echo "HEAD $(git -c safe.directory='*' rev-parse HEAD) dirty $(git -c safe.directory='*' status --porcelain | wc -l)"
python -c "import legoesm,sys; bad=[p for p in legoesm.__path__ if not p.startswith('$W/')]; print('FOREIGN',bad); sys.exit(bool(bad))" || exit 8
MORE=$(grep -rl 'MPASOceanModel\|LatLonCGridOceanModel\|mpas_ocean\|latlon_cgrid' tests --include='test_*.py' | grep -v '^tests/ocean/\|distributed')
timeout 6900 python -m pytest tests/ocean $MORE --ignore=tests/ocean/distributed -q -rfE --tb=line -p no:cacheprovider --timeout=900 -n 56 > /work/bb1596/b381103/diffESM/oceanbench_retrain/vertmom/$2.log 2>&1
grep '^FAILED\|^ERROR' /work/bb1596/b381103/diffESM/oceanbench_retrain/vertmom/$2.log | sed 's/ - .*//' | sort > /work/bb1596/b381103/diffESM/oceanbench_retrain/vertmom/$2.txt
tail -1 /work/bb1596/b381103/diffESM/oceanbench_retrain/vertmom/$2.log; echo SUITE_DONE $2
