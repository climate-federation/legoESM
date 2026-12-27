#!/usr/bin/env bash
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --constraint=a100_80
#SBATCH --nodes=2
#SBATCH --ntasks=6
#SBATCH --ntasks-per-node=3
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=16
#SBATCH --mem=400G
#SBATCH --time=04:00:00
#SBATCH --job-name=fv3-consv-pair
#SBATCH --output=/scratch/b/b381103/dycore_conservation/fv3-consv-pair-%j.out
# REQUEST ONLY. Do not submit until Claude and GLM approve this concrete pair.
# Resource and process layout reused from 45cedc8bd4's 6-GPU ERA5 template.
set -euo pipefail
WT=/work/bd1083/b309178/diffESM/legoesm_pg/wt_fv3_consv
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
cd "$WT"
# git_provenance also runs git without a per-command -c option.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$WT"
git -c safe.directory='*' diff --exit-code
git -c safe.directory='*' diff --cached --exit-code
git -c safe.directory='*' rev-parse HEAD
export PYTHONPATH="$WT/src:$(printf '%s:' "$WT"/packages/*/)$WT"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_autotune_level=0"
OUT=/scratch/b/b381103/dycore_conservation/fv3-consv-pair-$SLURM_JOB_ID
mkdir -p "$OUT/off" "$OUT/on"
# Slurm's memory-driven CPU adjustment conflicts with srun unless explicit.
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
for arm in off on; do
    strength=0
    if [ "$arm" = on ]; then strength=1; fi
    srun --cpus-per-task=16 --kill-on-bad-exit=1 --time=100 --ntasks=6 \
        "$PY" scripts/bench/bench_fv3_duo_era5_nh_3h.py \
        --era5-zarr /scratch/b/b381103/sfno_era5_pool/era5_2020-01-01T00.zarr \
        --date 2020-01-01T00 --resolution 192 --eta fv3_l64_gfs --km 64 \
        --dt 150 --k-split 1 --n-split 8 --terrain-filter-iter 4 --hours 3 \
        --budget-every 1 --devices 6 --damping production --d-con 0 \
        --consv-te "$strength" --consv-te-adiabatic --consv-te-include-lid \
        --plot-dir "$OUT/$arm" --dump-state "$OUT/$arm/state.npz"
done
"$PY" - "$OUT" <<'PY'
import json
from pathlib import Path
import sys
import numpy as np
out = Path(sys.argv[1])
a, b = [json.loads((out/arm/'resolved.json').read_text()) for arm in ('off','on')]
assert a['sha'] == b['sha']
x,y = a['config'], b['config']
assert {k for k in x if x[k] != y[k]} == {'consv_te'}
assert x['consv_te'] == 0 and y['consv_te'] == 1
sa,sb = [np.load(out/arm/'state.npz.t0.npz') for arm in ('off','on')]
assert set(sa.files) == set(sb.files)
for k in sa.files:
    np.testing.assert_array_equal(sa[k],sb[k],err_msg=k)
series = [json.loads((out/arm/'series.json').read_text()) for arm in ('off','on')]
assert series[0]['t_s'] == series[1]['t_s']
assert len(series[0]['t_s']) == 73 and series[0]['t_s'][-1] == 10800
from legoesm.grids.fv3_native_gridstruct import FV3_RADIUS_M
area = 4*np.pi*FV3_RADIUS_M**2
rates = {}
for arm,s in zip(('off','on'),series):
    assert all(len(v)==73 and np.isfinite(v).all() for v in s.values())
    rates[arm] = {k:(s[k][-1]-s[k][0])/(area*10800)
                  for k in ('energy','lid_pv','closed_energy')}
r = abs(rates['on']['closed_energy'])
verdict = 'CONFIRM' if r < 1e-3 else 'REFUTE' if r > 0.01 else 'INCONCLUSIVE'
# The handoff's -0.24 baseline must be independently remeasured above.
print(json.dumps({'rates_W_m2':rates, 'preregistered_H_verdict':verdict},indent=2))
(out/'comparison.json').write_text(json.dumps({'rates_W_m2':rates,'verdict':verdict},indent=2))
PY
