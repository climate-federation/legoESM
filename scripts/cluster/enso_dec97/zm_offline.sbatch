#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH -o /burg/glab/users/pg2328/enso_logs/dec97/zmoff/zm_%j.out
set -uo pipefail
D=/burg/glab/users/pg2328/enso_logs/dec97; WT=$D/wt_run; P=/burg-archive/glab/users/pg2328/legoESM_wt_enso_diag/scripts/validate/enso_zm_offline.py
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
E=/burg-archive/glab/users/pg2328/legoESM/data/era5_enso
export PYTHONPATH="$WT/src:$(ls -d $WT/packages/*/ | sed 's:/$::' | tr '\n' ':')$WT" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
echo "probe md5 $(md5sum $P | cut -c1-12) diag $(git -C $(dirname $P) rev-parse --short HEAD) wt $(git -C $WT rev-parse --short HEAD)"
for C in "$@"; do echo "== $C"; eval "$PY -u $P $C" 2>&1 | grep -v -i -E "cuda|plugin|tpu|FutureWarning|warnings.warn"; rc=${PIPESTATUS[0]}; [ "$rc" = 0 ] || { echo "step failed rc=$rc: $C"; exit "$rc"; }; done
