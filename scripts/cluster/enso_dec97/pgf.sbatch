#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH -o /burg/glab/users/pg2328/enso_logs/dec97/pgf/pgf_%j.out
# usage: sbatch pgf.sbatch <diag sha> [pgf|mombud]   (pgf: fetch ERA5 13-level fields, then the
#   PGF/omega probe; mombud: 1000-850 hPa zonal momentum budget, normal-Dec arm vs ERA5)
#   for mombud pass  -o /burg/glab/users/pg2328/enso_logs/dec97/mombud/mombud_%j.out
set -uo pipefail
D=/burg/glab/users/pg2328/enso_logs/dec97; WT=$D/wt_run; DG=/burg-archive/glab/users/pg2328/legoESM_wt_enso_diag
P=$DG/scripts/validate/enso_wind_response.py; E=/burg-archive/glab/users/pg2328/legoESM/data/era5_enso
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
[ "$(git -C $WT rev-parse --short=10 HEAD)" = b58586c9f8 ] && [ "$(git -C $DG rev-parse --short=10 HEAD)" = "$1" ] \
  && [ -z "$(git -C $DG status --porcelain scripts/validate)" ] || { echo PREFLIGHT FAIL; exit 1; }
export PYTHONPATH="$WT/src:$(ls -d $WT/packages/*/ | sed 's:/$::' | tr '\n' ':')$WT" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 ENSO_REF_EXCLUDE=1997
echo "probe md5 $(md5sum $P | cut -c1-12) diag $(git -C $DG rev-parse --short HEAD) wt $(git -C $WT rev-parse --short HEAD)"
F() { $PY -u $P "$@" 2>&1 | grep -v -i -E "cuda|plugin|tpu|FutureWarning|warnings.warn|aiohttp|asyncio|weakref|fsspec|gcsfs|Task|^ +\^|Traceback \(most recent call last\):$"; return ${PIPESTATUS[0]}; }
if [ "${2:-pgf}" = mombud ]; then
  F mombud $D/run_decclim9100 $D/ex_decclim9100.npz $E $D/mombud/mombud.npz || exit 1
else
  F fetch_plev $E || exit 1
  F pgf $D/run_dec1997 $D/run_decclim9100 $D/capelmt/run_cape35 $E ${3:-$D/pgf/pgf.npz} || exit 1
fi
