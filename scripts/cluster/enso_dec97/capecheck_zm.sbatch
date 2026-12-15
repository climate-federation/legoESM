#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH -o /burg/glab/users/pg2328/enso_logs/dec97/capecheck/zm_%j.out
set -uo pipefail
D=/burg/glab/users/pg2328/enso_logs/dec97; WT=$D/wt_run; DG=/burg-archive/glab/users/pg2328/legoESM_wt_enso_diag
P=$DG/scripts/validate/enso_zm_offline.py; LM=/burg-archive/glab/users/pg2328/legoESM/data/clm/sftlf_clm_1.9x2.5.nc
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
[ "$(git -C $WT rev-parse --short=10 HEAD)" = b58586c9f8 ] && [ "$(git -C $DG rev-parse --short=10 HEAD)" = "${1:?expected diag sha}" ] \
  && [ -z "$(git -C $DG status --porcelain scripts/validate)" ] || { echo PREFLIGHT FAIL; exit 1; }
export PYTHONPATH="$WT/src:$(ls -d $WT/packages/*/ | sed 's:/$::' | tr '\n' ':')$WT" JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
echo "probe md5 $(md5sum $P | cut -c1-12) diag $(git -C $DG rev-parse --short HEAD) wt $(git -C $WT rev-parse --short HEAD)"
F() { $PY -u $P "$@" 2>&1 | grep -v -i -E "cuda|plugin|tpu|FutureWarning|warnings.warn"; return ${PIPESTATUS[0]}; }
F run $D/run_decclim9100 $LM $D/capecheck/C.npz base A_capelmt35 || exit 1
F run $D/capelmt/run_cape35 $LM $D/capecheck/T.npz base A_capelmt70 || exit 1
F pair_report $D/capecheck/C.npz $D/capecheck/T.npz || exit 1
