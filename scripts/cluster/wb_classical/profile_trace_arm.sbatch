#!/usr/bin/env bash
# Independent warm/captured arm after the exact completed T31 CPU preflight.
#SBATCH --account=bb1596
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --constraint=a100_80
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/b/b381103/nrprof/profile5/arm_%j.out
set -euo pipefail
ARM=${1:?fwd or vg}
FWD_JOB=${2:-}
WT=/work/bd1083/b309178/diffESM/legoesm_pg/wt_wbclassical
ROOT=/scratch/b/b381103/nrprof/profile5
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
[[ "$ARM" == fwd || "$ARM" == vg ]] || exit 2
[[ "$ARM" != vg || -n "$FWD_JOB" ]] || exit 2
"$PY" - <<'PY'
import hashlib,json
from pathlib import Path
r=Path('/scratch/b/b381103/nrprof/profile5')
p=Path('/work/bd1083/b309178/diffESM/legoesm_pg/wt_wbclassical/scripts/bench/profile_wb_classical.py')
record=r/'startupT31_shape_rank0.json'
meta=json.loads(record.read_text())
expected=dict(deck_sha256=hashlib.sha256((r/'startupT31_deck.yaml').read_bytes()).hexdigest(),
 probe_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
 model_sha='7e641f9efd3c853f68369f9ff1f91e1b7ad6f9d8',grid=[48,96,32],
 scene=[2015,0,'00UTC'],status='shape_validated',backend='cpu',segment_steps=2,adjoint_per_segment=2)
def validate(m):
 for key,value in expected.items():
  if m[key]!=value:raise ValueError(f'preflight identity mismatch: {key}')
validate(meta)
for key in ('deck_sha256','probe_sha256','model_sha'):
 try:validate(meta|{key:'planted mismatch'})
 except ValueError:pass
 else:raise AssertionError(f'planted preflight mismatch failed: {key}')
print('PREFLIGHT_IDENTITY_VALIDATED',hashlib.sha256(record.read_bytes()).hexdigest(),flush=True)
PY
export PROFILE_TRACE_ARM="$ARM"
bash "$WT/scripts/cluster/wb_classical/profile_followup.sbatch" trace "$WT" "$ROOT" --deck "$ROOT/startupT31_deck.yaml"
if [[ "$ARM" == vg ]]; then
  DIR="$ROOT/$SLURM_JOB_ID"
  # Link immutable FWD evidence from its separate allocation; retain job stamps.
  for name in fwd_trace.nsys-rep fwd_rank0.json hlo_fwd; do
    ln -s "$ROOT/$FWD_JOB/$name" "$DIR/$name"
  done
  bash "$ROOT/analyze_pair.sbatch" "$SLURM_JOB_ID"
  "$PY" - <<'PY'
import json,os
from pathlib import Path
r=Path('/scratch/b/b381103/nrprof/profile5');p=json.loads((r/'clean_figures.json').read_text())
for arm in ('fwd','vg'):p[arm+'_trace']=str(r/os.environ['SLURM_JOB_ID']/f'{arm}_trace_summary.json')
(r/'startupT31_pair_figures.json').write_text(json.dumps(p,indent=2))
PY
  bash "$ROOT/render_followup.sbatch" "$ROOT/startupT31_pair_figures.json"
  bash "$ROOT/analyze_trace.sbatch" "$ROOT/29840554" fwd
  "$PY" - <<'PY'
import json
from pathlib import Path
r=Path('/scratch/b/b381103/nrprof/profile5');p=json.loads((r/'clean_figures.json').read_text())
p['fwd_trace']=str(r/'29840554/fwd_trace_summary.json')
(r/'batch2_partial_figures.json').write_text(json.dumps(p,indent=2))
PY
  SNAP=/work/bd1083/b309178/diffESM/legoesm_pg/wbsurface_frozen/cls_7e641f9efd
  export PYTHONPATH="$(ls -d "$SNAP"/packages/*/ | tr '\n' ':')$SNAP/src:$WT:$SNAP"
  export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
  export MPLCONFIGDIR="$ROOT/mpl"
  cd "$WT"
  "$PY" scripts/plot/plot_classical_profile_followup.py "$ROOT/batch2_partial_figures.json" --out "$ROOT/plots/startup_batch2"
fi
printf 'PROFILE_TRACE_ARM_COMPLETE %s\n' "$ARM"
