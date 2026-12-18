#!/usr/bin/env bash
#SBATCH --account=bb1596
#SBATCH --partition=compute,shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --job-name=wb6-evidence
#SBATCH --output=/scratch/b/b381103/nrprof/profile6/evidence_%j.out
set -euo pipefail
WT=${1:?checkout}
ROOT=${2:?artifacts}
PAIR=${3:?pair job}
CONTROLS=${4:?split controls job}
SCATTER=${5:?scatter proof job}
SPECIES=${6:?species control job}
SIGMA=${7:?production sigma control job}
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
cd "$WT"
export PYTHONPATH="$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT/src:$WT"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MPLCONFIGDIR="$ROOT/matplotlib"
SHA=$(git rev-parse HEAD)
"$PY" scripts/bench/audit_wb_synthesis_hlo.py --root /scratch/b/b381103/nrprof/profile4 --out "$ROOT/hlo_final.json"
# If a derivative compiler fails, its record is absent; the existing comparison
# probe labels it UNMEASURED and never manufactures a derivative.
# Legacy records predate embedded model stamps; compare with their frozen
# instrument, retaining external frozen-checkout/job provenance in the report.
"$PY" "$ROOT/controls_runtime/scripts/validate/wb_speedy_coupled_controls.py" --mode compare \
 --budget "$ROOT/split_$CONTROLS/budget.json" \
 --ad "$ROOT/split_$CONTROLS/ad.json" --fd "$ROOT/split_$CONTROLS/fd.json" \
 --out "$ROOT/split_$CONTROLS/cam6_budgets.json"
"$PY" scripts/bench/summarize_wb_speedy_resources.py --jobs "$ROOT/owned_jobs.txt" --out "$ROOT/resources.json"
"$PY" scripts/plot/plot_wb_speedy_trial.py --hlo "$ROOT/hlo_final.json" \
 --budgets "$ROOT/split_$CONTROLS/manufactured_budgets.json" \
 --cam6-budgets "$ROOT/split_$CONTROLS/cam6_budgets.json" \
 --species-budgets "$ROOT/species_$SPECIES/budget.json" \
 --production-sigma-budgets "$ROOT/species_$SIGMA/budget.json" --resources "$ROOT/resources.json" \
 --pair-dir "$ROOT/$PAIR" --scatter-hint-dir "$ROOT/scatter_29855466" \
 --scatter-split-dir "$ROOT/scatter_$SCATTER" --out "$ROOT/figures" --sha "$SHA"
printf 'WB_SPEEDY_EVIDENCE_COMPLETE sha=%s job=%s\n' "$SHA" "$SLURM_JOB_ID"
