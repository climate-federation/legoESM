#!/usr/bin/env bash
#SBATCH --account=bb1596
#SBATCH --partition=compute,shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --job-name=wb6-forecast-evidence
#SBATCH --output=/scratch/b/b381103/nrprof/profile6/forecast_evidence_%j.out
set -euo pipefail
MODEL=${1:?frozen runtime}
INSTRUMENT=${2:?reporting checkout}
ROOT=${3:?artifacts}
PREP=${4:?preparation job}
FORECAST=${5:?forecast job}
PROBE=${6:?verified immutable run probe}
EVALUATION=${7:?frozen evaluation package root}
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
cd "$MODEL"
export PYTHONPATH="$(ls -d "$MODEL"/packages/*/ | tr '\n' ':')$MODEL/src:$EVALUATION:$MODEL"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=false LEGOESM_JIT_CACHE_DIR="" MPLCONFIGDIR="$ROOT/matplotlib"
sha256sum --check "$EVALUATION/source_sha256.txt"
"$PY" "$PROBE" --mode merge --cases "$ROOT/forecast_cases_$PREP" \
 --results "$ROOT/forecasts_$FORECAST" --out "$ROOT/forecasts_summary.json"
cd "$INSTRUMENT"
export PYTHONPATH="$(ls -d "$INSTRUMENT"/packages/*/ | tr '\n' ':')$INSTRUMENT/src:$EVALUATION:$INSTRUMENT"
SHA=$(git rev-parse HEAD)
"$PY" -m pytest -q -o addopts='' tests/bench/test_classical_profile_probes.py -k speedy_matched_vg
"$PY" scripts/bench/audit_wb_synthesis_hlo.py --root /scratch/b/b381103/nrprof/profile4 --out "$ROOT/hlo_final.json"
"$PY" scripts/bench/summarize_wb_speedy_resources.py --jobs "$ROOT/owned_jobs.txt" --out "$ROOT/resources.json"
"$PY" scripts/plot/plot_wb_speedy_trial.py --hlo "$ROOT/hlo_final.json" \
 --budgets "$ROOT/split_29856067/manufactured_budgets.json" \
 --cam6-budgets "$ROOT/split_29856067/cam6_budgets.json" \
 --species-budgets "$ROOT/species_29857633/budget.json" \
 --production-sigma-budgets "$ROOT/species_29858076/budget.json" --resources "$ROOT/resources.json" \
 --pair-dir "$ROOT/matched_pair" --vg-failure-log "$ROOT/pair_29855169.out" \
 --scatter-hint-dir "$ROOT/scatter_29855466" --scatter-split-dir "$ROOT/scatter_29857388" \
 --out "$ROOT/figures" --sha "$SHA"
"$PY" scripts/plot/plot_wb_speedy_forecasts.py --data "$ROOT/forecasts_summary.json" \
 --out "$ROOT/figures" --sha "$SHA"
printf 'WB_SPEEDY_FINAL_FORECAST_EVIDENCE_COMPLETE sha=%s job=%s\n' "$SHA" "$SLURM_JOB_ID"
