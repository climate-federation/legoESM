#!/bin/bash
#SBATCH --job-name=marbl_spin
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=marbl_spinup_%j.log
#
# Coupled spin-up: 32-tracer MARBL on the legoESM ocean (November 2026 core), eORCA1 tripole with
# sea ice, the standard NEMO-faithful card (scripts/cluster/omip_nemo/_std1deg_dailysnap_d30.sbatch)
# plus --biogeo marbl.  A self-extending chain: each link resumes from the restart of the one
# before and queues its successor until TARGET_YEARS is reached.
#
#   sbatch experiments/bgc_marbl/spinup/submit_spinup_levante.sh
#
# NOT YET RUN on this branch.  The input paths below must be filled in once, from the run script of
# an earlier coupled run on Levante (for example /work/bb1596/b384036/diffESM/runs/step1/C2_marbl_6mo).
# The job stops with a message if one of them is missing.
#
# Lesson from the 30-year legacy spin-up (experiments/bgc_marbl/legacy/bgc_calibration/README.md):
# that run exported LEGOESM_KV=0.0 and KPP K_bg=1e-6 and ended with 23 m mixed layers.  This card
# takes its vertical mixing from the TKE closure; do NOT export LEGOESM_KV or LEGOESM_KPP here.
set -uo pipefail

# ---- fill these in (absolute paths on Levante) -------------------------------------------------
ROOT=${ROOT:-}                 # checkout of branch ggn/bgc-omip-legacy-2026-11-withcesmcomparison
PY=${PY:-/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python}
MESH=${MESH:-}                 # eORCA1.2_mesh_mask.nc
NEMOIN=${NEMOIN:-}             # NEMO ORCA1 INPUTS directory (orca1_inputs/..., Ice_initialization.nc)
WOA_T=${WOA_T:-}               # annual temperature for --woa-init
WOA_S=${WOA_S:-}               # annual salinity for --woa-init
BGC_INIT=${BGC_INIT:-}         # directory with bgc_init.npz (scripts/data/build_bgc_init_eorca1.py)
MARBL_FORCING=${MARBL_FORCING:-}   # deposition file (scripts/data/build_marbl_forcing_eorca1.py); may stay empty
OUT=${OUT:-}                   # output directory of this spin-up
# ---- run length --------------------------------------------------------------------------------
TARGET_YEARS=${TARGET_YEARS:-1}          # deliberately short: one model year costs about 100 GPU-hours at dt = 150 s
YEARS_PER_LINK=${YEARS_PER_LINK:-0.08}     # must fit in the wall time above: see the cost note in README.md
DT=${DT:-150}
BGC_EVERY=${BGC_EVERY:-4}
PCO2=${PCO2:-284}
# ------------------------------------------------------------------------------------------------
for v in ROOT MESH NEMOIN WOA_T WOA_S BGC_INIT OUT; do
    [ -n "${!v}" ] || { echo "FATAL: $v is not set (see the header of $0)"; exit 1; }
done
for v in LEGOESM_KV LEGOESM_KPP; do
    [ -z "${!v:-}" ] || { echo "FATAL: $v is exported ($v=${!v}); unset it, see the header"; exit 1; }
done
cd "$ROOT" || exit 1
[ "$(git rev-parse --abbrev-ref HEAD)" = "ggn/bgc-omip-legacy-2026-11-withcesmcomparison" ] || \
    echo "WARNING: not on ggn/bgc-omip-legacy-2026-11-withcesmcomparison (HEAD $(git log --oneline -1))"
export PYTHONPATH="$ROOT/src:$(ls -d $ROOT/packages/*/ | sed 's:/$::' | tr '\n' ':')$ROOT"
export JAX_ENABLE_X64=1
mkdir -p "$OUT"
STATE="$OUT/chain_state.txt"                  # number of completed links
N=$(cat "$STATE" 2>/dev/null || echo 0)
DONE=$(python3 -c "print($N * $YEARS_PER_LINK)")
echo "link $((N + 1)): $DONE of $TARGET_YEARS years done; host $(hostname); $(date)"
if python3 -c "import sys; sys.exit(0 if $DONE >= $TARGET_YEARS - 1e-9 else 1)"; then
    echo "target reached; nothing to do"; exit 0
fi
PREV="$OUT/restart_link$(printf %04d $N).npz"
THIS="$OUT/restart_link$(printf %04d $((N + 1))).npz"
RESTART=""
if [ "$N" -gt 0 ]; then
    [ -f "$PREV" ] || { echo "FATAL: $PREV is missing"; exit 1; }
    RESTART="--restart-from $PREV"
fi
DEP=""
[ -n "$MARBL_FORCING" ] && DEP="--marbl-forcing $MARBL_FORCING"

$PY -c "import jax; print('JAX', jax.__version__, jax.devices())"
# run_here.py makes ``import legoesm`` resolve to this checkout even if an older one is installed
$PY -u experiments/bgc_marbl/run_here.py scripts/run/run_omip_core2.py --grid tripole \
  --mesh "$MESH" --dt "$DT" --min-levels 2 \
  --C-smag-lap 3.0 --smag-cfl-safety 0.125 \
  --ew-cyclic-overlap --nemo-vertical --partial-cell --pgf-scheme smc03 \
  --adaptive-implicit-vertadv --momentum-rk3 --geothermal --runoff \
  --sss-restore --sss-restore-tau-days 45.5 --sss-restore-bound-mmday 4 \
  --sss-ice-gate-nemo --prognostic-sea-ice --prognostic-ice-dynamics free_drift \
  --tracer-advection superbee --runoff-depth-nemo-ini --river-mouth-restoring-gate \
  --bottom-drag-scheme nemo_quadratic \
  --iwm --iwm-forcing-file "$NEMOIN/orca1_inputs/data_repository/input_fields/zdfiwm_forcing_TRA.nc" \
  --dm2dc --isf --isf-forcing-file "$NEMOIN/orca1_inputs/data_repository/input_fields/runoff-icb_DaiTrenberth_Depoorter.nc" \
  --bbl-adv --woa-init --woa-t "$WOA_T" --woa-s "$WOA_S" \
  --sss-restore-file "$NEMOIN/orca1_inputs/data_repository/input_fields/sss_climatology_for_restoring.nc" \
  --tripole-vmix tke --ice-init "$NEMOIN/Ice_initialization.nc" \
  --tke-surface-bc nemo_dirichlet --tke-mxl-choice 3 --tke-prognostic \
  --tke-kappa-convention veros_sqrte --sw-rgb-chl --ice-ocean-heat-coeff 70 \
  --mle --mle-ce 0.06 \
  --biogeo marbl --pco2-atm "$PCO2" --bgc-init-dir "$BGC_INIT" $DEP \
  --bgc-every "$BGC_EVERY" --bgc-diag-every-days 30 \
  --years "$YEARS_PER_LINK" --diag-every-days 30 --snapshot-every-days 30 \
  --restart-save "$THIS" --restart-every-days 30 $RESTART \
  --output "$OUT/link$(printf %04d $((N + 1)))"
rc=$?
echo "run exit code $rc; $(date)"
[ $rc -eq 0 ] || { echo "FATAL: link failed; the chain stops here"; exit $rc; }
[ -f "$THIS" ] || { echo "FATAL: $THIS was not written; the chain stops here"; exit 1; }
echo $((N + 1)) > "$STATE"
sbatch --export=ALL "$ROOT/experiments/bgc_marbl/spinup/submit_spinup_levante.sh"
