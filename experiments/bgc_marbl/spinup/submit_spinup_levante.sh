#!/bin/bash
#SBATCH --job-name=marbl_spin
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=marbl_spinup_%j.log
#
# Coupled run: 32-tracer MARBL on the legoESM ocean (November 2026 core), eORCA1 tripole with sea
# ice.  The physics card and the input paths are those of the earlier chain on Levante
# (/work/bb1596/b384036/diffESM/runs/step3c/env.sh), flag for flag, plus ONE option that the
# November 2026 core requires and the 10 November code did not:
#   --barotropic-slow-forcing-depth-evaluation min_rule_live
# (an RK3 momentum card must now state it; min_rule_live is the method the model used before the
# option existed and the one the developers' production card
# scripts/cluster/omip_nemo/orca1_faithful_card.sbatch sets).
#
# A self-extending chain: each link advances DAYS_PER_LINK model days, saves a restart with its BGC
# sidecar (restart_linkNNNN.npz and restart_linkNNNN.bgc.npz, kept: one full 32-tracer state per
# link), and queues its successor until TARGET_DAYS is reached.
#
#   two-day test (about an hour):
#     mkdir -p /work/bb1596/b384036/diffESM/runs/marbl_nov2026_test
#     OUT=/work/bb1596/b384036/diffESM/runs/marbl_nov2026_test TARGET_DAYS=2 DAYS_PER_LINK=2 DIAG_DAYS=0.5 \
#       sbatch --time=02:00:00 --output=/work/bb1596/b384036/diffESM/runs/marbl_nov2026_test/marbl_spinup_%j.log /work/bb1596/b384036/diffESM/legoesm_withcesm/experiments/bgc_marbl/spinup/submit_spinup_levante.sh
#   one model year in eighteen links:
#     mkdir -p /work/bb1596/b384036/diffESM/runs/marbl_nov2026
#     OUT=/work/bb1596/b384036/diffESM/runs/marbl_nov2026 TARGET_DAYS=360 \
#       sbatch --output=/work/bb1596/b384036/diffESM/runs/marbl_nov2026/marbl_spinup_%j.log /work/bb1596/b384036/diffESM/legoesm_withcesm/experiments/bgc_marbl/spinup/submit_spinup_levante.sh
#
# Cost (measured on this branch, Levante gpu partition, dt = 150 s, fp64, MARBL every 4 steps, job
# 29368720): 0.44 steps per second, so one model day takes 22 minutes, 20 days about 7.5 hours and
# one model year about 130 GPU-hours.  Each link keeps about 1 GB (ocean restart + 32 tracers).
#
# Lesson from the 30-year legacy spin-up: it exported LEGOESM_KV=0.0 and KPP K_bg=1e-6 and ended
# with 23 m mixed layers.  This card mixes with the TKE closure; the job refuses to start if
# LEGOESM_KV or LEGOESM_KPP are exported.
set -uo pipefail

ROOT=${ROOT:-/work/bb1596/b384036/diffESM/legoesm_withcesm}        # checkout of this branch
PY=${PY:-/work/bb1596/b384036/b384036/envs/legoesm_main/bin/python}
MESH=${MESH:-/work/bb1596/b384036/diffESM/legoesm_main_nov10/data/grids/eORCA1.2_mesh_mask.nc}
NEMOIN=${NEMOIN:-/work/bb1596/b384036/diffESM/data/nemo_orca1_inputs}
WOA_T=${WOA_T:-/work/bb1596/b384036/diffESM/data/woce_gouretski/woce_t_woa57_annual.nc}
WOA_S=${WOA_S:-/work/bb1596/b384036/diffESM/data/woce_gouretski/woce_s_woa57_annual.nc}
BGC_INIT=${BGC_INIT:-/work/bb1596/b384036/diffESM/data/bgc_init}
MARBL_FORCING=${MARBL_FORCING:-}       # deposition file (scripts/data/build_marbl_forcing_eorca1.py); empty = none
OUT=${OUT:?set OUT to the output directory of this run}
TARGET_DAYS=${TARGET_DAYS:-20}         # the run stops here
DAYS_PER_LINK=${DAYS_PER_LINK:-20}     # must fit in the wall time above: 20 days take about 7.5 hours
DT=${DT:-150}
BGC_EVERY=${BGC_EVERY:-4}
PCO2=${PCO2:-284.0}
DIAG_DAYS=${DIAG_DAYS:-5}             # cadence of the printed physics and BGC diagnostics
EXTRA_FLAGS=${EXTRA_FLAGS:-}           # further driver options, appended to the card (later options win)

IN="$NEMOIN/orca1_inputs/data_repository"
for f in "$ROOT/scripts/run/run_omip_core2.py" "$PY" "$MESH" "$WOA_T" "$WOA_S" "$BGC_INIT/bgc_init.npz" \
         "$IN/input_fields/domain_cfg.nc" \
         "$IN/input_fields/zdfiwm_forcing_TRA.nc" "$IN/input_fields/runoff-icb_DaiTrenberth_Depoorter.nc" \
         "$IN/initial_conditions/woce_temp_monthly_init_4p2.nc" "$IN/initial_conditions/woce_salt_monthly_init_4p2.nc" \
         "$IN/input_fields/sss_climatology_for_restoring.nc" "$NEMOIN/siconc_from_ice_init_eORCA1.nc" \
         "$NEMOIN/Ice_initialization.nc"; do
    [ -e "$f" ] || { echo "FATAL: missing input $f"; exit 1; }
done
for v in LEGOESM_KV LEGOESM_KPP; do
    [ -z "${!v:-}" ] || { echo "FATAL: $v is exported ($v=${!v}); unset it, see the header"; exit 1; }
done

export PATH=/sw/spack-levante/git-2.43.7-2ofazl/bin:$PATH
cd "$ROOT" || exit 1
# The driver builds the grid from data/grids/<mesh name> below the working directory and insists
# that it is the same file as --mesh.  data/ is not in git, so link the mesh into this checkout.
LOCAL_MESH="$ROOT/data/grids/$(basename "$MESH")"
if [ ! -e "$LOCAL_MESH" ]; then
    mkdir -p "$ROOT/data/grids" && ln -s "$MESH" "$LOCAL_MESH" && echo "linked $LOCAL_MESH -> $MESH"
fi
[ "$(readlink -f "$LOCAL_MESH")" = "$(readlink -f "$MESH")" ] || {
    echo "FATAL: $LOCAL_MESH is a different file from MESH=$MESH; remove it or set MESH to it"; exit 1; }
echo "code: $(git log --oneline -1) on $(git rev-parse --abbrev-ref HEAD)"
export PYTHONPATH="$ROOT/src:$(ls -d $ROOT/packages/*/ | sed 's:/$::' | tr '\n' ':')$ROOT:$ROOT/scripts/validate"
export JAX_ENABLE_X64=1                 # the production card is fp64
export PYTHONNOUSERSITE=1               # ~/.local has a stale legoesm
export LEGOESM_CACHE_DIR=${LEGOESM_CACHE_DIR:-/work/bb1596/b384036/diffESM/cache/legoesm}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# The core names several NEMO input files by their path on the developers' cluster; the launcher
# (run_here.py, see experiments/bgc_marbl/_inputs.py) maps that directory to this one and prints,
# before the model starts, every such file and whether it exists.
export NEMO_ORCA1_INPUTS="$NEMOIN"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

mkdir -p "$OUT"
STATE="$OUT/chain_state.txt"            # number of completed links
N=$(cat "$STATE" 2>/dev/null || echo 0)
DONE=$((N * DAYS_PER_LINK))
echo "link $((N + 1)): $DONE of $TARGET_DAYS model days done; host $(hostname); $(date)"
[ "$DONE" -lt "$TARGET_DAYS" ] || { echo "target reached; nothing to do"; exit 0; }
UNTIL=$((DONE + DAYS_PER_LINK)); [ "$UNTIL" -le "$TARGET_DAYS" ] || UNTIL=$TARGET_DAYS
PREV="$OUT/restart_link$(printf %04d $N).npz"
THIS="$OUT/restart_link$(printf %04d $((N + 1))).npz"
# The driver refuses to resume from the file it writes (a failed link must not destroy its parent),
# so a link reads the previous link's restart and writes its own.  If an earlier attempt at THIS
# link was cut short, its last 10-day mark is set aside as ..._partial and the link resumes there.
PARTIAL="${THIS%.npz}_partial.npz"
RESTART=()
if [ -f "$THIS" ] && [ -f "${THIS%.npz}.bgc.npz" ]; then
    mv -f "$THIS" "$PARTIAL" && mv -f "${THIS%.npz}.bgc.npz" "${PARTIAL%.npz}.bgc.npz" || exit 1
fi
if [ -f "$PARTIAL" ] && [ -f "${PARTIAL%.npz}.bgc.npz" ]; then
    echo "an earlier attempt at this link was cut short; resuming from its last mark ($PARTIAL)"
    RESTART=(--restart-from "$PARTIAL")
elif [ "$N" -gt 0 ]; then
    [ -f "$PREV" ] && [ -f "${PREV%.npz}.bgc.npz" ] || { echo "FATAL: $PREV or its .bgc.npz is missing"; exit 1; }
    RESTART=(--restart-from "$PREV")
fi
DEP=()
[ -n "$MARBL_FORCING" ] && DEP=(--marbl-forcing "$MARBL_FORCING")

# run_here.py makes ``import legoesm`` resolve to this checkout even if an older one is installed.
# --years is the ABSOLUTE target of the run, not the length of this link.  It must be --years and
# not --days: the driver hashes its options into every restart and refuses to resume when the hash
# differs; --years is exempt from the hash because it grows link by link, --days is not.  The
# 1e-6 day keeps the driver's int(years * 365 * 86400 / dt) from rounding one step short.
YEARS=$(awk -v d="$UNTIL" 'BEGIN { printf "%.12f", (d + 1e-6) / 365.0 }')
echo "this link runs to model day $UNTIL (--years $YEARS)"
$PY -u experiments/bgc_marbl/run_here.py scripts/run/run_omip_core2.py \
  --grid tripole --mesh "$MESH" --dt "$DT" --min-levels 2 \
  --C-smag-lap 3.0 --smag-cfl-safety 0.125 \
  --ew-cyclic-overlap --nemo-vertical --partial-cell --pgf-scheme smc03 \
  --adaptive-implicit-vertadv --momentum-rk3 --geothermal --runoff \
  --barotropic-slow-forcing-depth-evaluation min_rule_live \
  --sss-restore --sss-restore-tau-days 45.5 --sss-restore-bound-mmday 4 \
  --sss-ice-gate-nemo --prognostic-sea-ice --prognostic-ice-dynamics free_drift \
  --runoff-depth-nemo-ini --river-mouth-restoring-gate \
  --bottom-drag-scheme nemo_quadratic \
  --iwm --iwm-forcing-file "$IN/input_fields/zdfiwm_forcing_TRA.nc" \
  --dm2dc --isf --isf-forcing-file "$IN/input_fields/runoff-icb_DaiTrenberth_Depoorter.nc" \
  --bbl-adv --woa-init --woa-t "$WOA_T" --woa-s "$WOA_S" \
  --nemo-monthly-init "$IN/initial_conditions/woce_temp_monthly_init_4p2.nc" \
                      "$IN/initial_conditions/woce_salt_monthly_init_4p2.nc" \
  --sss-restore-file "$IN/input_fields/sss_climatology_for_restoring.nc" \
  --siconc-file "$NEMOIN/siconc_from_ice_init_eORCA1.nc" \
  --tripole-vmix tke --ice-init "$NEMOIN/Ice_initialization.nc" \
  --tke-surface-bc nemo_dirichlet --tke-mxl-choice 3 --tke-prognostic \
  --tke-kappa-convention veros_sqrte --sw-rgb-chl --ice-ocean-heat-coeff 70 \
  --gateway-transports --mle --mle-ce 0.06 \
  --biogeo marbl --pco2-atm "$PCO2" --bgc-init-dir "$BGC_INIT" ${DEP[@]+"${DEP[@]}"} \
  --bgc-every "$BGC_EVERY" --bgc-diag-every-days "$DIAG_DAYS" \
  --years "$YEARS" --diag-every-days "$DIAG_DAYS" --snapshot-every-days 10 \
  --restart-save "$THIS" --restart-every-days 10 ${RESTART[@]+"${RESTART[@]}"} \
  $EXTRA_FLAGS \
  --output "$OUT/output"
rc=$?
echo "run exit code $rc; $(date)"
[ $rc -eq 0 ] || { echo "FATAL: link failed; the chain stops here (if it got past a 10-day mark, resubmitting resumes from $THIS)"; exit $rc; }
[ -f "$THIS" ] && [ -f "${THIS%.npz}.bgc.npz" ] || { echo "FATAL: $THIS or its .bgc.npz was not written; the chain stops here"; exit 1; }
rm -f "$PARTIAL" "${PARTIAL%.npz}.bgc.npz"
echo $((N + 1)) > "$STATE"
if [ "$UNTIL" -lt "$TARGET_DAYS" ]; then
    sbatch --export=ALL --output="$OUT/marbl_spinup_%j.log" "$ROOT/experiments/bgc_marbl/spinup/submit_spinup_levante.sh"
else
    echo "target of $TARGET_DAYS model days reached"
fi
