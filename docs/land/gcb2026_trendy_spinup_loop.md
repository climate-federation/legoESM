# Spin-up of the land carbon for the TRENDY runs

The hourly land model runs 20-year cycles (weather of 1901-1920, CO2 and plant cover of
1700, see `config/lmip/gcb2026_trendy_spinup.yaml`). After each cycle a controller job checks the
cycle, resets wood and soil carbon to the balance of that cycle if they are still far
from it, and submits the next one. It stops when the land carbon is steady.

## Rules
- **Check first.** Every annual tape must close: the change of the eight carbon pools
  between two restarts equals the sum of the process fluxes, fire included, in every land
  column (`scripts/validate/land_carbon_flux_closure.py`). A cycle that does not close
  stops the loop.
- **Accepted** when the mean net uptake of a cycle is below 0.10 PgC a year and has
  changed by less than 0.05 PgC a year per century since the cycle before. Both cycles
  must have started from the end of their predecessor, not from a reset. Trends within a
  cycle are not used: the weather of 1901-1920 alone makes them uncertain by about 5 PgC
  a year per century.
- **Reset** (`scripts/data/spinup_slow_pool_reset.py`) only while the mean net uptake is
  0.3 PgC a year or more. It sets wood and the three soil pools to the state at which the
  mean inputs and turnover rates of the cycle balance. Wood loses its litter, the
  respiration it pays and what fire takes; killed wood enters the active soil. One land
  column with a negative or non-finite pool, flux or result refuses the whole reset.
- **Two resets in a row that do not bring the mean uptake down stop the loop.**
- **`MAX_CYCLE` is required**; there is no default.

A reset is a new start state, not a flux. Its carbon (`analytic_reset_PgC`) is booked per
pool in the restart and in the table below, never as uptake.

## Land use
The runs use one map with the plant cover of every year from 1700 to 2024
(`scripts/data/build_luh2_surfdata.py`: CLM5's map in 2000, moved by the LUH3 land-use history).
`surfdata.cover_year: 1700` holds the first one, here and in the runs without land-use change.
Without that key every model year has its own cover; plants on land that changed its type leave
the pools at New Year (`land_use_change.scheme: clearing`), and their carbon returns to the
atmosphere from wood products (`f_luc`, part of `NBP`).

## Start and continue
```bash
export REPO=$PWD SPINUP_ROOT=/path/to/runs/trendy_spinup CYCLE=1 MAX_CYCLE=8
export LOOP_SBATCH_ARGS="--account=... --partition=shared --time=00:30:00 --mem=40G --cpus-per-task=8"
CYCLE_DIR=$SPINUP_ROOT/cycle1 RESTART=/path/to/start.npz JOBS_FILE=$SPINUP_ROOT/jobs \
    bash scripts/cluster/gcb2026/trendy_spinup_cycle.sh          # four chained jobs of five years
sbatch $LOOP_SBATCH_ARGS --dependency=afterany:$(cat $SPINUP_ROOT/jobs) --export=ALL \
    scripts/cluster/gcb2026/trendy_spinup_loop.sbatch            # checks, then submits the next cycle
```
The first restart must come from a run with carbon; the script looks before it submits.
A failed segment cancels the later ones, and the controller then records the failure.
One controller works on a folder at a time (lock file). An existing folder of the next
cycle is refused: look at the submitted jobs before starting again.

## Output
`spinup_convergence.csv` and `.md` in `SPINUP_ROOT`: mean uptake, drift, kind of start,
carbon of the reset, status, error, the restart to continue from, and the best cycle so
far that closed and started without a reset. That one is a place to recover from, not an
accepted state. `cycleN/next_restart.txt` holds the restart of the next cycle.
