# The TRENDY runs S0-S6

`scripts/run/trendy_runs.py` runs the hourly land driver through 1701-2025 for the seven runs of the
protocol (Sitch et al. 2024; GCB2026). They start from the last state of the spin-up
(`gcb2026_trendy_spinup_loop.md`) and use its configuration; what follows the calendar differs:

| run | CO2 | climate | land use | burned area |
|---|---|---|---|---|
| S0 | 1700 | 1901-1920 again and again | 1700 | 1700 |
| S1 | year | 1901-1920 again and again | 1700 | year |
| S2 | year | year from 1901 on | 1700 | year |
| S3 | year | year from 1901 on | year | year |
| S4 | 1700 | 1901-1920 again and again | year | year |
| S5 | year | 1901-1920 again and again | year | year |
| S6 | 1700 | year from 1901 on | year | year |

- **Climate** before 1901 is that of 1901-1920, in step with the calendar (1701 has the weather of 1901).
  The weather data have no land south of 60 S, where nothing grows either: spin-up and runs leave Antarctica
  out (`land_lat_min: -60`), 23 % of the columns with land. It is blank in the output, as ocean; a restart file
  keeps the state it had at the start.
- **Up to 1920 S1 equals S2, S5 equals S3 and S6 equals S4.** The first of each pair starts in 1921
  from the state of the second; its earlier years are the other run's.
- **Burned area** is an observed input, so it follows the calendar in every run but S0. The fires of a
  run still depend on its own fuel.
- **Land use** is the plant cover and the harvest of wood and crops (`gcb2026_trendy_spinup_loop.md`),
  from the budget's own data, LUH2-GCB2026 v1.1 (<https://zenodo.org/records/21307170>): states of 850-2026,
  transitions of 850-2025, so every year of the runs has its own.

## What the budget asks
From the Global Carbon Budget 2026 (doi:10.5194/essd-2026-895, supplement S.2.3, S.4.1 and S.4.2):

- land sink = S3 - (S4 - S0) + dL, land-use emissions = S0 - S4 + dL. The bookkeeping models give dL, the
  effect of the changing environment on land-use emissions: 0.20 +- 0.07 PgC a year in 2016-2025 (main
  text, section 2.6.1).
- A model is included if it is in a steady state after the spin-up, if its net land uptake in the 1990s is
  between -0.3 and 2.3 PgC a year, and if land use is a source of carbon in the 1990s.

Means of the 23 models in PgC a year, with dL (Table 5 of the budget; the land sink of 2016-2025 is also
lowered by 0.07 for the carbon that rivers carry away). Sums of the published maps differ from them
(`scripts/plot/plot_gcb2026_reference.py`):

| | 1960s | 1970s | 1980s | 1990s | 2000s | 2010s | 2016-2025 |
|---|---|---|---|---|---|---|---|
| land sink | 1.0 | 1.7 | 1.5 | 2.0 | 2.3 | 2.6 | 2.5 +- 0.7 |
| land-use emissions | 1.5 | 1.3 | 1.2 | 1.3 | 1.3 | 1.2 | 1.0 +- 0.3 |

## Run
```bash
python scripts/run/trendy_runs.py start --root $ROOT --state <spinup>/restart_1921_d000h00.npz
ROOT=... RUNS="S0 S2 S3 S4" YEARS=10 sbatch scripts/cluster/gcb2026/trendy_runs.sbatch
```
`start` keeps the configuration of the spin-up (`config.yaml` beside its last state) as
`$ROOT/spinup.yaml`; every piece is built from it (a spin-up without `land_lat_min` needs it added in a copy given
to `start --config`), and a piece is refused if the fitted parameter file
is no longer the one the state was made with. One job continues each of its runs by `YEARS` model years
from the last state in its folder; chain the next job with `--dependency=afterok`. A job that is killed
loses the year under way only. Put S1, S5 and S6 in `RUNS` once S2, S3 and S4 have reached 1921; if one
of those three is run again from an earlier year, so must be the run that branched off it.

### On processors
```bash
ROOT=... RUN=S3 YEARS=60 sbatch --nodes=4 scripts/cluster/gcb2026/trendy_run_cores.sbatch
```
continues one run on whole nodes. The land step consists of many small operations. A card spends its time
starting them, so four runs side by side take only 1.4 times as long as one. A processor is fastest with few
columns, which stay in the cache of their core. So every group of eight cores that share a cache, 16 on a
Levante node, has a process of its own; it drives their 16 hardware threads as devices, each with its own
columns and solver loops. Four nodes, with 8 columns a thread, need about 0.1 h a model year.

The first process writes the files. They agree with those of one device to rounding, but for a few columns
whose solver stops a pass earlier or later at the edge of its tolerance (1 of 20 in the test, by 2e-8 K).
The first run that needs a year of weather keeps it on the columns of the model in `forcing.cache_dir`
(1.3 GB); all processes read that file.

## Checks
After every job each finished year enters `years.csv` of its run: net uptake, photosynthesis,
respiration, fire, release from cleared and harvested plants, harvest (PgC a year) and the carbon stocks (PgC). A run stops when

- the change of a column's carbon differs from the sum of its fluxes by more than 1e-6 of its
  photosynthesis, or
- a column kept its carbon for more than 5 % of the year because the step failed or was not solved
  (1.3 % at most in 2007-2015; a desert without carbon does not count, only hours that the model's
  guards rejected), or
- the piece did not reach the end of its last year.

## Output
`config/output/gcb2026_trendy_runs.yaml`: monthly means of what the protocol's variables are made of, and
annual means for the checks. Per land area of a cell; `land_fraction` is in every file.

```bash
python scripts/data/trendy_submission.py --root $ROOT --run S3 --out $SUBMISSION
```
writes one NetCDF file per variable of the protocol's list
([variables](https://zenodo.org/records/23561904)) for 1701-2025, and the yearly uptake by latitude band
(`zonalNBP.txt`) as other models deliver it. It refuses a run with unfinished or unchecked years, a gap at
any place, months whose fluxes do not add up to `nbp`, and months that do not add up to the checked year.
The record gives neither a rule for file names nor for the area the values refer to: here
`<MODEL>_<RUN>_<variable>.nc`, per area of land, with `oceanCoverFrac` for the rest.

Two definitions differ from the list, as the files say: leaf and root litter share one pool, which is all in
`cLitter` (the list puts root litter into `cSoil`), and the carbon of cleared and harvested plants, which goes
to the litter and the products, is in no `f...Litter` file. The sum of the pools and `nbp` hold both. Harvested crops
are part of `cProduct` and `fLuc`; there is no separate `fHarvest`.

Not available: nitrogen, values per plant type (all plants of a cell share one set of carbon pools), root
respiration, fire by pool, dead wood (what dies is split at once: respired or into the soil), daily leaf area.

## Processes, as the budget lists them
Our entries for Table S1 of the budget's supplement (doi:10.5194/essd-2026-895), for the runs above. R: removed, L: added to litter;
(k) and (l) are the table's footnotes.

| process | our model | |
|---|---|---|
| wood harvest and forest degradation | yes | LUH2-GCB2026's harvest; 23 % of the wood above the ground and all coarse roots stay as litter, the rest goes to products |
| shifting cultivation / subgrid scale transitions | yes | in forests; not on land without forest (0.1 PgC a year in LUH3) |
| cropland harvest (R, L) | yes (R+L) | 45 % of the leaves and roots that crops shed is removed, the rest becomes litter |
| peat fires | yes (l) | their burned area is in the input; they burn the model's litter and soil, which has no peat of its own |
| fire as a management tool | yes (l) | fires on fields are part of the burned area; those that clear forest are not, cleared plants go to litter and products |
| N fertilisation, tillage, irrigation, wetland drainage, erosion, peat drainage | no | |
| grazing and mowing harvest (R, L) | no | |
| ecosystem demography / vegetation competition | no / no | plant cover is prescribed |
| fire simulation and/or suppression | yes (l) | burned area from outside, burnt carbon and dying trees by the model |
| carbon-nitrogen interactions, including N deposition | no | |
| separate treatment of direct and diffuse solar radiation | yes (k) | split by the clearness of the sky (Erbs et al. 1982), not with the budget's data |
