# Runs for the El Nino forecast project

The project (<https://xxmengdu.github.io/elnino-carbon-outlook/>, protocol of 6 December 2026) asks land models for the
carbon balance of December 2026 to June 2027 under 51 forecasts of the ECMWF. The same land model runs as for the Global
Carbon Budget (`gcb2026_trendy_runs.md`); grid, weather, maps, burned area and dates differ.

| | the project asks | our runs |
|---|---|---|
| grid | half a degree wanted | half a degree, first column at 0.25 E, no Antarctica |
| weather | daily, ERA5 and bias-corrected ECMWF | the same days made six-hourly (below); 29 February is left out, every year has 365 days |
| CO2 | yearly, as in the budget; 1960 in the spin-up; for the forecasts NOAA's latest annual mean | 316.67 ppm in the spin-up; the budget's file, to which 2026 and 2027 are added with the value of 2025 (425.64 ppm) |
| land cover | LUH2 v2h of 2010, fixed | that, and the wood and crop harvest of 2010 every year |
| burned area | monthly, half a degree, without fires on fields | the project's hectares, spread evenly over the land of the cell; which share of the trees dies is ours. The files end in 2025; those of 2026 and of the forecasts are still to come |
| spin-up | weather of 1960-1969 and burned area of 1940-1959 again and again | 40 years, wood and soil carbon set to the balance of their flows twice (below) |
| S2 | 1960-2025 | goes on to 30 November 2026, because all forecasts share these months |
| forecasts | 51, January 2026 to June 2027 | 51, from the state of 1 December 2026 |

## Steps
1. **Map and land cover** (in `scripts/data`): `build_legoesm_surfdata.py` with NCAR's half-degree file of 78 plant types and our soil at a
   quarter of a degree; `build_luh2_surfdata.py` (plants of 2010; those since 1700 for the second stage of the fit) and
   `build_land_use_harvest.py` with LUH2 v2h.
2. **Parameters**: `scripts/run/fitted_parameters_on_grid.py` asks the networks of the fit at the half-degree places. The fit itself was
   made at 2 degrees with CRU-JRA's weather. Averaged over the half-degree places that have the main plant type of their 2-degree cell (76 %),
   the parameters correlate with the fit at .95 to .999; averaged over all places at .86 to .97, because the plants differ. The second stage
   (turnover of wood, soil and litter) was trained once more, as the first training kept no network: misfit 1.152 against 1.157, the same world
   totals, but stocks of wood and soil that differ by 3 to 4 % from place to place. The budget's runs keep the first.
3. **Weather**: `scripts/data/prepare_daily_weather.py` keeps the means of every day; temperature, humidity, wind and longwave radiation get the
   average daily cycle of the place and month in CRU-JRA, sunlight follows the sun, rain falls as on a similar day. Against six-hourly weather
   photosynthesis changes by +1.2 % and evaporation by +1.4 %; the difference between an El Nino year and the year before stays the same
   (+2.80 against +2.71 PgC).
4. **Settings**: `config/lmip/elnino_forecast_spinup.yaml`; its head says what S2 and the forecasts change.
5. **Spin-up** in three legs, each in the calendar years up to 1959, with the burned area of the year itself and the weather of 1960-1969 in turn
   (1959 has 1969's). It starts from a state of January 2011 of a run at half a degree, whose plants are those of 2010.

   | leg | years | afterwards |
   |---|---|---|
   | a | 1955-1959 | wood and soil carbon set to the balance of the flows of the last three years (`scripts/data/spinup_slow_pool_reset.py`) |
   | b | 1945-1959 | the same with the flows of the last ten years, one round of the weather |
   | c | 1940-1959 | at rest: net uptake of the last ten years within 0.1 PgC a year of zero |

   Wood products that last about a century are not set to a balance: they start at 0.3 PgC, would come to rest at about 3.7, and still take up
   about 0.03 PgC a year at the end.
6. **Files**: `scripts/data/forecast_submission.py`, output block `config/output/elnino_forecast_runs.yaml`.

## Measured
- A model year takes 54 minutes on four nodes with processors (3.6 node-hours; 77,201 places with land).
- On one A100 (80 GB) 120 model hours took 92 s without compiling, which makes 112 minutes a model year.
- 2010 with the same daily ERA5 weather: photosynthesis 141.6 PgC at half a degree, 141.8 at 2 degrees; evaporation 72 and 75 thousand km3,
  because rain is less spread out and wets the leaves less.
- A year cut on 1 December ends in the state of the uncut year to the last bit.

## Differs from other models
No values per plant type (all plants of a cell share one set of carbon pools), no nitrogen, no rivers, soil water as a total only. The
project's burned area leaves out fires on fields, so their emissions are missing; the other fires of a cell burn the mean of all its plants, crops
included.
