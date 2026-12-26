# LandBench: how to train, submit and read the scores

LandBench asks one question: given the weather, does a land model reproduce measured land fluxes and states better than their usual seasonal cycle?
Physical land models and machine-learning models get the same forcing, the same split and the same scores.
Train on 2000-2014, test on 2015-2020. Internal version 1; the data lie on Ginsburg under `/burg/glab/projects/LandBench` (`ROOT` below).

There are two submissions, scored on their own. Send one or both.

| | Towers | Grid |
|---|---|---|
| Where | 453 flux towers | 394,899 land cells of 0.25 degrees |
| Time step | 30 minutes (daily is accepted: then energy and soil are scored, and carbon counts as skill 0; carbon alone is refused) | days, UTC |
| Compared with | measured fluxes, soil water and temperature | satellites, snow and soil stations |
| Scorer | `scripts/validate/landbench/score_towers.py` | `scripts/validate/landbench/score_grid.py` |

## Inputs

| What | Where | Notes |
|---|---|---|
| Weather at the towers | `ROOT/forcing/towers_met_hh.zarr` | 30 min, 2000-2023, no gaps; `<name>_flag`: 0 measured, 1 ERA5 with a site correction, 2 ERA5 or gridded rain |
| Weather on the grid | `ROOT/raw/era5_land_hourly.zarr` | hourly; temperature, humidity, pressure and wind hold AT the time stamp; radiation and rain are sums over the hour that ENDS there |
| Rain on the grid | `ROOT/forcing/precip_daily.zarr` | mm per UTC day, use it instead of ERA5 rain; hourly: `load_hourly` in `scripts/data/landbench/forcing_precip.py`, stamped at the START of the hour: before joining, move the stamps of ERA5 radiation (only) back by one hour |
| CO2 | `docs/landbench/co2_global_monthly.csv` | one global value per month |
| Tower places | `docs/landbench/tower_sites.csv` | latitude, longitude, UTC offset, ERA5 cell |
| Land fraction of the cells | `ROOT/targets/land_fraction.zarr` | cells with any land are included |

Also allowed: maps of land cover, vegetation class and soil. Physical land models spin up to equilibrium before they start in 2000, for example by repeating years of the training period.

## What may be used for training

| | Towers | Grid |
|---|---|---|
| List | `docs/landbench/splits_v2.json` | `docs/landbench/grid_split_v1.json`, per cell in `ROOT/grid_split_v1.zarr` (`code`) |
| Train on | sites in `train`, years 2000-2014 | cells with code 0, years 2000-2014 |
| Never train on | sites in `test_space`, any year | codes 1 (held out), 2 (buffer) and 3 (beside a held-out tower), any year; 4 is ice, not used |

- Nothing measured in 2015-2020 may be used for training, tuning or choosing a model. Some values stand for many days (albedo 16, leaf area 14, water storage and runoff about 30): use one only if all its days lie in 2000-2014, and as past input only if all its days lie before the predicted day. `Obs(target)` in `score_grid.py` gives the exact days as `first` and `last`; those of leaf area can end a few days after its 14-day period. For runoff they are the ends of the month, and `valid` holds the days measured, which are local days compared with your UTC days; whether a month has a value can depend on the nine days after it, so use one as past input only from the eleventh day after its month on.
- Radiation (1 degree), water storage (3 degrees) and runoff (river basins) come on larger areas that can mix training and held-out land: train only where `Obs(target).cells["code"]` is 0.
- Training on towers and grid together: also leave out the towers that `grid_split_v1.json` lists inside held-out blocks and in the buffer.
- A machine-learning model may read measured targets of EARLIER days at places it may train on, never of the same or a later day, and never at held-out places. The tower scorer always asks: `--uses-past-targets yes` or `no`.
- Gap-filled or modelled products (FLUXCOM-X, GLEAM, CSIF, filled leaf area) are no training targets. Photosynthesis and respiration of the towers are allowed: they are split from measured carbon exchange, and the tower store keeps only steps with a measured one.

## Tower submission

A zarr store with the dimensions `(site, time)` and the attribute `time_convention = "TIMESTAMP_START, local standard time"`: every time stamp is the start of its half-hour (or day) in the tower's standard time.
- `site`: all 453 names of `docs/landbench/tower_sites.csv`, held-out ones too.
- `time`: without gaps from 2000-01-01 to 2020-12-31, because held-out towers are scored in 2000-2014 as well.

Variables, each with this attribute `units`:

<!-- towers -->
| Variable | Units | Group |
|---|---|---|
| `NETRAD` | W m-2 | energy |
| `LE_F_MDS` | W m-2 | energy |
| `H_F_MDS` | W m-2 | energy |
| `G_F_MDS` | W m-2 | energy |
| `NEE_VUT_REF` | umolCO2 m-2 s-1 | carbon |
| `GPP_NT_VUT_REF` | umolCO2 m-2 s-1 | carbon |
| `RECO_NT_VUT_REF` | umolCO2 m-2 s-1 | carbon |
| `SWC_F_MDS_1` | % | soil |
| `TS_F_MDS_1` | degC | soil |
<!-- end -->

They are net radiation, latent, sensible and ground heat flux, net carbon exchange, photosynthesis, respiration, and water and temperature of the upper soil.

## Grid submission

A zarr store with the dimensions `(time, cell)`: every UTC day from 2015-01-01 to 2020-12-31, the cells in the order of `cell_index` in the ERA5 store, the coordinate `cell_index`, and the attribute `day = "UTC"`.
Values are means over the day and over the cell, except the surface temperatures: those are taken at the given local solar time (UTC + longitude / 15 h) within the UTC day. Each variable carries its attribute `units`:

<!-- grid -->
| Variable | Units | Scored as | Meaning |
|---|---|---|---|
| `soil_moisture` | m3 m-3 | `soil_moisture`, `soil_stations` | surface layer, about 5 cm |
| `snow_cover` | % | `snow_terra`, `snow_aqua` | covered part of the cell |
| `swe` | mm | `swe_stations` | snow water equivalent |
| `water_storage` | mm | `water_storage` | all water on and in the land; any constant offset that keeps it within 100,000 mm of 0 |
| `runoff` | mm d-1 | `runoff` | all water leaving the cell to rivers, at the surface and below |
| `sw_up` | W m-2 | `sw_up`, `albedo` | reflected shortwave |
| `sw_down` | W m-2 | `albedo` | incoming shortwave of the model's forcing; needed with `sw_up` for the albedo, not scored alone |
| `lw_up` | W m-2 | `lw_up` | emitted and reflected longwave |
| `net_radiation` | W m-2 | `net_radiation` | positive downward |
| `lst_1030` | K | `lst_1030` | radiometric surface temperature at 10:30 local solar time |
| `lst_1330` | K | `lst_1330` | at 13:30 |
| `lst_2230` | K | `lst_2230` | at 22:30 |
| `lst_0130` | K | `lst_0130` | at 01:30 |
| `lai` | m2 m-2 | `lai` | leaf area |
| `fpar` | 1 | `fpar` | absorbed part of the photosynthetically active radiation |
| `sif` | mW m-2 sr-1 nm-1 | `sif` | sun-induced fluorescence at 740 nm |
<!-- end -->

```python
import pandas as pd, xarray as xr
cell = xr.open_zarr("/burg/glab/projects/LandBench/raw/era5_land_hourly.zarr", consolidated=False).cell_index.values
time = pd.date_range("2015-01-01", "2020-12-31")
xr.Dataset({"swe": (("time", "cell"), swe, {"units": "mm"})},          # swe: your array (2192, 394899)
           coords={"time": time, "cell_index": ("cell", cell)}, attrs={"day": "UTC"}).chunk({"time": 64}).to_zarr("my_model.zarr")
```

## Scoring

Leave out a variable the model does not have: it counts as skill 0. A missing value where something was measured stops the scorer. Safest is a complete store: hourly towers need both half-hours, and a satellite value needs every day it stands for. On the grid so does an impossible value (outside `LIMITS` in `score_grid.py`) in any cell, scored or not, and an albedo outside 0 to 1, or no incoming shortwave over 16 days, where an albedo was measured. Run both as Slurm jobs:

```bash
python scripts/validate/landbench/score_towers.py score MY_TOWERS.zarr --out MY_SCORES --uses-past-targets no
python scripts/validate/landbench/score_grid.py score MY_GRID.zarr --climatology /burg/glab/projects/LandBench/baselines/grid/climatology --out MY_GRID_SCORES
```

If the grid scorer says that the climatology "was fitted for another store, split or rule", the code has changed since: run `score_grid.py fit --out MY_CLIMATOLOGY` and pass that folder.

Each writes into a new folder `headline.csv` (the numbers to quote) and `summary.csv` (every score with its spread over places).

**Skill = 1 - error of the model / error of the climatology.** 1 is perfect, 0 is no better than the seasonal cycle of 2000-2014, below 0 is worse. It is computed per place, then the median is taken over places (on the grid weighted by land area; river basins by their whole area, but all basins in a box of 5 degrees together by at most the land area of the box; at the snow and soil stations every cell counts the same, shared by its stations), then plain means over the targets of a unit, the units of a group, the groups, and the kinds of places:

| Column | Places | Years |
|---|---|---|
| `new_time` | trained on | 2015-2020 |
| `new_place` (towers only) | held out | 2000-2014 |
| `both` | held out | 2015-2020 |
| `no_record` (towers only, not averaged in) | towers of the training list without any measurement before 2015 | 2015-2020 |

Groups at the towers: energy, carbon, soil. Groups on the grid, with their units:

<!-- headline -->
| Group | Unit | Targets |
|---|---|---|
| water | soil_moisture | `soil_moisture`, `soil_stations` |
| water | snow | `snow_terra`, `snow_aqua`, `swe_stations` |
| water | storage | `water_storage` |
| water | runoff | `runoff` |
| energy | radiation | `sw_up`, `lw_up`, `net_radiation` |
| energy | albedo | `albedo` |
| energy | surface_temperature | `lst_1030`, `lst_1330`, `lst_2230`, `lst_0130` |
| vegetation | canopy | `lai`, `fpar` |
| vegetation | sif | `sif` |
<!-- end -->

### Late test

For the years after the main test: a second grid store with `swe`, `soil_moisture` or both from 2021-01-01 to 2023-12-31, scored with `--late` at the snow and soil stations.
The climatology is the same, fitted on 2000-2014. A station needs 365 measured days in total, spread over at least two of the three years.
It writes `late_test.csv` instead of `headline.csv`: the skill in 2021-2023 per target, in the columns `new_time` and `both`. A variable left out has no row, and nothing of it counts in the headline.

### Is the difference between two models real?

`uncertainty.csv` of the tower scorer gives every headline number with a 95 % interval: how far it would move with another sample of such towers (groups of neighbouring towers are redrawn as a whole). To rank two models compare them directly; towers that are hard for both then cancel:

```bash
python scripts/validate/landbench/score_towers.py compare SCORES_A SCORES_B --out DIFFERENCE.csv
```

An interval that contains 0 means that these towers cannot tell the two models apart. An empty interval means that too few independent groups of towers were scored to give one, and with a dozen or so towers (`count` in `summary.csv`) it is rough. It does not cover the choice of years or the random seed of a trained model. The grid scorer has no such interval yet.

### Process scores

`summary.csv` holds further scores that never count in the headline. Read each against the same score of the climatology (`..._clim`).

| Row | Question | Main score |
|---|---|---|
| `EF_SWC` (towers) | How does evaporation respond to drying soil? | `curve_rmse`: error of the evaporative fraction in five classes of soil water |
| `GPP_VPD` (towers) | How does photosynthesis respond to dry air? | `curve_rmse`: error of GPP, relative to its own mean, in five classes of vapour pressure deficit; `mean_ratio`: that mean, model / tower. A model with far too little GPP can still have the right curve |
| `LE_dry_days`, `GPP_dry_days` (towers) | How large are the errors on the driest tenth of the warm days? | `rmse_dry`, `bias_dry` |
| `swe_stations` (grid) | When does the snow melt? | `half_melt_mae`, `melt_out_mae`: error in days of the date when half, and nine tenths, of the peak has gone |

The tower rows need a half-hourly submission. At the evaporation curve, tower and model are each sorted by their own soil water; `soil_rank_corr` tells whether the model is dry on the right days. `half_melt_failed` and `melt_out_failed` give the share of years in which the model has no such date: those years are missing in the error, so quote both.

## Reading the scores

- Tower baselines so far, overall skill: climatology 0 by definition, LSTM 0.273, untuned legoESM land model -0.092 (0.291 and 0.072 without ground heat flux, which the towers measure at a depth and models give at the surface: quote both).
- Persistence (the last measured day) reaches 0.40, but only at known towers and only because it reads past measurements.
- Water storage: satellite noise keeps even a perfect model near 0.45 to 0.60; compare with `ceiling` in `summary.csv`.
- On the grid, soil moisture (satellite and stations) and water storage are compared without their mean, because layers and levels differ. At the towers the mean of soil water counts.
- Snow and soil stations lie in the United States only, and the snow stations are those within 200 m of the mean height of their cell.
- Fluorescence starts in 2018, so its climatology is fitted on the other test years; it is never a training target.
- Runoff is scored as monthly means of river basins of 1,000 to 50,000 km2 in the United States and Canada, the records at hand that flag estimated days. Those days are left out, so cold rivers lack most winter months. Gauges reached by tide or the level of a lake, where the flow turns negative, are left out. A basin counts with at least 36 months in 2015-2020 and a climatology that errs by at least 0.05 mm/day. `kge` stands beside the skill.

Rules, thresholds and the votes behind them are in the docstrings of the two scorers and of the builders in `scripts/data/landbench`.
