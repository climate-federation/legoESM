# AMIP Experiment

Atmosphere-only integration with prescribed sea surface temperature (SST) and
sea-ice concentration (SIC) from observational datasets.

## Production configuration (legoESM 1.0)

The authoritative production AMIP configuration is the **CAM6 physics suite on
the MPAS/Voronoi grid**, single-sourced in `config/amip/amip_production.yaml`
(machine paths and a ready launcher in `config/amip/amip_production.sh`):

```bash
PY=.venv/bin/python DAYS=60 OUTDIR=results/amip_prod   # your choices
source config/amip/amip_production.sh                  # sets AMIP_PATH_FLAGS
"${PY}" -u scripts/run/run_amip.py \
    --config config/amip/amip_production.yaml \
    "${AMIP_PATH_FLAGS[@]}" --days "${DAYS}" --output "${OUTDIR}"
```

What the YAML selects (read the file for every value; it is the record):

- **Grid / dycore**: MPAS Voronoi level 6 (40,962 cells, ~1.1°), CAM 32-level
  hybrid table (`vertical_coord: cam_l32`), dt 112.5 s, fp64.
- **Physics step**: every 1800 s, with three macro/micro sub-steps; radiation hourly.
- **Radiation**: RRTMG with McICA cloud overlap, no in-cloud inhomogeneity thinning.
- **Convection**: Zhang–McFarlane (CAM6 port).
- **Turbulence + cloud fraction**: prognostic CLUBB; `clouds: cam6_clubb`.
- **Microphysics**: Morrison double-moment with CAM6 MG2 in-cloud warm rain.
- **Gravity-wave drag**: McFarlane (orographic).
- **Surface**: CESM Large–Yeager bulk fluxes; interactive multilayer land.

Production arms run on 4+ GPUs. The previous production deck (Sundqvist
clouds, L36) is preserved runnable as `config/amip/amip_sundqvist_l36.yaml`.

## How to run an AMIP CMIP simulation

Production AMIP is `scripts/run/run_amip.py --config
config/amip/amip_production.yaml` plus the machine input paths of
`config/amip/amip_production.sh` (Levante) or
`config/amip/amip_production.ginsburg.sh` (Ginsburg).

`scripts/run/run_amip_smoke_deck.py` (formerly `run_amip_cmip6_deck.py`) is
NOT production: it wraps `run_amip.py` with a historical C16 Sundqvist / SBM /
Louis smoke stack on flat terrain (no land) and synthetic forcing by default,
to exercise the transient forcing plumbing (prescribed SST/SIC + GHG, ozone,
solar, aerosol, volcanic) on **every grid** (cubed-sphere, lat-lon,
Gaussian/spectral, MPAS/Voronoi).

Pick the level that matches what you want:

### A. Quickest — pipeline smoke (synthetic forcing, minutes)

Confirms the model runs end-to-end on every grid.  No data needed; the
deck auto-generates synthetic CMIP6-shape forcing.

```bash
# All 8 (grid, discretization) cases, gray radiation, 1-day each:
python scripts/validate/smoke_test_amip_all_grids.py --days 1
#   cubed_sphere/{centered,finite_volume,cdgrid}
#   latlon/{centered,finite_volume,latlon_cgrid}
#   gaussian/spectral
#   voronoi/mpas   (standard dt; integrator auto-mapped to ssp_rk54_scan)

# Or a single short run on one grid:
JAX_ENABLE_X64=1 python scripts/run/run_amip_smoke_deck.py \
    --grid-type cubed_sphere --discretization finite_volume \
    --resolution 16 --days 30 --ic default \
    --output results/amip_smoke
```

> The synthetic deck has **fake SST** (noise) — fine for a pipeline check,
> NOT scientific AMIP.  For realism use the real-data path below.

### B. Realistic — ERA5 initial condition (no credentials)

The deck default `--ic era5` pulls the initial atmospheric state from the
**public ARCO ERA5** store on GCS (no account needed), giving real winds +
moisture and avoiding the cold-start drift of the uniform IC.  ERA5 IC is
wired on cubed-sphere / lat-lon / Gaussian (MPAS falls back to the uniform
IC for now).

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip_smoke_deck.py \
    --grid-type cubed_sphere --discretization finite_volume \
    --resolution 36 --days 120 --dt-auto \
    --radiation rrtmg --ic era5 \
    --output results/amip_era5
#   --ic era5 with no --ic-path -> public ARCO ERA5 automatically.
```

### C. Faithful CMIP — real observed SST + ERA5 IC (full combination)

A scientifically-faithful AMIP run needs the four pieces together:
**correct GHG** (built-in) + **ERA5 IC** (public ARCO) + **real observed
SST** (PCMDI / input4MIPs AMIP II bcs — needs a free ESGF account to
download) + **months of spin-up** (checkpointed).

```bash
# 1. Stage + validate (prints the ESGF download steps and a ready command):
python scripts/data/stage_amip_realdata.py --print-esgf
python scripts/data/stage_amip_realdata.py --sst-file /data/tosbcs_input4MIPs_*.nc

# 2. One 30-year run with real SST + ERA5 IC:
JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 python scripts/run/run_amip_smoke_deck.py \
    --grid-type cubed_sphere --discretization finite_volume \
    --resolution 36 --days 10950 --dt-auto \
    --rad-update-steps 18 --diag-days 30 --checkpoint-days 365 \
    --radiation rrtmg --ic era5 \
    --sst-file /data/tosbcs_input4MIPs_*_PCMDI-AMIP-1-1-9_gn_*.nc \
    --output results/amip30y_cube

# 3. Or all four grids, checkpointed + resumable, via the launcher:
export ERA5_IC_PATH=gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3
export SST_FILE=/data/tosbcs_input4MIPs_*_PCMDI-AMIP-1-1-9_gn_*.nc
bash scripts/run/run_amip30y_allgrids_local.sh
```

The deck defaults the real-SST var/unit flags to the input4MIPs convention
(`tosbcs` in K, `siconcbcs` in %); the loader's units-attribute guard
rejects a wrong file/flag combination loudly.

### Deck physics defaults

The deck's defaults (override any with the matching flag; this is NOT the
CAM6 production configuration above): **RRTMG correlated-k** radiation,
**Morrison double-moment** microphysics, **Sundqvist** cloud fraction,
**SBM** convection, **Louis** PBL, **McFarlane (orographic)** GWD, with
**aerosol→CCN** coupling (Andreae 2009) and **zenith-dependent ocean albedo**
(Briegleb 1992) on the pipeline grids.
`--dt-auto` picks each grid's stability-ladder timestep (C36→150 s,
latlon72→75 s, T47→150 s, voronoi→300 s) so long runs cannot blow up.

### 2.5° resolution per grid

| Grid | `--grid-type / --discretization` | `--resolution` |
|------|----------------------------------|----------------|
| Cubed-sphere | `cubed_sphere / finite_volume` | `36` (C36) |
| Lat-lon | `latlon / finite_volume` | `72` |
| Gaussian | `gaussian / spectral` | `47` (T47) |
| Voronoi/MPAS | `voronoi / mpas` | `5` (level 5) |

### Forcing files

`forcing_amip/` holds the six CMIP6-schema files (auto-generated synthetic
when missing, or drop real input4MIPs files in with these names):

| File | Purpose | Schema reference |
|------|---------|------------------|
| `sst_sic_amip_<sy>-<ey>.nc` | SST + SIC monthly | HadISST (or `--sst-file` for input4MIPs AMIP II bcs) |
| `ghg_amip_<sy>-<ey>.nc` | Annual GHG | input4MIPs `greenhouse_historical_plus` |
| `ozone_amip_clim.nc` (or `_<sy>-<ey>.nc`) | Ozone clim or interannual | input4MIPs vmro3 (CCMI-1-0) |
| `solar_amip_<sy>-<ey>.nc` | Daily TSI + 14-band | MPI-M `swflux_14band_cmip6_*` |
| `aerosol_amip_clim.nc` | Monthly zonal AOD | Kinne |
| `volcanic_amip_<sy>-<ey>.nc` | Volcanic AOD | CMIP6 `bc_aeropt_cmip6_volc_*` |

Regenerate / seed the synthetic deck (non-SST channels are units-correct):

```bash
python scripts/data/generate_amip_forcing.py --out forcing_amip \
    --start-year 1979 --end-year 2014
```

### Validate a finished run

```bash
python scripts/validate/validate_amip_run.py results/amip30y_cube
```

See [`amip_cmip_allgrids.md`](amip_cmip_allgrids.md) for the all-grids
forcing/physics-wiring runbook and [`forcing/AMIP.md`](forcing/AMIP.md) for
the build trace.

## Overview

The AMIP driver (`scripts/run/run_amip.py`) couples the components below.
Defaults shown are the bare-CLI defaults; production runs set every scheme
explicitly through `--config` (see above).

- **Dynamics**: `--grid-type {cubed_sphere,gaussian,latlon,mpas}` (default
  `cubed_sphere`) with `--discretization`; `--vertical-coord {sigma,hybrid,cam_l32}`
- **Radiation**: `--radiation {none,gray,rrtmgp,rrtmg}` (default `gray`)
  - **Gray**: Two-stream (Frierson 2006) with moisture-dependent LW optical depth
  - **RRTMGP** (`rrtmgp`; `rrtmg` is an alias for the same scheme): correlated-k
    (Pincus et al. 2019) via bundled jax-rrtmgp
  - Optional diurnal cycle (`--diurnal-cycle`) with instantaneous solar zenith angle
- **Convection**: `--convection` (default `tiedtke`; production `zhang_mcfarlane`)
- **Turbulence**: `--turbulence` (default `louis`; production `clubb`)
- **Surface fluxes**: `--surface-bulk-scheme {constant,coare3,large_yeager,large_yeager_cesm}` (default `constant`)
- **Clouds**: `--clouds {none,sundqvist,xu_randall,cam6_clubb}` (default `xu_randall`)
- **Microphysics**: `--microphysics {none,kessler,sundqvist,seifert_beheng,morrison,thompson,p3,sdm,fast_sbm}` (default `sundqvist`)
- **Gravity-wave drag**: `--gravity-wave-drag` (default `mcfarlane`; `+`-joined compositions such as `hines+mcfarlane` accepted)
- **Ozone**: `--ozone-source {standard,analytical,mls,none}` or `--ozone-forcing external --ozone-file …`
- **GHG / aerosol**: `--ghg-forcing {constant,external}`, `--aerosol-forcing {off,external}`, `--aerosol-ccn`
- **Land**: `--use-multilayer-land` (interactive Richards land; production on)
- **Surface**: Prescribed SST + SIC from NetCDF, blending surface temperature,
  albedo, and emissivity
- **Diagnostics**: Energy budget tracking, optional monthly-mean accumulation (`--monthly-means`)

## Radiation modes

### Gray radiation (default)

The Frierson (2006) gray two-stream scheme:
- LW optical depth depends on latitude and moisture: dtau_k = tau_moist_coeff * q_v * dp_k / g [m²/kg]
- SW uses Beer-Lambert absorption (no scattering)
- Seasonal solar cycle; daily-mean insolation (default) or diurnal cycle
- Fast, stable, well-tested; suitable for idealized experiments

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip.py \
    --radiation gray \
    --dataset cobe --forcing-path /path/to/COBE-SST2.nc \
    --days 30 --resolution 16 --dt 600
```

### RRTMG radiation

RRTMGP correlated-k radiation (Pincus et al. 2019):
- 128 LW g-points, 112 SW g-points
- Full gas absorption: H2O (interactive), CO2, CH4, N2O, O3
- Seasonal solar geometry; daily-mean (default) or diurnal cycle cos zenith
- Sea-ice/ocean blended surface albedo and emissivity
- Optional cloud-radiation coupling (Sundqvist or Xu-Randall cloud fraction)
- Analytical ozone profile with latitude dependence

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip.py \
    --radiation rrtmg \
    --dataset cobe --forcing-path /path/to/COBE-SST2.nc \
    --days 30 --resolution 16 --dt 600 \
    --co2-ppmv 415 --ch4-ppbv 1900 --n2o-ppbv 332
```

#### RRTMG atmospheric composition

| Species | Status | Source | Notes |
|---------|--------|--------|-------|
| H2O | **Active, interactive** | Prognostic q_v | Radiatively coupled to dynamics |
| CO2 | **Active, prescribed** | CLI `--co2-ppmv` | Default 415 ppmv; uniform in space and time |
| CH4 | **Active, prescribed** | CLI `--ch4-ppbv` | Default 1900 ppbv; uniform |
| N2O | **Active, prescribed** | CLI `--n2o-ppbv` | Default 332 ppbv; uniform |
| O3 | **Active, prescribed** | `--ozone-source` | `standard` (US Std Atm), `analytical` (lat-dependent Gaussian), `mls` (SAM RCEMIP MLS climatology), or `none` |
| CFCs | Not included | — | Not in current gas optics files |
| Clouds | **Active (optional)** | `--clouds` | `none` (clear-sky), `sundqvist`, `xu_randall`, or `cam6_clubb`; coupled to RRTMG cloud optics |
| Aerosols | **Active (optional)** | `--aerosol-forcing external` | Kinne-style AOD with per-shortwave-band SSA/asymmetry; volcanic via `--volcanic-aerosol-file` |

#### RRTMG scientific limitations

1. **Inline ozone by default**: without `--ozone-forcing external` the O3
   profile is a fixed analytical/standard profile with no seasonal cycle or
   chemistry. Pass a CMIP6 `vmro3` file for a real climatology.

2. **Aerosols off by default**: aerosol direct and CCN effects need
   `--aerosol-forcing external` (and `--aerosol-ccn`).

3. **Uniform well-mixed gases**: CO2, CH4, N2O are spatially uniform. They
   are constant (CLI flags) unless `--ghg-forcing external --ghg-file …`
   supplies a time series.

#### Radiation update interval

For performance, RRTMG can be called less frequently than every dynamics step:

```bash
--rad-update-steps 6   # recompute radiation every 6 steps (= 1 hour at dt=600s)
```

Between radiation calls, the heating rate tendencies are held constant. This
is standard practice in GCMs (CESM uses 1-hour radiation cadence). For gray
radiation, every-step calling is fast enough that sub-cycling is unnecessary.

## Required forcing file structure

The NetCDF file must contain:

| Variable | Description | Units |
|----------|-------------|-------|
| SST      | Sea surface temperature | K or C (see presets) |
| SIC      | Sea-ice concentration | fraction or % (see presets) |
| lat      | Latitude | degrees N |
| lon      | Longitude | degrees E |
| time     | Time coordinate | datetime64 or numeric days |

Variable names depend on the dataset preset.

## Supported presets

| Preset | SST var | SIC var | SST units | SIC units | Source |
|--------|---------|---------|-----------|-----------|--------|
| `cobe` | `SST_cpl` | `ice_cov` | K | % | COBE-SST2 (PCMDI) |
| `hadisst` | `sst` | `sic` | C | fraction | Met Office HadISST |
| `custom` | user-specified | user-specified | user-specified | user-specified | Any NetCDF |

## Example commands

### Gray radiation (default, fast)

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip.py \
    --dataset cobe \
    --forcing-path /path/to/MODEL.SST.COBE-SST2.nc \
    --days 30 --resolution 16 --dt 600
```

### RRTMG radiation with checkpointing

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip.py \
    --radiation rrtmg \
    --dataset hadisst \
    --forcing-path /path/to/HadISST_sst.nc \
    --days 365 --resolution 24 --dt 450 \
    --rad-update-steps 6 \
    --checkpoint-days 30 \
    --output results/amip_rrtmg_1yr
```

### RRTMG with doubled CO2

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip.py \
    --radiation rrtmg \
    --dataset cobe \
    --forcing-path /path/to/COBE-SST2.nc \
    --co2-ppmv 830 \
    --days 200
```

### Full-physics RRTMG with clouds and diurnal cycle

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip.py \
    --radiation rrtmg \
    --dataset cobe \
    --forcing-path /path/to/COBE-SST2.nc \
    --days 365 --resolution 48 --nlev 40 --dt 450 \
    --diurnal-cycle \
    --ozone-source analytical \
    --clouds xu_randall \
    --microphysics kessler \
    --monthly-means \
    --rad-update-steps 3 \
    --checkpoint-days 30 \
    --output results/amip_full_physics
```

### Long C48 AMIP (not the production configuration)

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip.py \
    --radiation rrtmg \
    --dataset cobe --forcing-path /path/to/COBE-SST2.nc \
    --days 3650 --resolution 48 --nlev 40 --dt 450 \
    --diurnal-cycle \
    --ozone-source analytical \
    --clouds xu_randall \
    --microphysics kessler \
    --monthly-means \
    --rad-update-steps 6 \
    --checkpoint-days 30 \
    --output results/amip_production_10yr
```

This runs C48/L40 with RRTMG, diurnal cycle, analytical ozone, Xu-Randall
clouds, Kessler microphysics, and monthly-mean diagnostics.

### Restart from checkpoint

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip.py \
    --restart-from results/amip_rrtmg_1yr/checkpoint_day_0030.npz \
    --forcing-path /path/to/HadISST_sst.nc \
    --days 365
```

## Expected outputs

Each run creates a timestamped subdirectory under `results/amip/` (or the
path given by `--output`) containing:

| File | Description |
|------|-------------|
| `experiment_config.json` | Serialized `AMIPExperimentConfig` for reproducibility |
| `results.txt` | Configuration, radiation scheme, diagnostics table, wall time |
| `timeseries.npz` | NumPy archive with all time series arrays |
| `amip_timeseries.png` | 8-panel time series (SST, SIC, T, wind, precip, CWV, TOA fluxes, p_s) |
| `amip_final_state.png` | Global lat-lon maps (SST, SIC, T_low, q_v, precip, TOA net, sfc net, wind) |
| `amip_snapshots.png` | Lat-lon snapshot evolution with radiative fields |
| `amip_profiles.png` | Vertical profile evolution (T, q_v) |
| `checkpoint_day_NNNN.npz` | Checkpoint files (if `--checkpoint-days` > 0) |
| `checkpoint_final.npz` | Final checkpoint (if checkpointing enabled) |
| `monthly_means.npz` | Zonal/global monthly means (if `--monthly-means` enabled) |

## Diagnostics

### Active diagnostics

| Diagnostic | Description | Available in |
|------------|-------------|--------------|
| Global-mean SST, SIC | Prescribed boundary conditions | Both |
| Global-mean T_atm, T_low | Atmospheric temperature | Both |
| Max wind speed | Stability monitor | Both |
| Precipitation | Convective + large-scale [mm/day] | Both |
| CWV | Column water vapor [kg/m2] | Both |
| TOA SW up | Reflected shortwave at TOA [W/m2] | Both |
| TOA LW up | Outgoing longwave at TOA [W/m2] | Both |
| Surface SW net | Net shortwave at surface [W/m2] | Both |
| Surface LW net | Net longwave at surface [W/m2] | Both |
| Mean surface pressure | Dry-mass conservation proxy [Pa] | Both |
| Vertical profiles | T(sigma) and q_v(sigma) | Both |
| 2D snapshots | Maps at selected days | Both |
| TOA net radiation | R_TOA = SW↓ - SW↑ - LW↑ [W/m²] | Both |
| Column energy | Moist static energy [J/m²] | Both |
| Energy tendency dE/dt | Column energy change rate [W/m²] | Both |
| Energy residual | R_TOA − dE/dt [W/m²] | Both |
| Monthly zonal means | Latitude-binned monthly averages | `--monthly-means` |
| Monthly profiles | Zonal-mean T, u, q_v profiles | `--monthly-means` |

### Component status

| Component | Status | Notes |
|-----------|--------|-------|
| SST/SIC forcing | **Active** | COBE-SST2, HadISST presets; custom supported |
| Gray radiation | **Active** | Frierson 2006, moist LW OD, seasonal solar |
| RRTMG radiation | **Active** | Correlated-k, H2O+CO2+CH4+N2O+O3, all-sky with cloud optics |
| Convection | **Active** | `--convection` (Tiedtke default; ZM, Bechtold, SBM, KF, Emanuel, …) |
| BL exchange | **Active** | Bulk aerodynamic (constant default); COARE3/LY04/CESM-LY via `--surface-bulk-scheme` |
| Large-scale condensation | **Active** | Saturation adjustment |
| Rayleigh friction | **Active** | BL + free-atmosphere drag |
| Checkpoint/restart | **Active** | NPZ-based, reproducible |
| Experiment config | **Active** | JSON-serializable `AMIPExperimentConfig` |
| Diurnal cycle | **Active** | Instantaneous cos(SZA) per column; `--diurnal-cycle` |
| Cloud-radiation coupling | **Active** | Sundqvist or Xu-Randall cloud fraction → RRTMG optics |
| Microphysics | **Active** | Sundqvist default; Kessler, Morrison (MG2/SAM), Thompson, P3, … via `--microphysics` |
| Ozone | **Active** | Standard (US Std Atm), analytical (lat-dependent), or MLS climatology; `--ozone-source` |
| Dynamic albedo | **Active** | Temperature/zenith-dependent ice+snow albedo; `--dynamic-albedo` |
| Energy budget | **Active** | Online column energy, TOA balance, residual tracking |
| Monthly means | **Active** | Zonal-mean and global-mean monthly accumulation; `--monthly-means` |
| GHG time-varying | **Active** | `GHGConfig(source="file")` with NetCDF time interpolation |
| Experiment templates | **Active** | piControl, historical, SSP2-4.5, SSP5-8.5, AMIP, 1pctCO₂; `create_experiment_config()` |
| CMOR output | **Active** | CF-1.8/CMIP6 DRS NetCDF via `CFWriter`; 27 CMOR variables |
| Restart/reproducibility | **Active** | SHA-256 state digests, config hashes; `verify_reproducibility()` |
| Tuning validation | **Active** | `validate_tuning()` checks CFL, ranges, conflicts |
| Ozone from file | **Active** | `--ozone-forcing external --ozone-file …` (CMIP6 `vmro3`, climatology or interannual) |
| Aerosol from file | **Active** | `--aerosol-forcing external --aerosol-file …`; CCN coupling via `--aerosol-ccn` |
| Solar TSI variation | **Active** | `SolarConfig(source="file")` with NetCDF time interpolation |

## Recommended stable settings

For a first run:

- **Resolution**: C16/L20 (fast, stable)
- **Time step**: 600 s (safe for C16; use 450 s for C24, 300 s for C48)
- **Duration**: 30 days for testing, 200+ days for spinup
- **Diagnostics**: every 5 days (`--diag-days 5`)
- **Radiation**: `gray` for fast iteration, `rrtmg` for realistic forcing
- **Radiation cadence**: every step for gray; `--rad-update-steps 6` for RRTMG at C16

The hydrostatic centered discretization is the most stable and well-tested
path. The FV cubed-sphere path has been validated for 365-day integrations at
C16/L20 (LW_TOA ≈ 236 W/m², precip ≈ 4 mm/day). FC-Gram and C-grid variants
are available but not yet validated for AMIP-length runs.

## CLI reference

```
# Grid and integration
--config PATH                     YAML run config (e.g. config/amip/amip_production.yaml)
--grid-type {cubed_sphere,gaussian,latlon,mpas}  Grid (default: cubed_sphere)
--resolution INT                  Grid resolution (default: 16)
--nlev INT                        Number of vertical levels (default: 40)
--dt FLOAT                        Time step [seconds] (default: 600)
--days INT                        Integration length [days] (default: 200)
--start-day FLOAT                 Start day within forcing record
--diag-days FLOAT                 Diagnostic output interval [days] (default: 5)

# Forcing
--dataset {cobe,hadisst,custom,analytical}  Forcing dataset preset (default: analytical)
--forcing-path PATH               Path to NetCDF forcing file (required for cobe/hadisst/custom)
--sst-var NAME                    SST variable name (custom only)
--sic-var NAME                    SIC variable name (custom only)
--sst-offset FLOAT                Additive offset for SST (e.g., 273.15)
--sic-scale FLOAT                 Multiplicative scale for SIC (e.g., 0.01)

# Radiation
--radiation {none,gray,rrtmgp,rrtmg}  Radiation scheme (default: gray)
--rad-update-steps INT            Radiation call frequency [steps] (default: 1)
--diurnal-cycle                   Use instantaneous solar zenith angle (default: off)
--co2-ppmv FLOAT                  CO2 concentration [ppmv] for RRTMG (default: 415)
--ch4-ppbv FLOAT                  CH4 concentration [ppbv] for RRTMG (default: 1900)
--n2o-ppbv FLOAT                  N2O concentration [ppbv] for RRTMG (default: 332)
--ozone-source {standard,analytical,mls,none}  Ozone profile (default: standard)
--clouds {none,sundqvist,xu_randall,cam6_clubb}  Cloud fraction scheme (default: xu_randall)

# Physics
--microphysics {none,kessler,sundqvist,seifert_beheng,morrison,thompson,p3,sdm,fast_sbm}
                                           Microphysics (run_amip default: sundqvist; deck default: morrison)
--convection NAME                 Convection scheme (default: tiedtke)
--turbulence NAME                 Turbulence scheme (default: louis)
--gravity-wave-drag SPEC          GWD scheme or "+"-joined composition (default: mcfarlane)
--dynamic-albedo                  Temperature/zenith-dependent surface albedo (default: off)

# Diagnostics
--monthly-means                   Accumulate zonal/global monthly means (default: off)

# I/O
--output PATH                     Output directory
--checkpoint-days INT             Checkpoint interval [days]; 0 = off (default)
--restart-from PATH               Restart from checkpoint .npz file
```

## Post-run validation

The `scripts/validate/validate_amip_run.py` script checks run output against observational
targets:

```bash
python scripts/validate/validate_amip_run.py results/amip_run/
```

### Validation targets

| Metric | Target range | Observed | Unit |
|--------|-------------|----------|------|
| Global mean T_2m | 287–289 | ~288 | K |
| Global mean precipitation | 2.5–3.0 | ~2.7 | mm/day |
| Net TOA imbalance | < 1 | ~0.5 | W/m² |
| OLR | 235–245 | ~240 | W/m² |

The script also checks for a subtropical jet at ~30° lat, reasonable
equatorial/polar temperatures, and ITCZ position.

<!-- BEGIN compare_runs.py (generated; do not edit by hand) -->
## Test-run comparison (generated 2026-10-31 by compare_runs.py; do not edit by hand)

Control: `control`; scored calendar month(s) [1] only; clear-sky ref: total-region.

Full report (HTML, all figures): `/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/report.html`

- Bias = run minus observation over the cells where the control, the run and the observation all carry a value (cos-lat weights); rsutcs/rlutcs over the observation's cells. References: CERES-EBAF (rsut, rlut, CRE, clear-sky), GPCP (pr, mm/day), ERA5 (tas, prw), MAC-LWP (lwp, ocean only), CALIPSO-GOCCP (low_cf: model value from the final checkpoint, one instant, 700-950 hPa max cloud fraction vs lidar 680-1000 hPa), ESA-CCI (clt). Observations are multi-year climatologies of the run's calendar month; a 30-day run against them is weather-noise limited -- read the run-minus-control column.
- CMIP6 rank = 1 + number of CMIP6 AMIP models (r1 member each, same months) whose global area-weighted RMS bias is smaller than legoESM's, out of N + 1 (cmip6_ensemble_bias.rank_of); albedo = rsut/rsdt.
- Wall time per simulated day = whole-job wall time (start-up and compilation included) / days.
- low_cf for res4: n/a: MPAS level differs from the mesh file.
- low_cf for res5: n/a: MPAS level differs from the mesh file.

### Runs

| run | commit | start / days | wall s per sim day | CMOR grid scored | settings differing from control |
|---|---|---|---|---|---|
| control (control) | 5ffd6e9b9f | 1979 day 0.0 / 45 | 386 | 5 deg | (control) |
| land_none | 5ffd6e9b9f | 1979 day 0.0 / 30 | 116 | 5 deg | days: 45->30; land_beta_soil: True->False; land_calibrated_physics: True->False; land_canopy_most_n_iters: 10->None; land_canopy_rh_cap_smoothing_width: 0.01->None; land_canopy_zeta_cap_smoothing_width: 0.05->None; land_mask_path: '/work/bb1596/b309178/diffESM/legoesm_ap/data/clm/sftlf_clm_1.9x2.5.nc'->''; land_soil_freeze_thaw: True->False; land_stress_from_land: True->None; land_surface_scheme: 'two_leaf'->'simple_seb'; land_update_seconds: 1800.0->0.0; ocean_flux_on_ocean_surface: True->False; use_multilayer_land: True->False |
| conv_bechtold | 5ffd6e9b9f | 1979 day 0.0 / 30 | 393 | 5 deg | convection: 'zhang_mcfarlane'->'bechtold'; days: 45->30; zm_alfa: 0.1->None; zm_c0_lnd: 0.0075->None; zm_c0_ocn: 0.03->None; zm_capelmt: 70.0->None; zm_detrain_number_width_kgkg_s: 1e-12->None; zm_detrain_phase_width_K: 0.1->None; zm_dmpdz: -0.001->None; zm_ke: 5e-06->None; zm_momcd: 0.7->None; zm_momcu: 0.7->None; zm_tau: 3600.0->None; zm_tiedke_add: 0.5->None |
| res4 | 5ffd6e9b9f | 1979 day 0.0 / 30 | 99 | 5 deg | days: 45->30; dycore.dt: 112.5->450.0; grid.resolution: 6->4; land_ic_path: '/work/bb1596/b309178/diffESM/legoesm_ap_main/data/lmip_soil_ic/soil_ic_mpas6_era5T_19790101.npz'->'/work/bb1596/b309178/diffESM/amip_runs/cmp/land_ic/soil_ic_mpas4_era5T_19790101.npz'; physics_update_steps: 16->4; rad_update_steps: 32->8 |
| res5 | 5ffd6e9b9f | 1979 day 0.0 / 30 | 165 | 2.5 deg, area-weighted binned to 5 deg | days: 45->30; dycore.dt: 112.5->225.0; grid.resolution: 6->5; land_ic_path: '/work/bb1596/b309178/diffESM/legoesm_ap_main/data/lmip_soil_ic/soil_ic_mpas6_era5T_19790101.npz'->'/work/bb1596/b309178/diffESM/amip_runs/cmp/land_ic/soil_ic_mpas5_era5T_19790101.npz'; physics_update_steps: 16->8; rad_update_steps: 32->16 |
| ice250 | 5ffd6e9b9f | 1979 day 0.0 / 30 | 396 | 5 deg | days: 45->30; morrison_ice_snow_d_auto: 0.0005->0.00025 |
| ctl1027_ff80859 | ff80859747 | 1979 day 0.0 / 30 | 397 | 5 deg | days: 45->30; rrtmgp_use_scan: True->None; sundqvist_auto_rate: 0.00015->0.001; bechtold_ifs_shallow_nosupply: removed (was 'zero'); bechtold_use_ifs_ascent: removed (was False); cam6_aerosol_number_scale: removed (was 1.0); clubb_c1: removed (was 1.0); clubb_c12: removed (was 1.0); clubb_c2rt: removed (was 1.0); clubb_c2rtthl: removed (was 1.3); clubb_c2thl: removed (was 1.0); clubb_c4: removed (was 5.2); clubb_c6rt: removed (was 4.0); clubb_c6rtb: removed (was 6.0); clubb_c6thl: removed (was 4.0); clubb_c6thlb: removed (was 6.0); clubb_c7: removed (was 0.5); clubb_c_k: removed (was 0.2); clubb_c_k1: removed (was 0.75); clubb_c_k2: removed (was 0.125); clubb_c_k6: removed (was 0.375); clubb_c_k8: removed (was 1.25); clubb_c_k9: removed (was 0.25); clubb_c_uu_buoy: removed (was 0.3); clubb_c_uu_shr: removed (was 0.3); clubb_c_wp3_pr_turb: removed (was 0.4); clubb_lambda0_stability_coef: removed (was 0.04); clubb_lmin_coef: removed (was 0.1); clubb_mu: removed (was 0.001); clubb_nu1: removed (was 20.0); clubb_nu2: removed (was 5.0); clubb_nu6: removed (was 5.0); clubb_nu8: removed (was 20.0); clubb_nu9: removed (was 20.0); land_fraction_era5_zarr: removed (was ''); land_fraction_source: removed (was 'topography'); morrison_N_i0: removed (was 5.0); morrison_cooper_a: removed (was 0.304); morrison_rain_vent_f1: removed (was 0.78); morrison_rain_vent_f2: removed (was 0.308); zm_alfa: removed (was 0.1); zm_detrain_number_width_kgkg_s: removed (was 1e-12); zm_detrain_phase_width_K: removed (was 0.1); zm_momcd: removed (was 0.7); zm_momcu: removed (was 0.7); zm_tiedke_add: removed (was 0.5); zm_detrain_number_source: new = True |
| fct_a64e8fd | a64e8fdfa6 | 1979 day 0.0 / 30 | 402 | 5 deg | days: 45->30; rrtmgp_use_scan: True->None; sundqvist_auto_rate: 0.00015->0.001; bechtold_ifs_shallow_nosupply: removed (was 'zero'); bechtold_use_ifs_ascent: removed (was False); land_fraction_era5_zarr: removed (was ''); land_fraction_source: removed (was 'topography'); zm_detrain_number_width_kgkg_s: removed (was 1e-12); zm_detrain_phase_width_K: removed (was 0.1); dycore.mpas_fct_limiter_sharpness: new = 8.0; dycore.mpas_tracer_advection: new = 'fct_pd'; zm_detrain_number_source: new = True |

### Global biases

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | -7.16 | -14.3 | -7.12 | -12.1 | -4.93 | -5.47 | +1.69 | -5.91 | +1.25 | -19.6 | -12.4 | -6.69 | +0.473 | -5.92 | +1.24 |
| rlut | -11.2 | -9.7 | +1.54 | -12.1 | -0.917 | -10.9 | +0.375 | -12.9 | -1.65 | +0.128 | +11.4 | -11.4 | -0.138 | -11.7 | -0.443 |
| rsutcs | -0.594 | -4.59 | -4 | -0.426 | +0.168 | +1.71 | +2.31 | -0.0453 | +0.549 | -0.427 | +0.168 | -0.438 | +0.156 | -0.586 | +0.00835 |
| rlutcs | -7.04 | -6.54 | +0.496 | -4.3 | +2.74 | -9.14 | -2.1 | -7.93 | -0.898 | -6.99 | +0.0443 | -7.04 | +0.000301 | -7 | +0.0329 |
| swcre | +6.57 | +9.69 | +3.12 | +11.7 | +5.1 | +7.18 | +0.613 | +5.87 | -0.698 | +19.1 | +12.6 | +6.25 | -0.317 | +5.33 | -1.23 |
| lwcre | +4.19 | +3.16 | -1.04 | +7.85 | +3.65 | +1.72 | -2.47 | +4.94 | +0.749 | -7.12 | -11.3 | +4.33 | +0.139 | +4.67 | +0.476 |
| pr | -0.689 | -0.618 | +0.0715 | -0.667 | +0.0223 | -1.15 | -0.457 | -0.865 | -0.176 | -0.611 | +0.0786 | -0.7 | -0.0108 | -0.69 | -0.0013 |
| tas | -0.847 | +0.0621 | +0.909 | -1.05 | -0.204 | -3.5 | -2.65 | -1.34 | -0.491 | -1.27 | -0.426 | -0.939 | -0.0915 | -0.942 | -0.095 |
| prw | +1.37 | +1.4 | +0.028 | -1.46 | -2.83 | -0.961 | -2.33 | +0.905 | -0.465 | +0.531 | -0.839 | +1.38 | +0.00815 | +1.35 | -0.0216 |
| lwp | -0.0513 | -0.0541 | -0.00281 | -0.0528 | -0.00154 | -0.0577 | -0.00639 | -0.0533 | -0.00201 | -0.0564 | -0.00514 | -0.0516 | -0.000307 | -0.0506 | +0.000636 |
| low_cf | -0.194 | -0.176 | +0.0184 | -0.197 | -0.00342 | n/a | n/a | n/a | n/a | -0.202 | -0.00766 | -0.189 | +0.00467 | -0.172 | +0.022 |
| clt | -0.00267 | -0.464 | -0.461 | +3.39 | +3.39 | -2.94 | -2.94 | +0.312 | +0.314 | -5.32 | -5.32 | -0.072 | -0.0693 | +2.14 | +2.14 |

<details><summary>Regional biases</summary>

**ITCZ 10S-10N**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | -1.64 | -10.9 | -9.24 | -10.1 | -8.43 | +4.63 | +6.27 | -2.87 | -1.23 | -21 | -19.3 | +0.0917 | +1.73 | -0.25 | +1.39 |
| rlut | -17.9 | -12.4 | +5.49 | -26.3 | -8.37 | -15 | +2.9 | -15.5 | +2.43 | -1.56 | +16.4 | -19 | -1.08 | -18.9 | -0.992 |
| rsutcs | -4.54 | -4.07 | +0.475 | -4.08 | +0.456 | -2.41 | +2.13 | -4.14 | +0.403 | -4.4 | +0.141 | -4.36 | +0.184 | -4.52 | +0.0189 |
| rlutcs | -8.65 | -9.73 | -1.08 | +1.18 | +9.83 | -2.91 | +5.74 | -7 | +1.66 | -6.47 | +2.18 | -8.68 | -0.0283 | -8.75 | -0.0984 |
| swcre | -2.9 | +6.81 | +9.71 | +5.98 | +8.88 | -7.04 | -4.14 | -1.26 | +1.64 | +16.6 | +19.5 | -4.45 | -1.55 | -4.27 | -1.37 |
| lwcre | +9.27 | +2.7 | -6.57 | +27.5 | +18.2 | +12.1 | +2.84 | +8.5 | -0.772 | -4.92 | -14.2 | +10.3 | +1.05 | +10.2 | +0.893 |
| pr | -0.753 | -0.655 | +0.0982 | -0.521 | +0.232 | -1.7 | -0.951 | -1.25 | -0.497 | -0.61 | +0.143 | -0.7 | +0.0525 | -0.835 | -0.0821 |
| tas | -1.01 | -1.55 | -0.542 | -1.16 | -0.147 | -2.28 | -1.27 | -1.19 | -0.177 | -1.14 | -0.134 | -1.07 | -0.0648 | -1.07 | -0.0619 |
| prw | +2.88 | +1.63 | -1.25 | -5.92 | -8.8 | -4.56 | -7.44 | +0.599 | -2.28 | +0.693 | -2.19 | +2.86 | -0.028 | +2.89 | +0.00931 |
| lwp | -0.0854 | -0.0855 | -0.00011 | -0.0891 | -0.0037 | -0.0809 | +0.0045 | -0.0855 | -3.8e-05 | -0.0878 | -0.00233 | -0.0848 | +0.000597 | -0.0848 | +0.000585 |
| low_cf | -0.198 | -0.205 | -0.00775 | -0.212 | -0.0148 | n/a | n/a | n/a | n/a | -0.222 | -0.024 | -0.212 | -0.0146 | -0.19 | +0.0073 |
| clt | +4.81 | -2.43 | -7.24 | +15.5 | +10.7 | -0.285 | -5.09 | +2.86 | -1.95 | -1.5 | -6.31 | +5.81 | +1 | +8.05 | +3.24 |

**trades 10-30N**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | +3.01 | +9.23 | +6.22 | +4.17 | +1.16 | +7.9 | +4.89 | +6.79 | +3.78 | -5.96 | -8.97 | +3.74 | +0.732 | +4.3 | +1.29 |
| rlut | -17.8 | -32.4 | -14.6 | -20 | -2.19 | -20.2 | -2.39 | -23.2 | -5.35 | -5.04 | +12.8 | -17.9 | -0.0822 | -19.1 | -1.24 |
| rsutcs | +0.426 | -1.82 | -2.25 | +0.492 | +0.0665 | +1.32 | +0.895 | +0.609 | +0.183 | +0.381 | -0.0448 | +1.23 | +0.802 | +0.28 | -0.146 |
| rlutcs | -9.61 | -11.9 | -2.25 | -8.54 | +1.07 | -12.8 | -3.18 | -11.8 | -2.18 | -9.47 | +0.133 | -9.53 | +0.071 | -9.83 | -0.224 |
| swcre | -2.58 | -11 | -8.46 | -3.68 | -1.09 | -6.58 | -3.99 | -6.18 | -3.6 | +6.34 | +8.92 | -2.52 | +0.0693 | -4.02 | -1.44 |
| lwcre | +8.21 | +20.5 | +12.3 | +11.5 | +3.26 | +7.42 | -0.79 | +11.4 | +3.17 | -4.43 | -12.6 | +8.36 | +0.153 | +9.22 | +1.02 |
| pr | -0.344 | +0.623 | +0.967 | -0.359 | -0.0157 | +0.141 | +0.485 | -0.219 | +0.125 | -0.222 | +0.121 | -0.335 | +0.00871 | -0.293 | +0.0507 |
| tas | -1.93 | -0.695 | +1.24 | -2.13 | -0.197 | -3.17 | -1.23 | -2.07 | -0.136 | -2.07 | -0.134 | -1.99 | -0.0537 | -2.01 | -0.0799 |
| prw | +1.72 | +5.87 | +4.15 | -0.626 | -2.34 | +1.74 | +0.0199 | +2.11 | +0.394 | +1.06 | -0.661 | +1.85 | +0.129 | +1.88 | +0.162 |
| lwp | -0.0332 | -0.0391 | -0.00595 | -0.0347 | -0.00149 | -0.0414 | -0.00823 | -0.0387 | -0.00552 | -0.0443 | -0.0111 | -0.034 | -0.000817 | -0.0335 | -0.000286 |
| low_cf | -0.236 | -0.123 | +0.113 | -0.163 | +0.0726 | n/a | n/a | n/a | n/a | -0.196 | +0.0395 | -0.189 | +0.047 | -0.189 | +0.0469 |
| clt | -0.781 | +9.54 | +10.3 | +8.4 | +9.18 | -0.0378 | +0.743 | +4.78 | +5.56 | -8.77 | -7.99 | -0.779 | +0.00142 | +1.03 | +1.81 |

**trades 10-30S**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | -8.52 | -21.8 | -13.3 | -24.7 | -16.2 | -8.56 | -0.0441 | -5.28 | +3.24 | -29 | -20.5 | -9.1 | -0.583 | -5.7 | +2.81 |
| rlut | -20 | -9.86 | +10.1 | -17.6 | +2.39 | -12.3 | +7.63 | -23.4 | -3.48 | -1.74 | +18.2 | -20 | -0.00191 | -23.4 | -3.45 |
| rsutcs | -5.05 | -4.42 | +0.629 | -5.12 | -0.0711 | -3.06 | +1.99 | -4.57 | +0.478 | -4.89 | +0.162 | -5 | +0.0527 | -4.97 | +0.0818 |
| rlutcs | -7.34 | -9.7 | -2.36 | -1.36 | +5.99 | -5.96 | +1.38 | -7.52 | -0.18 | -5.68 | +1.66 | -7.45 | -0.107 | -7.47 | -0.132 |
| swcre | +3.46 | +17.4 | +13.9 | +19.6 | +16.2 | +5.5 | +2.03 | +0.701 | -2.76 | +24.2 | +20.7 | +4.1 | +0.636 | +0.733 | -2.73 |
| lwcre | +12.6 | +0.161 | -12.5 | +16.2 | +3.59 | +6.36 | -6.25 | +15.9 | +3.3 | -3.94 | -16.6 | +12.5 | -0.105 | +15.9 | +3.31 |
| pr | -0.87 | -1.74 | -0.874 | -0.543 | +0.328 | -1.41 | -0.539 | -0.979 | -0.109 | -0.61 | +0.26 | -1.02 | -0.15 | -0.831 | +0.0396 |
| tas | -1.2 | -2.6 | -1.4 | -1.34 | -0.137 | -2.64 | -1.44 | -1.29 | -0.0907 | -1.25 | -0.05 | -1.28 | -0.0787 | -1.33 | -0.127 |
| prw | +1.06 | -1.85 | -2.91 | -3.98 | -5.03 | -2.49 | -3.55 | +0.692 | -0.365 | -0.477 | -1.53 | +1.01 | -0.0508 | +0.861 | -0.195 |
| lwp | -0.0671 | -0.0677 | -0.000608 | -0.0708 | -0.00377 | -0.068 | -0.000961 | -0.0674 | -0.000315 | -0.0692 | -0.00209 | -0.0678 | -0.000684 | -0.0678 | -0.000731 |
| low_cf | -0.289 | -0.294 | -0.00455 | -0.287 | +0.00269 | n/a | n/a | n/a | n/a | -0.294 | -0.00459 | -0.296 | -0.0065 | -0.281 | +0.00838 |
| clt | -2.3 | -8.29 | -5.99 | +6.63 | +8.93 | -7.11 | -4.81 | +0.228 | +2.53 | -11.3 | -9.02 | -2.16 | +0.138 | +0.696 | +3 |

**Sc Peru**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | -23.8 | -29.3 | -5.5 | -41.8 | -18 | -28.5 | -4.7 | -15.5 | +8.35 | -43.1 | -19.3 | -18.5 | +5.35 | -21.8 | +1.99 |
| rlut | -24.7 | -16.4 | +8.36 | -0.153 | +24.6 | -11.3 | +13.4 | -38.2 | -13.5 | -3.08 | +21.7 | -29.3 | -4.58 | -26.5 | -1.75 |
| rsutcs | -5.01 | -5.3 | -0.287 | -4.71 | +0.297 | -2.6 | +2.41 | -3.49 | +1.52 | -4.66 | +0.345 | -4.99 | +0.0197 | -5.03 | -0.0158 |
| rlutcs | -7.07 | -12.4 | -5.31 | -4.84 | +2.23 | +3 | +10.1 | -3.7 | +3.37 | -2.22 | +4.85 | -7.58 | -0.509 | -7.59 | -0.519 |
| swcre | +18.8 | +24 | +5.21 | +37.1 | +18.3 | +25.9 | +7.11 | +12 | -6.84 | +38.4 | +19.6 | +13.5 | -5.33 | +16.8 | -2 |
| lwcre | +17.7 | +4 | -13.7 | -4.68 | -22.4 | +14.3 | -3.37 | +34.5 | +16.9 | +0.859 | -16.8 | +21.7 | +4.08 | +18.9 | +1.23 |
| pr | +0.568 | -0.27 | -0.838 | -0.314 | -0.882 | +0.267 | -0.301 | -0.0392 | -0.607 | +0.294 | -0.274 | +0.631 | +0.0631 | +0.501 | -0.0676 |
| tas | -0.411 | -1.02 | -0.612 | -0.305 | +0.106 | -4.16 | -3.75 | -1.4 | -0.992 | -0.488 | -0.0769 | -0.434 | -0.023 | -0.462 | -0.0506 |
| prw | +2.24 | -0.13 | -2.37 | +0.944 | -1.3 | -4.58 | -6.83 | -2.41 | -4.66 | -0.0251 | -2.27 | +2.36 | +0.116 | +2.45 | +0.209 |
| lwp | -0.0505 | -0.0498 | +0.000753 | -0.0488 | +0.0017 | -0.0501 | +0.0004 | -0.0504 | +0.000144 | -0.0505 | +3.81e-05 | -0.0497 | +0.000823 | -0.0504 | +0.000173 |
| low_cf | -0.55 | -0.572 | -0.0219 | -0.566 | -0.0159 | n/a | n/a | n/a | n/a | -0.571 | -0.0212 | -0.481 | +0.0691 | -0.566 | -0.0162 |
| clt | -20.9 | -18.8 | +2.1 | -27.9 | -6.99 | -25.8 | -4.96 | -12 | +8.87 | -30.1 | -9.25 | -16.9 | +3.99 | -17.2 | +3.64 |

**Sc Namibia**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | +1.27 | -9 | -10.3 | -14.4 | -15.7 | +27.8 | +26.5 | +7.42 | +6.14 | -16.5 | -17.7 | +5.08 | +3.81 | +6.01 | +4.73 |
| rlut | -31.3 | -21.4 | +9.92 | -6.72 | +24.6 | -61.2 | -29.9 | -42 | -10.7 | -10.1 | +21.2 | -33.9 | -2.59 | -36.2 | -4.85 |
| rsutcs | -4.46 | -4.97 | -0.505 | -4.67 | -0.212 | -1.39 | +3.07 | -3.93 | +0.531 | -4.1 | +0.359 | -5.85 | -1.39 | -4.57 | -0.111 |
| rlutcs | -8.57 | -13.1 | -4.56 | -0.545 | +8.02 | -0.824 | +7.75 | -7.45 | +1.12 | -4.75 | +3.82 | -8.8 | -0.229 | -9.87 | -1.3 |
| swcre | -5.74 | +4.03 | +9.77 | +9.72 | +15.5 | -29.2 | -23.5 | -11.3 | -5.61 | +12.4 | +18.1 | -10.9 | -5.2 | -10.6 | -4.84 |
| lwcre | +22.7 | +8.25 | -14.5 | +6.18 | -16.6 | +60.4 | +37.7 | +34.5 | +11.8 | +5.4 | -17.3 | +25.1 | +2.37 | +26.3 | +3.55 |
| pr | -0.132 | +0.469 | +0.602 | +0.333 | +0.465 | +0.581 | +0.714 | +0.0947 | +0.227 | -0.218 | -0.0862 | -0.179 | -0.0467 | -0.113 | +0.0193 |
| tas | -1.35 | -1.04 | +0.311 | -1.36 | -0.0154 | -3.15 | -1.81 | -1.6 | -0.257 | -1.41 | -0.0686 | -1.38 | -0.033 | -1.3 | +0.0425 |
| prw | +2.28 | +4.49 | +2.21 | -1.35 | -3.63 | -10.4 | -12.7 | -2.08 | -4.36 | -0.756 | -3.03 | +2.2 | -0.0796 | +3.43 | +1.15 |
| lwp | -0.0296 | -0.0245 | +0.00512 | -0.0237 | +0.00598 | -0.0358 | -0.00615 | -0.0323 | -0.00265 | -0.0284 | +0.00128 | -0.029 | +0.000667 | -0.0294 | +0.000187 |
| low_cf | -0.435 | -0.423 | +0.0121 | -0.474 | -0.0384 | n/a | n/a | n/a | n/a | -0.457 | -0.0211 | -0.464 | -0.0284 | -0.469 | -0.0338 |
| clt | -2.19 | -9.35 | -7.16 | -5.15 | -2.96 | +5.59 | +7.78 | +2.32 | +4.51 | -11.8 | -9.66 | -0.415 | +1.77 | +3.48 | +5.66 |

**Sc California**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | -8.38 | +5.39 | +13.8 | -7.83 | +0.555 | -6.72 | +1.66 | -5.97 | +2.41 | -15.1 | -6.67 | -1.47 | +6.91 | -4.33 | +4.05 |
| rlut | -11.2 | -30.6 | -19.4 | -8.73 | +2.48 | -2.64 | +8.57 | -10.2 | +0.974 | -4.49 | +6.73 | -12.4 | -1.24 | -14.9 | -3.71 |
| rsutcs | -0.374 | -0.522 | -0.148 | -0.33 | +0.0439 | -0.524 | -0.149 | -0.264 | +0.11 | -0.45 | -0.0755 | +3.8 | +4.18 | -0.402 | -0.0277 |
| rlutcs | -5.42 | -9.65 | -4.23 | -7.53 | -2.11 | -8.06 | -2.64 | -7.68 | -2.26 | -8.04 | -2.62 | -6.42 | -1 | -6.42 | -0.996 |
| swcre | +8.01 | -5.91 | -13.9 | +7.5 | -0.511 | +6.19 | -1.81 | +5.71 | -2.3 | +14.6 | +6.6 | +5.27 | -2.73 | +3.93 | -4.08 |
| lwcre | +5.79 | +21 | +15.2 | +1.19 | -4.6 | -5.42 | -11.2 | +2.56 | -3.23 | -3.55 | -9.35 | +6.03 | +0.235 | +8.51 | +2.72 |
| pr | -0.421 | -0.209 | +0.212 | -0.723 | -0.302 | -0.265 | +0.156 | -0.685 | -0.264 | +0.0653 | +0.487 | -0.301 | +0.12 | -0.388 | +0.0336 |
| tas | -0.783 | -0.894 | -0.11 | -1.72 | -0.942 | -3.23 | -2.44 | -1.58 | -0.797 | -1.02 | -0.236 | -1.02 | -0.235 | -1.07 | -0.292 |
| prw | +1.41 | +3.78 | +2.37 | +0.19 | -1.22 | +0.712 | -0.698 | +1.22 | -0.189 | +2.83 | +1.42 | +2.3 | +0.889 | +1.41 | -0.00442 |
| lwp | -0.0455 | -0.0336 | +0.012 | -0.0403 | +0.00523 | -0.0397 | +0.00577 | -0.0343 | +0.0112 | -0.0437 | +0.00181 | -0.0437 | +0.00179 | -0.0415 | +0.00403 |
| low_cf | -0.343 | -0.292 | +0.0502 | -0.247 | +0.0962 | n/a | n/a | n/a | n/a | -0.255 | +0.0875 | -0.315 | +0.0277 | -0.334 | +0.00917 |
| clt | -19 | -2.22 | +16.7 | -12.8 | +6.19 | -17.5 | +1.48 | -19.8 | -0.885 | -15.7 | +3.26 | -15.6 | +3.38 | -14.5 | +4.42 |

**SO stormtrack**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | -20.8 | -28.7 | -7.83 | -28.1 | -7.3 | -31.3 | -10.5 | -21.3 | -0.45 | -36.2 | -15.3 | -21 | -0.164 | -19.3 | +1.52 |
| rlut | -2.96 | -1.79 | +1.17 | -0.0666 | +2.9 | +0.117 | +3.08 | -4.24 | -1.28 | +5.29 | +8.25 | -2.91 | +0.0537 | -1.99 | +0.973 |
| rsutcs | -0.482 | -0.553 | -0.0715 | -0.483 | -0.000995 | -0.121 | +0.361 | -0.321 | +0.161 | -0.392 | +0.0901 | -0.432 | +0.0495 | -0.447 | +0.0345 |
| rlutcs | -5.99 | -7.46 | -1.47 | -5.75 | +0.244 | -7.51 | -1.52 | -7.14 | -1.15 | -6.23 | -0.245 | -6.06 | -0.0678 | -5.91 | +0.0798 |
| swcre | +20.3 | +28.1 | +7.75 | +27.6 | +7.3 | +31.2 | +10.9 | +21 | +0.611 | +35.8 | +15.4 | +20.6 | +0.213 | +18.9 | -1.48 |
| lwcre | -3.02 | -5.66 | -2.64 | -5.68 | -2.65 | -7.63 | -4.6 | -2.9 | +0.129 | -11.5 | -8.5 | -3.15 | -0.121 | -3.92 | -0.893 |
| pr | -0.976 | -0.976 | -0.000448 | -1.27 | -0.294 | -1.66 | -0.681 | -1.27 | -0.299 | -0.935 | +0.0412 | -0.965 | +0.0111 | -1.01 | -0.0373 |
| tas | -0.43 | -0.954 | -0.525 | -0.458 | -0.0279 | -1.13 | -0.703 | -0.469 | -0.0392 | -0.477 | -0.0477 | -0.465 | -0.0354 | -0.467 | -0.0377 |
| prw | +1.95 | +0.632 | -1.32 | +1.11 | -0.841 | +0.94 | -1.01 | +2 | +0.0431 | +1.62 | -0.334 | +1.93 | -0.0271 | +1.87 | -0.0821 |
| lwp | -0.0303 | -0.0396 | -0.0093 | -0.0366 | -0.00631 | -0.0496 | -0.0194 | -0.0333 | -0.00305 | -0.036 | -0.00575 | -0.0318 | -0.00151 | -0.0303 | -1.21e-05 |
| low_cf | -0.143 | -0.206 | -0.0638 | -0.175 | -0.032 | n/a | n/a | n/a | n/a | -0.182 | -0.0399 | -0.136 | +0.00646 | -0.15 | -0.00762 |
| clt | -10.9 | -13.4 | -2.5 | -16.1 | -5.27 | -11.8 | -0.966 | -11 | -0.0948 | -15.7 | -4.83 | -11.3 | -0.4 | -9.12 | +1.73 |

**NH midlat**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | +1.52 | -3.48 | -5 | +2.45 | +0.928 | +2.93 | +1.41 | +1.18 | -0.337 | -2.91 | -4.43 | +1.51 | -0.00908 | +1.51 | -0.00847 |
| rlut | -6.71 | -4.11 | +2.61 | -7.69 | -0.978 | -8.45 | -1.74 | -7.76 | -1.04 | +1.71 | +8.43 | -6.64 | +0.069 | -5.83 | +0.888 |
| rsutcs | +5.76 | -3.29 | -9.05 | +6.04 | +0.277 | +6.58 | +0.812 | +5.37 | -0.395 | +5.83 | +0.0669 | +5.56 | -0.204 | +5.56 | -0.208 |
| rlutcs | -6.22 | -1.28 | +4.94 | -7.95 | -1.74 | -12.1 | -5.89 | -7.86 | -1.64 | -7.77 | -1.56 | -6.33 | -0.116 | -6.1 | +0.112 |
| swcre | +4.24 | +0.188 | -4.05 | +3.59 | -0.651 | +3.64 | -0.597 | +4.18 | -0.0587 | +8.74 | +4.49 | +4.05 | -0.195 | +4.04 | -0.2 |
| lwcre | +0.498 | +2.83 | +2.33 | -0.261 | -0.759 | -3.65 | -4.15 | -0.103 | -0.601 | -9.49 | -9.98 | +0.313 | -0.185 | -0.278 | -0.777 |
| pr | -0.743 | -0.565 | +0.178 | -0.826 | -0.0831 | -1.46 | -0.72 | -0.896 | -0.154 | -0.78 | -0.0374 | -0.745 | -0.00282 | -0.74 | +0.0025 |
| tas | -0.93 | +2.23 | +3.16 | -2.01 | -1.08 | -4.37 | -3.44 | -1.47 | -0.537 | -1.88 | -0.951 | -1.21 | -0.283 | -1.14 | -0.214 |
| prw | +0.18 | +1.31 | +1.13 | +0.291 | +0.111 | -0.304 | -0.484 | +0.183 | +0.00355 | +0.0614 | -0.119 | +0.145 | -0.0347 | +0.129 | -0.0512 |
| lwp | -0.0533 | -0.0452 | +0.00814 | -0.0371 | +0.0162 | -0.0474 | +0.00592 | -0.0534 | -0.0001 | -0.0583 | -0.00503 | -0.0529 | +0.000415 | -0.0474 | +0.00593 |
| low_cf | -0.086 | -0.0429 | +0.0431 | -0.137 | -0.0513 | n/a | n/a | n/a | n/a | -0.0952 | -0.00926 | -0.12 | -0.0344 | -0.0358 | +0.0502 |
| clt | -0.674 | +1.26 | +1.93 | -1.29 | -0.612 | -1.89 | -1.21 | -2.44 | -1.76 | -2.69 | -2.02 | -0.598 | +0.0759 | +1.17 | +1.85 |

**poles 60-90**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | -18.2 | -33.3 | -15 | -17.1 | +1.16 | -7.22 | +11 | -14.8 | +3.43 | -22.7 | -4.5 | -16.9 | +1.34 | -17.8 | +0.411 |
| rlut | -1.37 | +3.27 | +4.64 | -0.232 | +1.14 | -10.6 | -9.18 | -2.89 | -1.52 | +1.68 | +3.05 | -1.08 | +0.296 | -0.227 | +1.15 |
| rsutcs | -0.131 | -16.1 | -16 | +0.161 | +0.292 | +9.2 | +9.33 | +2.96 | +3.09 | +0.58 | +0.71 | -0.0332 | +0.0977 | +0.223 | +0.353 |
| rlutcs | -3.99 | +1.98 | +5.97 | -2.85 | +1.14 | -14.8 | -10.8 | -6.16 | -2.17 | -6.21 | -2.22 | -3.65 | +0.334 | -3.44 | +0.545 |
| swcre | +18.1 | +17.1 | -0.992 | +17.2 | -0.868 | +16.4 | -1.69 | +17.8 | -0.34 | +23.3 | +5.22 | +16.9 | -1.24 | +18 | -0.057 |
| lwcre | -2.61 | -1.29 | +1.33 | -2.62 | -0.00564 | -4.23 | -1.62 | -3.26 | -0.647 | -7.88 | -5.27 | -2.58 | +0.0384 | -3.22 | -0.602 |
| pr | -0.342 | -0.291 | +0.051 | -0.341 | +0.00155 | -0.538 | -0.196 | -0.413 | -0.0706 | -0.411 | -0.0683 | -0.33 | +0.0123 | -0.308 | +0.0343 |
| tas | +0.656 | +4.74 | +4.08 | +1.24 | +0.588 | -8.57 | -9.23 | -1.72 | -2.37 | -0.76 | -1.42 | +0.653 | -0.00308 | +0.623 | -0.0327 |
| prw | +0.197 | +0.785 | +0.587 | +0.483 | +0.285 | -1.22 | -1.41 | -0.412 | -0.609 | +0.0632 | -0.134 | +0.284 | +0.0864 | +0.247 | +0.0497 |
| lwp | -0.0371 | -0.0358 | +0.00129 | -0.0353 | +0.00178 | -0.0517 | -0.0146 | -0.0409 | -0.00381 | -0.0432 | -0.00609 | -0.0319 | +0.00517 | -0.0369 | +0.000214 |
| low_cf | -0.246 | -0.198 | +0.0479 | -0.228 | +0.0182 | n/a | n/a | n/a | n/a | -0.246 | -0.000517 | -0.198 | +0.0484 | -0.215 | +0.0308 |
| clt | +13.2 | +14.7 | +1.44 | +10.7 | -2.53 | +5.84 | -7.41 | +10.8 | -2.44 | +11.8 | -1.43 | +11.7 | -1.54 | +14.3 | +1.06 |

**Arctic 60-90N**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | -0.395 | -1.73 | -1.33 | -0.644 | -0.249 | -0.281 | +0.114 | -0.293 | +0.102 | -0.689 | -0.294 | -0.586 | -0.19 | -0.61 | -0.214 |
| rlut | -9.95 | -2.75 | +7.21 | -7.98 | +1.98 | -14.6 | -4.6 | -9.78 | +0.174 | -6.56 | +3.39 | -9.54 | +0.415 | -8.68 | +1.27 |
| rsutcs | +0.4 | -1.46 | -1.86 | +0.221 | -0.179 | +0.618 | +0.218 | +0.539 | +0.139 | +0.275 | -0.126 | +0.265 | -0.135 | +0.222 | -0.178 |
| rlutcs | -8.48 | +1.44 | +9.92 | -6.29 | +2.19 | -19.7 | -11.2 | -10.8 | -2.3 | -12.3 | -3.86 | -8.12 | +0.36 | -7.89 | +0.59 |
| swcre | +0.795 | +0.263 | -0.533 | +0.865 | +0.0699 | +0.899 | +0.104 | +0.832 | +0.0366 | +0.964 | +0.169 | +0.851 | +0.0558 | +0.832 | +0.036 |
| lwcre | +1.48 | +4.19 | +2.72 | +1.69 | +0.212 | -5.11 | -6.58 | -1 | -2.48 | -5.78 | -7.25 | +1.42 | -0.0558 | +0.796 | -0.68 |
| pr | -0.157 | -0.0358 | +0.122 | -0.11 | +0.047 | -0.483 | -0.325 | -0.226 | -0.0689 | -0.254 | -0.0967 | -0.151 | +0.00613 | -0.103 | +0.0542 |
| tas | +0.185 | +7.05 | +6.87 | +1.29 | +1.11 | -8.89 | -9.08 | -2.09 | -2.28 | -2.42 | -2.61 | +0.169 | -0.0167 | +0.0947 | -0.0905 |
| prw | -0.0083 | +1.11 | +1.12 | +0.442 | +0.45 | -0.912 | -0.904 | -0.31 | -0.302 | -0.226 | -0.218 | -0.0121 | -0.00383 | +0.0675 | +0.0758 |
| lwp | -0.0409 | -0.0404 | +0.000438 | -0.0406 | +0.000262 | -0.0514 | -0.0105 | -0.038 | +0.0029 | -0.0405 | +0.000307 | -0.0403 | +0.000539 | -0.041 | -0.000117 |
| low_cf | -0.2 | -0.242 | -0.0422 | -0.193 | +0.00648 | n/a | n/a | n/a | n/a | -0.246 | -0.0465 | -0.225 | -0.0253 | -0.219 | -0.0193 |
| clt | +36.1 | +28.1 | -8.03 | +35.5 | -0.655 | +27.1 | -8.99 | +34 | -2.11 | +36.8 | +0.647 | +36 | -0.0865 | +38.9 | +2.74 |

**Antarctic 60-90S**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | -36.1 | -64.8 | -28.7 | -33.5 | +2.57 | -14.2 | +21.9 | -29.3 | +6.76 | -44.8 | -8.72 | -33.2 | +2.87 | -35 | +1.04 |
| rlut | +7.21 | +9.28 | +2.08 | +7.52 | +0.309 | -6.55 | -13.8 | +3.99 | -3.21 | +9.92 | +2.71 | +7.38 | +0.176 | +8.23 | +1.02 |
| rsutcs | -0.662 | -30.8 | -30.2 | +0.101 | +0.762 | +17.8 | +18.4 | +5.38 | +6.04 | +0.885 | +1.55 | -0.332 | +0.33 | +0.223 | +0.885 |
| rlutcs | +0.501 | +2.52 | +2.02 | +0.587 | +0.0858 | -9.91 | -10.4 | -1.53 | -2.03 | -0.0701 | -0.571 | +0.81 | +0.309 | +1 | +0.5 |
| swcre | +35.4 | +34 | -1.45 | +33.6 | -1.81 | +31.9 | -3.48 | +34.7 | -0.716 | +45.7 | +10.3 | +32.9 | -2.54 | +35.3 | -0.15 |
| lwcre | -6.71 | -6.76 | -0.0566 | -6.93 | -0.223 | -3.36 | +3.35 | -5.52 | +1.18 | -9.99 | -3.28 | -6.57 | +0.133 | -7.23 | -0.524 |
| pr | -0.527 | -0.547 | -0.0195 | -0.571 | -0.044 | -0.593 | -0.0662 | -0.599 | -0.0722 | -0.567 | -0.0399 | -0.509 | +0.0185 | -0.513 | +0.0144 |
| tas | +1.13 | +2.43 | +1.3 | +1.2 | +0.0711 | -8.25 | -9.38 | -1.34 | -2.47 | +0.906 | -0.221 | +1.14 | +0.0106 | +1.15 | +0.0252 |
| prw | +0.403 | +0.455 | +0.0522 | +0.524 | +0.121 | -1.52 | -1.92 | -0.514 | -0.917 | +0.352 | -0.0506 | +0.58 | +0.177 | +0.427 | +0.0237 |
| lwp | -0.0366 | -0.0352 | +0.00141 | -0.0346 | +0.00199 | -0.0518 | -0.0152 | -0.0413 | -0.00471 | -0.0436 | -0.00695 | -0.0308 | +0.00579 | -0.0363 | +0.000258 |
| low_cf | -0.295 | -0.152 | +0.144 | -0.265 | +0.0306 | n/a | n/a | n/a | n/a | -0.247 | +0.0483 | -0.169 | +0.127 | -0.211 | +0.0838 |
| clt | -9.62 | +1.28 | +10.9 | -14 | -4.4 | -15.4 | -5.83 | -12.4 | -2.77 | -13.1 | -3.51 | -12.6 | -3 | -10.2 | -0.611 |

**Sahara 18-30N**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | +9.27 | -2.86 | -12.1 | +7.47 | -1.8 | -0.587 | -9.86 | +4.84 | -4.43 | +2.63 | -6.64 | +8.73 | -0.545 | +8.5 | -0.77 |
| rlut | -8.19 | -7.14 | +1.05 | -8.78 | -0.594 | -1.8 | +6.39 | -13.1 | -4.88 | -1.17 | +7.02 | -9.56 | -1.37 | -12.9 | -4.73 |
| rsutcs | -0.883 | -8.09 | -7.2 | -0.672 | +0.212 | -0.624 | +0.259 | -1.71 | -0.828 | -0.419 | +0.464 | -2.87 | -1.99 | -1.94 | -1.06 |
| rlutcs | -6.27 | +1.47 | +7.74 | -4.52 | +1.74 | -6.67 | -0.404 | -9.53 | -3.26 | -8.29 | -2.03 | -5.39 | +0.872 | -6.94 | -0.677 |
| swcre | -10.2 | -5.23 | +4.92 | -8.14 | +2.02 | -0.0368 | +10.1 | -6.55 | +3.6 | -3.05 | +7.1 | -11.6 | -1.44 | -10.4 | -0.29 |
| lwcre | +1.92 | +8.62 | +6.69 | +4.26 | +2.34 | -4.87 | -6.79 | +3.54 | +1.61 | -7.13 | -9.05 | +4.16 | +2.24 | +5.97 | +4.05 |
| pr | -0.0616 | +0.559 | +0.62 | -0.0998 | -0.0382 | -0.109 | -0.0471 | -0.0906 | -0.029 | -0.103 | -0.0415 | -0.0683 | -0.00677 | +0.0366 | +0.0982 |
| tas | -4.43 | +2 | +6.43 | -3.35 | +1.08 | -5.95 | -1.52 | -5.36 | -0.934 | -5.39 | -0.965 | -4.38 | +0.045 | -3.81 | +0.612 |
| prw | +0.603 | +7.39 | +6.79 | -0.141 | -0.744 | -2.12 | -2.72 | -0.357 | -0.96 | -0.751 | -1.35 | +1.07 | +0.467 | +2.47 | +1.87 |
| lwp | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| low_cf | -0.157 | -0.00112 | +0.156 | -0.157 | -5.44e-05 | n/a | n/a | n/a | n/a | -0.133 | +0.0234 | -0.159 | -0.00214 | -0.102 | +0.0554 |
| clt | +10.1 | +12.1 | +1.99 | +11.5 | +1.35 | -9.42 | -19.6 | +14.1 | +4 | -3.14 | -13.3 | +10.8 | +0.688 | +14.5 | +4.38 |

**Arabia 18-30N**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | +3.27 | +5.03 | +1.76 | -1.1 | -4.37 | +1.25 | -2.02 | -0.0466 | -3.32 | -0.0217 | -3.29 | +3.54 | +0.272 | +2.44 | -0.831 |
| rlut | -8.41 | -16.6 | -8.14 | -7.46 | +0.954 | -2.04 | +6.37 | -12.4 | -3.96 | -3.46 | +4.95 | -10.3 | -1.91 | -13.4 | -4.96 |
| rsutcs | -1.36 | -5.36 | -4 | +0.426 | +1.78 | -1.88 | -0.519 | -3.35 | -1.99 | -2.31 | -0.953 | -1.53 | -0.17 | -0.993 | +0.365 |
| rlutcs | -9.16 | -5.18 | +3.98 | -9.86 | -0.701 | -4.89 | +4.26 | -7.05 | +2.11 | -9.2 | -0.0386 | -9.07 | +0.0916 | -9.91 | -0.751 |
| swcre | -4.63 | -10.4 | -5.76 | +1.53 | +6.16 | -3.12 | +1.5 | -3.3 | +1.33 | -2.29 | +2.34 | -5.07 | -0.441 | -3.43 | +1.2 |
| lwcre | -0.745 | +11.4 | +12.1 | -2.4 | -1.66 | -2.85 | -2.11 | +5.33 | +6.07 | -5.74 | -4.99 | +1.26 | +2 | +3.47 | +4.21 |
| pr | -0.00785 | +0.671 | +0.679 | -0.486 | -0.478 | -0.347 | -0.339 | -0.415 | -0.407 | +0.469 | +0.477 | +0.00478 | +0.0126 | -0.341 | -0.333 |
| tas | -2.95 | +0.391 | +3.34 | -4.89 | -1.94 | -1.57 | +1.38 | -1.33 | +1.62 | -3.21 | -0.254 | -2.95 | +0.00185 | -3.05 | -0.0937 |
| prw | +0.94 | +4.75 | +3.81 | -2.45 | -3.39 | +1.31 | +0.374 | +1.96 | +1.02 | +1.55 | +0.605 | +1.64 | +0.703 | +1.47 | +0.526 |
| lwp | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| low_cf | -0.134 | +0.131 | +0.265 | -0.0544 | +0.0794 | n/a | n/a | n/a | n/a | +0.218 | +0.351 | +0.00351 | +0.137 | -0.0491 | +0.0847 |
| clt | -6.62 | +5.52 | +12.1 | -12.9 | -6.33 | -6.72 | -0.108 | +4.19 | +10.8 | -10.6 | -3.98 | -2.07 | +4.54 | -1.79 | +4.83 |

**Kalahari**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | -6.06 | -16 | -9.91 | -25.8 | -19.7 | +4.3 | +10.4 | +4.17 | +10.2 | -16.5 | -10.4 | +1.77 | +7.84 | +1.47 | +7.54 |
| rlut | -28.9 | -14.1 | +14.8 | -0.746 | +28.1 | -11.7 | +17.2 | -28 | +0.916 | -14.1 | +14.8 | -37.9 | -8.98 | -34.1 | -5.2 |
| rsutcs | -5.21 | -10.3 | -5.09 | -3.75 | +1.46 | +8.8 | +14 | +2.45 | +7.66 | -5.96 | -0.742 | -5.69 | -0.481 | -4.49 | +0.719 |
| rlutcs | -12.2 | -35.2 | -23.1 | -5.71 | +6.45 | -15.8 | -3.63 | -12.6 | -0.468 | -10.3 | +1.84 | -12.2 | -0.00558 | -10.2 | +1.99 |
| swcre | +0.851 | +5.67 | +4.82 | +22 | +21.2 | +4.5 | +3.65 | -1.72 | -2.57 | +10.5 | +9.68 | -7.47 | -8.32 | -5.96 | -6.82 |
| lwcre | +16.7 | -21.2 | -37.9 | -4.97 | -21.7 | -4.12 | -20.8 | +15.3 | -1.38 | +3.8 | -12.9 | +25.7 | +8.98 | +23.9 | +7.19 |
| pr | -0.616 | -1.88 | -1.26 | -0.477 | +0.139 | -0.378 | +0.238 | -0.803 | -0.187 | +0.2 | +0.816 | -0.348 | +0.268 | -0.813 | -0.197 |
| tas | -2.35 | -11.9 | -9.55 | -2.21 | +0.133 | -10.1 | -7.77 | -2.25 | +0.101 | -2.42 | -0.0727 | -3.06 | -0.714 | -3.1 | -0.757 |
| prw | +0.929 | -5.61 | -6.54 | -1.58 | -2.51 | -7.46 | -8.39 | -1.63 | -2.56 | -0.213 | -1.14 | +1.17 | +0.238 | -0.789 | -1.72 |
| lwp | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| low_cf | -0.164 | -0.115 | +0.0489 | -0.164 | +2.69e-05 | n/a | n/a | n/a | n/a | -0.163 | +0.00101 | -0.163 | +0.00103 | -0.131 | +0.0329 |
| clt | +10.7 | -3.98 | -14.7 | +1.51 | -9.21 | -4.59 | -15.3 | +10.6 | -0.082 | +5.32 | -5.4 | +17.8 | +7.06 | +14.8 | +4.05 |

**Australia int**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | +1.98 | +1.33 | -0.653 | -3.03 | -5.02 | +3.21 | +1.23 | +14.3 | +12.3 | -14 | -16 | -3.5 | -5.48 | +3.08 | +1.09 |
| rlut | -13.1 | -12.2 | +0.876 | -37.3 | -24.2 | +3.71 | +16.8 | -28.5 | -15.4 | +15.7 | +28.8 | -8.97 | +4.16 | -18.5 | -5.36 |
| rsutcs | +8.72 | -1.47 | -10.2 | +0.782 | -7.94 | +9.31 | +0.593 | +3.83 | -4.89 | +11.6 | +2.85 | +10.7 | +1.98 | +10.4 | +1.7 |
| rlutcs | -3.7 | -20.5 | -16.8 | -9.53 | -5.84 | -6.15 | -2.45 | -11.7 | -7.99 | +2.53 | +6.22 | -0.318 | +3.38 | -1.64 | +2.05 |
| swcre | +6.73 | -2.8 | -9.54 | +3.81 | -2.92 | +6.1 | -0.636 | -10.5 | -17.2 | +25.6 | +18.9 | +14.2 | +7.46 | +7.34 | +0.608 |
| lwcre | +9.43 | -8.28 | -17.7 | +27.8 | +18.3 | -9.87 | -19.3 | +16.8 | +7.38 | -13.1 | -22.6 | +8.65 | -0.777 | +16.8 | +7.41 |
| pr | +0.0391 | -0.124 | -0.163 | +1.26 | +1.22 | -0.36 | -0.399 | +0.77 | +0.731 | -1.59 | -1.63 | -1.51 | -1.55 | -1.45 | -1.49 |
| tas | -2.33 | -9.39 | -7.06 | -3.4 | -1.07 | -4.63 | -2.3 | -1.94 | +0.388 | -2.13 | +0.204 | -2.34 | -0.0145 | -2.63 | -0.303 |
| prw | -1.67 | +0.887 | +2.56 | +2.36 | +4.04 | -3.74 | -2.07 | +3.5 | +5.17 | -5.98 | -4.31 | -4.54 | -2.87 | -3.74 | -2.07 |
| lwp | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| low_cf | -0.0952 | +0.0733 | +0.168 | -0.106 | -0.0107 | n/a | n/a | n/a | n/a | -0.112 | -0.0173 | -0.114 | -0.0186 | -0.1 | -0.00498 |
| clt | +3.02 | +5.93 | +2.91 | +20.2 | +17.2 | -5.65 | -8.68 | +13.9 | +10.9 | -18.6 | -21.7 | +1.85 | -1.17 | +11.1 | +8.1 |

**Gobi/Taklamakan**

| variable | control bias | land_none bias | land_none - control | conv_bechtold bias | conv_bechtold - control | res4 bias | res4 - control | res5 bias | res5 - control | ice250 bias | ice250 - control | ctl1027_ff80859 bias | ctl1027_ff80859 - control | fct_a64e8fd bias | fct_a64e8fd - control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rsut | -10.1 | -7.39 | +2.74 | +2.11 | +12.2 | +13 | +23.2 | -6.68 | +3.44 | -13.2 | -3.04 | -9.12 | +1 | -11.8 | -1.72 |
| rlut | +1.98 | +7.95 | +5.97 | -4.22 | -6.2 | -17.5 | -19.5 | +3.53 | +1.55 | +9.74 | +7.76 | +3.43 | +1.45 | +3.87 | +1.89 |
| rsutcs | -13.6 | -16.2 | -2.6 | -2.35 | +11.2 | +4.2 | +17.8 | -11.5 | +2.08 | -16 | -2.4 | -9.79 | +3.76 | -12.9 | +0.622 |
| rlutcs | +1.19 | +12.2 | +11 | -1.23 | -2.42 | +1.05 | -0.138 | +3.61 | +2.43 | +3.15 | +1.97 | -0.777 | -1.96 | +0.54 | -0.646 |
| swcre | -3.43 | -8.77 | -5.33 | -4.47 | -1.03 | -8.84 | -5.4 | -4.79 | -1.36 | -2.79 | +0.641 | -0.672 | +2.76 | -1.09 | +2.34 |
| lwcre | -0.792 | +4.21 | +5 | +2.99 | +3.78 | +18.5 | +19.3 | +0.0885 | +0.881 | -6.59 | -5.8 | -4.2 | -3.41 | -3.33 | -2.53 |
| pr | +0.0363 | +0.214 | +0.177 | +0.295 | +0.258 | +0.844 | +0.808 | +0.162 | +0.126 | +0.0602 | +0.0239 | +0.0629 | +0.0266 | +0.0534 | +0.017 |
| tas | +2.33 | +7.66 | +5.33 | +0.919 | -1.42 | +4.65 | +2.32 | +3.99 | +1.65 | +3.43 | +1.09 | +0.629 | -1.71 | +1.36 | -0.976 |
| prw | +0.828 | +1.48 | +0.653 | +1.07 | +0.24 | +2.08 | +1.25 | +1.33 | +0.505 | +1.53 | +0.699 | +0.604 | -0.225 | +0.511 | -0.317 |
| lwp | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| low_cf | -0.00518 | +0.102 | +0.108 | +0.00906 | +0.0142 | n/a | n/a | n/a | n/a | +0.32 | +0.325 | -0.163 | -0.158 | -0.187 | -0.182 |
| clt | -2.72 | +17.9 | +20.6 | +13.2 | +15.9 | +39.4 | +42.1 | +5.24 | +7.96 | +2.71 | +5.43 | -0.472 | +2.25 | +1.42 | +4.14 |

</details>

### CMIP6 AMIP ranks (global RMS bias)

| run | albedo | clt | evspsbl | pr | prw | rlut | rsut | tas |
|---|---|---|---|---|---|---|---|---|
| control | 41 of 42 | 42 of 43 | 37 of 40 | 30 of 47 | 41 of 43 | 43 of 43 | 41 of 42 | 32 of 48 |
| land_none | 42 of 42 | 43 of 43 | 40 of 40 | 43 of 47 | 43 of 43 | 43 of 43 | 42 of 42 | 48 of 48 |
| conv_bechtold | 41 of 42 | 43 of 43 | 37 of 40 | 3 of 47 | 43 of 43 | 43 of 43 | 41 of 42 | 42 of 48 |
| res4 | 42 of 42 | 43 of 43 | 40 of 40 | 47 of 47 | 43 of 43 | 43 of 43 | 42 of 42 | 48 of 48 |
| res5 | 40 of 42 | 40 of 43 | 34 of 40 | 25 of 47 | 40 of 43 | 43 of 43 | 41 of 42 | 44 of 48 |
| ice250 | 42 of 42 | 43 of 43 | 34 of 40 | 32 of 47 | 33 of 43 | 25 of 43 | 42 of 42 | 43 of 48 |
| ctl1027_ff80859 | 41 of 42 | 42 of 43 | 37 of 40 | 32 of 47 | 41 of 43 | 43 of 43 | 41 of 42 | 31 of 48 |
| fct_a64e8fd | 41 of 42 | 42 of 43 | 37 of 40 | 29 of 47 | 41 of 43 | 43 of 43 | 41 of 42 | 32 of 48 |

### Maps

- [maps_ctl5ffd_jan30.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/maps_ctl5ffd_jan30.png)
- [maps_land_none.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/maps_land_none.png)
- [maps_conv_bechtold.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/maps_conv_bechtold.png)
- [maps_res4.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/maps_res4.png)
- [maps_res5.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/maps_res5.png)
- [maps_jan1979_icesize250.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/maps_jan1979_icesize250.png)
- [maps_jan1979_main1027_detrain.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/maps_jan1979_main1027_detrain.png)
- [maps_jan1979_fct.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/maps_jan1979_fct.png)
- [diff_land_none_minus_ctl5ffd_jan30.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/diff_land_none_minus_ctl5ffd_jan30.png)
- [diff_conv_bechtold_minus_ctl5ffd_jan30.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/diff_conv_bechtold_minus_ctl5ffd_jan30.png)
- [diff_res4_minus_ctl5ffd_jan30.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/diff_res4_minus_ctl5ffd_jan30.png)
- [diff_res5_minus_ctl5ffd_jan30.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/diff_res5_minus_ctl5ffd_jan30.png)
- [diff_jan1979_icesize250_minus_ctl5ffd_jan30.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/diff_jan1979_icesize250_minus_ctl5ffd_jan30.png)
- [diff_jan1979_main1027_detrain_minus_ctl5ffd_jan30.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/diff_jan1979_main1027_detrain_minus_ctl5ffd_jan30.png)
- [diff_jan1979_fct_minus_ctl5ffd_jan30.png](/work/bb1596/b309178/diffESM/amip_runs/cmp/report_v1/maps/diff_jan1979_fct_minus_ctl5ffd_jan30.png)

<!-- END compare_runs.py -->
