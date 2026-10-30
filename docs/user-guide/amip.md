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
## Test-run comparison (generated 2026-10-30 by compare_runs.py; do not edit by hand)

Control: `control`; months [1]; clear-sky ref: total-region.

- Bias = run minus observation over the cells where the control, the run and the observation all carry a value (cos-lat weights); rsutcs/rlutcs over the observation's cells. References: CERES-EBAF (rsut, rlut, CRE, clear-sky), GPCP (pr, mm/day), ERA5 (tas, prw), MAC-LWP (lwp, ocean only), CALIPSO-GOCCP (low_cf: model value from the final checkpoint, one instant, 700-950 hPa max cloud fraction vs lidar 680-1000 hPa), ESA-CCI (clt). Observations are multi-year climatologies of the run's calendar month; a 30-day run against them is weather-noise limited -- read the run-minus-control column.
- CMIP6 rank = 1 + number of CMIP6 AMIP models (r1 member each, same months) whose global area-weighted RMS bias is smaller than legoESM's, out of N + 1 (cmip6_ensemble_bias.rank_of); albedo = rsut/rsdt.
- Wall time per simulated day = whole-job wall time (start-up and compilation included) / days.

### Runs

| run | commit | start / days | wall s per sim day | settings differing from control |
|---|---|---|---|---|
| control (control) | ff80859747 | 1979 day 0.0 / 30 | 397 | (control) |
| fct | a64e8fdfa6 | 1979 day 0.0 / 30 | 402 | cam6_aerosol_number_scale: new = 1.0; clubb_c1: new = 1.0; clubb_c12: new = 1.0; clubb_c2rt: new = 1.0; clubb_c2rtthl: new = 1.3; clubb_c2thl: new = 1.0; clubb_c4: new = 5.2; clubb_c6rt: new = 4.0; clubb_c6rtb: new = 6.0; clubb_c6thl: new = 4.0; clubb_c6thlb: new = 6.0; clubb_c7: new = 0.5; clubb_c_k: new = 0.2; clubb_c_k1: new = 0.75; clubb_c_k2: new = 0.125; clubb_c_k6: new = 0.375; clubb_c_k8: new = 1.25; clubb_c_k9: new = 0.25; clubb_c_uu_buoy: new = 0.3; clubb_c_uu_shr: new = 0.3; clubb_c_wp3_pr_turb: new = 0.4; clubb_lambda0_stability_coef: new = 0.04; clubb_lmin_coef: new = 0.1; clubb_mu: new = 0.001; clubb_nu1: new = 20.0; clubb_nu2: new = 5.0; clubb_nu6: new = 5.0; clubb_nu8: new = 20.0; clubb_nu9: new = 20.0; dycore.mpas_fct_limiter_sharpness: new = 8.0; dycore.mpas_tracer_advection: new = 'fct_pd'; morrison_N_i0: new = 5.0; morrison_cooper_a: new = 0.304; morrison_rain_vent_f1: new = 0.78; morrison_rain_vent_f2: new = 0.308; zm_alfa: new = 0.1; zm_momcd: new = 0.7; zm_momcu: new = 0.7; zm_tiedke_add: new = 0.5 |
| ncaero | 37970d8db0 (dirty) | 1979 day 0.0 / 30 | 389 | morrison_prognostic_droplet_number: True->False; nc_from_aerosol: False->True; zm_detrain_number_source: removed (was True) |
| ctl1027 | 37970d8db0 | 1979 day 0.0 / 30 | 398 | zm_detrain_number_source: removed (was True) |

### Global biases

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | -6.69 | -5.92 | +0.769 | +0.782 | +7.47 | -7.99 | -1.31 |
| rlut | -11.4 | -11.7 | -0.304 | -11.3 | +0.0365 | -10.5 | +0.841 |
| rsutcs | -0.438 | -0.586 | -0.148 | -0.343 | +0.0953 | -0.339 | +0.0995 |
| rlutcs | -7.04 | -7 | +0.0326 | -7.34 | -0.3 | -7.07 | -0.0384 |
| swcre | +6.25 | +5.33 | -0.917 | -1.12 | -7.37 | +7.65 | +1.4 |
| lwcre | +4.33 | +4.67 | +0.337 | +4 | -0.336 | +3.45 | -0.879 |
| pr | -0.7 | -0.69 | +0.00949 | -0.695 | +0.00489 | -0.697 | +0.00292 |
| tas | -0.939 | -0.942 | -0.00341 | -0.935 | +0.00357 | -0.991 | -0.0519 |
| prw | +1.38 | +1.35 | -0.0297 | +1.44 | +0.0585 | +1.32 | -0.062 |
| lwp | -0.0516 | -0.0506 | +0.000943 | -0.0362 | +0.0154 | -0.0506 | +0.000994 |
| low_cf | -0.189 | -0.172 | +0.0173 | -0.184 | +0.00492 | -0.183 | +0.00591 |
| clt | -0.072 | +2.14 | +2.21 | -0.682 | -0.61 | -0.894 | -0.822 |

<details><summary>Regional biases</summary>

**ITCZ 10S-10N**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | +0.0917 | -0.25 | -0.342 | +3.43 | +3.34 | -4.21 | -4.3 |
| rlut | -19 | -18.9 | +0.084 | -18 | +0.96 | -17.4 | +1.64 |
| rsutcs | -4.36 | -4.52 | -0.165 | -4.33 | +0.029 | -4.33 | +0.0296 |
| rlutcs | -8.68 | -8.75 | -0.07 | -9.02 | -0.334 | -8.38 | +0.301 |
| swcre | -4.45 | -4.27 | +0.176 | -7.76 | -3.31 | -0.118 | +4.33 |
| lwcre | +10.3 | +10.2 | -0.154 | +9.02 | -1.29 | +8.98 | -1.34 |
| pr | -0.7 | -0.835 | -0.135 | -0.817 | -0.117 | -0.84 | -0.139 |
| tas | -1.07 | -1.07 | +0.00289 | -1.06 | +0.0133 | -1.09 | -0.0122 |
| prw | +2.86 | +2.89 | +0.0373 | +2.87 | +0.0096 | +2.5 | -0.357 |
| lwp | -0.0848 | -0.0848 | -1.25e-05 | -0.0826 | +0.0022 | -0.0846 | +0.000232 |
| low_cf | -0.212 | -0.19 | +0.0219 | -0.199 | +0.0132 | -0.177 | +0.0351 |
| clt | +5.81 | +8.05 | +2.24 | +5.11 | -0.7 | +4.58 | -1.23 |

**trades 10-30N**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | +3.74 | +4.3 | +0.558 | +7.44 | +3.7 | +3.13 | -0.615 |
| rlut | -17.9 | -19.1 | -1.16 | -17.7 | +0.21 | -16.6 | +1.31 |
| rsutcs | +1.23 | +0.28 | -0.947 | +1.13 | -0.0989 | +1.16 | -0.067 |
| rlutcs | -9.53 | -9.83 | -0.295 | -10.2 | -0.669 | -9.56 | -0.0206 |
| swcre | -2.52 | -4.02 | -1.51 | -6.31 | -3.8 | -1.97 | +0.548 |
| lwcre | +8.36 | +9.22 | +0.863 | +7.48 | -0.879 | +7.03 | -1.33 |
| pr | -0.335 | -0.293 | +0.042 | -0.264 | +0.0705 | -0.286 | +0.0488 |
| tas | -1.99 | -2.01 | -0.0262 | -2.18 | -0.19 | -2.12 | -0.135 |
| prw | +1.85 | +1.88 | +0.0328 | +1.88 | +0.0326 | +1.67 | -0.179 |
| lwp | -0.034 | -0.0335 | +0.000531 | -0.0213 | +0.0126 | -0.0353 | -0.00135 |
| low_cf | -0.189 | -0.189 | -0.000122 | -0.204 | -0.0146 | -0.209 | -0.0197 |
| clt | -0.779 | +1.03 | +1.8 | -0.927 | -0.148 | -1.3 | -0.522 |

**trades 10-30S**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | -9.1 | -5.7 | +3.4 | -3.53 | +5.57 | -12.1 | -2.99 |
| rlut | -20 | -23.4 | -3.44 | -19.4 | +0.534 | -17.9 | +2.02 |
| rsutcs | -5 | -4.97 | +0.0291 | -4.84 | +0.162 | -4.89 | +0.112 |
| rlutcs | -7.45 | -7.47 | -0.0252 | -7.43 | +0.0174 | -7.39 | +0.0592 |
| swcre | +4.1 | +0.733 | -3.37 | -1.31 | -5.41 | +7.21 | +3.11 |
| lwcre | +12.5 | +15.9 | +3.42 | +12 | -0.517 | +10.6 | -1.96 |
| pr | -1.02 | -0.831 | +0.19 | -0.783 | +0.237 | -0.791 | +0.23 |
| tas | -1.28 | -1.33 | -0.0487 | -1.21 | +0.0717 | -1.21 | +0.0628 |
| prw | +1.01 | +0.861 | -0.144 | +1.18 | +0.177 | +1.27 | +0.269 |
| lwp | -0.0678 | -0.0678 | -4.73e-05 | -0.0617 | +0.00608 | -0.0662 | +0.00155 |
| low_cf | -0.296 | -0.281 | +0.0149 | -0.292 | +0.00422 | -0.293 | +0.0028 |
| clt | -2.16 | +0.696 | +2.86 | -3.38 | -1.22 | -4.02 | -1.86 |

**Sc Peru**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | -18.5 | -21.8 | -3.36 | -24.8 | -6.33 | -24.5 | -6.07 |
| rlut | -29.3 | -26.5 | +2.84 | -19.3 | +9.98 | -24.1 | +5.2 |
| rsutcs | -4.99 | -5.03 | -0.0355 | -4.88 | +0.112 | -4.89 | +0.0969 |
| rlutcs | -7.58 | -7.59 | -0.0101 | -6.7 | +0.881 | -6.82 | +0.756 |
| swcre | +13.5 | +16.8 | +3.33 | +19.9 | +6.44 | +19.6 | +6.17 |
| lwcre | +21.7 | +18.9 | -2.85 | +12.7 | -9.1 | +17.3 | -4.44 |
| pr | +0.631 | +0.501 | -0.131 | +0.37 | -0.261 | +0.723 | +0.092 |
| tas | -0.434 | -0.462 | -0.0275 | -0.349 | +0.0855 | -0.449 | -0.0145 |
| prw | +2.36 | +2.45 | +0.0933 | +2.2 | -0.155 | +1.89 | -0.47 |
| lwp | -0.0497 | -0.0504 | -0.00065 | -0.0494 | +0.000358 | -0.0507 | -0.000935 |
| low_cf | -0.481 | -0.566 | -0.0852 | -0.541 | -0.0597 | -0.564 | -0.0833 |
| clt | -16.9 | -17.2 | -0.35 | -22.4 | -5.55 | -20.8 | -3.88 |

**Sc Namibia**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | +5.08 | +6.01 | +0.923 | +0.352 | -4.73 | -6.05 | -11.1 |
| rlut | -33.9 | -36.2 | -2.26 | -23.6 | +10.3 | -25.8 | +8.15 |
| rsutcs | -5.85 | -4.57 | +1.28 | -5.77 | +0.0775 | -5.77 | +0.0819 |
| rlutcs | -8.8 | -9.87 | -1.07 | -8.59 | +0.205 | -8.11 | +0.685 |
| swcre | -10.9 | -10.6 | +0.353 | -6.12 | +4.81 | +0.281 | +11.2 |
| lwcre | +25.1 | +26.3 | +1.19 | +15 | -10.1 | +17.6 | -7.47 |
| pr | -0.179 | -0.113 | +0.066 | -0.218 | -0.0391 | -0.175 | +0.00431 |
| tas | -1.38 | -1.3 | +0.0756 | -1.21 | +0.165 | -1.36 | +0.0154 |
| prw | +2.2 | +3.43 | +1.23 | +2.86 | +0.665 | +1.82 | -0.379 |
| lwp | -0.029 | -0.0294 | -0.00048 | -0.0278 | +0.00119 | -0.0294 | -0.000475 |
| low_cf | -0.464 | -0.469 | -0.0054 | -0.436 | +0.0276 | -0.393 | +0.0709 |
| clt | -0.415 | +3.48 | +3.89 | -5.99 | -5.57 | -4.68 | -4.26 |

**Sc California**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | -1.47 | -4.33 | -2.86 | +0.0379 | +1.51 | -0.829 | +0.643 |
| rlut | -12.4 | -14.9 | -2.48 | -15.1 | -2.66 | -15.5 | -3.05 |
| rsutcs | +3.8 | -0.402 | -4.2 | +3.81 | +0.00716 | +3.85 | +0.0445 |
| rlutcs | -6.42 | -6.42 | +0.00529 | -7.12 | -0.695 | -6.34 | +0.0855 |
| swcre | +5.27 | +3.93 | -1.35 | +3.77 | -1.5 | +4.68 | -0.598 |
| lwcre | +6.03 | +8.51 | +2.48 | +8 | +1.97 | +9.17 | +3.14 |
| pr | -0.301 | -0.388 | -0.0868 | +0.0234 | +0.324 | -0.12 | +0.181 |
| tas | -1.02 | -1.07 | -0.057 | -1.11 | -0.0917 | -1.06 | -0.0422 |
| prw | +2.3 | +1.41 | -0.894 | +2.07 | -0.23 | +1.86 | -0.438 |
| lwp | -0.0437 | -0.0415 | +0.00223 | -0.0339 | +0.00984 | -0.0417 | +0.00206 |
| low_cf | -0.315 | -0.334 | -0.0185 | -0.162 | +0.153 | -0.278 | +0.0366 |
| clt | -15.6 | -14.5 | +1.04 | -14.7 | +0.901 | -12.9 | +2.72 |

**SO stormtrack**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | -21 | -19.3 | +1.68 | +1.38 | +22.4 | -21.6 | -0.639 |
| rlut | -2.91 | -1.99 | +0.919 | -3.68 | -0.765 | -2.82 | +0.0882 |
| rsutcs | -0.432 | -0.447 | -0.0149 | -0.441 | -0.00859 | -0.41 | +0.022 |
| rlutcs | -6.06 | -5.91 | +0.148 | -6.51 | -0.45 | -6.25 | -0.19 |
| swcre | +20.6 | +18.9 | -1.7 | -1.82 | -22.4 | +21.2 | +0.661 |
| lwcre | -3.15 | -3.92 | -0.772 | -2.83 | +0.315 | -3.42 | -0.278 |
| pr | -0.965 | -1.01 | -0.0485 | -1.03 | -0.0635 | -1.03 | -0.0701 |
| tas | -0.465 | -0.467 | -0.00234 | -0.409 | +0.0562 | -0.458 | +0.00707 |
| prw | +1.93 | +1.87 | -0.055 | +2 | +0.0741 | +1.86 | -0.0657 |
| lwp | -0.0318 | -0.0303 | +0.0015 | -0.0053 | +0.0265 | -0.0305 | +0.00128 |
| low_cf | -0.136 | -0.15 | -0.0141 | -0.136 | +0.000303 | -0.135 | +0.00134 |
| clt | -11.3 | -9.12 | +2.13 | -12.4 | -1.16 | -13.1 | -1.89 |

**NH midlat**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | +1.51 | +1.51 | +0.000606 | +6.36 | +4.85 | +2.44 | +0.928 |
| rlut | -6.64 | -5.83 | +0.819 | -7.44 | -0.793 | -7.13 | -0.484 |
| rsutcs | +5.56 | +5.56 | -0.00407 | +5.9 | +0.339 | +5.97 | +0.406 |
| rlutcs | -6.33 | -6.1 | +0.228 | -6.5 | -0.173 | -6.85 | -0.522 |
| swcre | +4.05 | +4.04 | -0.00467 | -0.465 | -4.51 | +3.53 | -0.521 |
| lwcre | +0.313 | -0.278 | -0.591 | +0.933 | +0.62 | +0.275 | -0.0381 |
| pr | -0.745 | -0.74 | +0.00532 | -0.803 | -0.0576 | -0.777 | -0.0315 |
| tas | -1.21 | -1.14 | +0.0694 | -1.15 | +0.0587 | -1.45 | -0.239 |
| prw | +0.145 | +0.129 | -0.0165 | +0.271 | +0.126 | +0.105 | -0.0401 |
| lwp | -0.0529 | -0.0474 | +0.00552 | -0.0196 | +0.0333 | -0.0478 | +0.00504 |
| low_cf | -0.12 | -0.0358 | +0.0846 | -0.072 | +0.0484 | -0.0949 | +0.0255 |
| clt | -0.598 | +1.17 | +1.77 | -0.432 | +0.166 | -0.0321 | +0.566 |

**poles 60-90**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | -16.9 | -17.8 | -0.93 | -13.9 | +2.95 | -17.1 | -0.169 |
| rlut | -1.08 | -0.227 | +0.852 | -0.828 | +0.25 | -0.444 | +0.635 |
| rsutcs | -0.0332 | +0.223 | +0.256 | +0.112 | +0.145 | +0.0309 | +0.064 |
| rlutcs | -3.65 | -3.44 | +0.211 | -3.82 | -0.161 | -3.41 | +0.248 |
| swcre | +16.9 | +18 | +1.19 | +14.1 | -2.8 | +17.1 | +0.233 |
| lwcre | -2.58 | -3.22 | -0.64 | -2.99 | -0.411 | -2.96 | -0.387 |
| pr | -0.33 | -0.308 | +0.022 | -0.351 | -0.0212 | -0.328 | +0.00187 |
| tas | +0.653 | +0.623 | -0.0296 | +0.649 | -0.00399 | +0.687 | +0.0345 |
| prw | +0.284 | +0.247 | -0.0367 | +0.179 | -0.104 | +0.319 | +0.0355 |
| lwp | -0.0319 | -0.0369 | -0.00495 | -0.0331 | -0.00119 | -0.0347 | -0.0028 |
| low_cf | -0.197 | -0.215 | -0.0176 | -0.238 | -0.04 | -0.218 | -0.0211 |
| clt | +11.7 | +14.3 | +2.61 | +11.1 | -0.615 | +11.9 | +0.161 |

**Arctic 60-90N**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | -0.586 | -0.61 | -0.0237 | -0.52 | +0.0654 | -0.612 | -0.0258 |
| rlut | -9.54 | -8.68 | +0.855 | -9.18 | +0.361 | -8.34 | +1.2 |
| rsutcs | +0.265 | +0.222 | -0.0434 | +0.265 | -2.84e-05 | +0.264 | -0.00107 |
| rlutcs | -8.12 | -7.89 | +0.231 | -7.9 | +0.224 | -7.68 | +0.437 |
| swcre | +0.851 | +0.832 | -0.0197 | +0.786 | -0.0655 | +0.876 | +0.0247 |
| lwcre | +1.42 | +0.796 | -0.624 | +1.28 | -0.137 | +0.657 | -0.762 |
| pr | -0.151 | -0.103 | +0.0481 | -0.0969 | +0.0543 | -0.127 | +0.0242 |
| tas | +0.169 | +0.0947 | -0.0738 | +0.33 | +0.162 | +0.167 | -0.00114 |
| prw | -0.0121 | +0.0675 | +0.0796 | +0.0188 | +0.031 | +0.123 | +0.135 |
| lwp | -0.0403 | -0.041 | -0.000656 | -0.0422 | -0.00188 | -0.0381 | +0.00223 |
| low_cf | -0.225 | -0.219 | +0.00608 | -0.167 | +0.0582 | -0.208 | +0.0172 |
| clt | +36 | +38.9 | +2.82 | +35.5 | -0.505 | +36.1 | +0.0456 |

**Antarctic 60-90S**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | -33.2 | -35 | -1.84 | -27.4 | +5.83 | -33.5 | -0.312 |
| rlut | +7.38 | +8.23 | +0.848 | +7.52 | +0.139 | +7.45 | +0.0697 |
| rsutcs | -0.332 | +0.223 | +0.555 | -0.0419 | +0.29 | -0.203 | +0.129 |
| rlutcs | +0.81 | +1 | +0.192 | +0.264 | -0.546 | +0.869 | +0.0591 |
| swcre | +32.9 | +35.3 | +2.39 | +27.3 | -5.54 | +33.3 | +0.441 |
| lwcre | -6.57 | -7.23 | -0.657 | -7.26 | -0.685 | -6.58 | -0.0106 |
| pr | -0.509 | -0.513 | -0.00414 | -0.605 | -0.0968 | -0.529 | -0.0205 |
| tas | +1.14 | +1.15 | +0.0147 | +0.967 | -0.17 | +1.21 | +0.07 |
| prw | +0.58 | +0.427 | -0.153 | +0.34 | -0.239 | +0.516 | -0.064 |
| lwp | -0.0308 | -0.0363 | -0.00553 | -0.0319 | -0.0011 | -0.0343 | -0.00347 |
| low_cf | -0.168 | -0.211 | -0.0426 | -0.313 | -0.144 | -0.23 | -0.0616 |
| clt | -12.6 | -10.2 | +2.39 | -13.3 | -0.725 | -12.3 | +0.276 |

**Sahara 18-30N**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | +8.73 | +8.5 | -0.225 | +15.2 | +6.44 | +8.02 | -0.702 |
| rlut | -9.56 | -12.9 | -3.36 | -8.92 | +0.632 | -8.84 | +0.716 |
| rsutcs | -2.87 | -1.94 | +0.93 | -2.61 | +0.257 | -2.65 | +0.225 |
| rlutcs | -5.39 | -6.94 | -1.55 | -9.02 | -3.63 | -7.73 | -2.33 |
| swcre | -11.6 | -10.4 | +1.15 | -17.8 | -6.18 | -10.7 | +0.926 |
| lwcre | +4.16 | +5.97 | +1.81 | -0.0983 | -4.26 | +1.11 | -3.05 |
| pr | -0.0683 | +0.0366 | +0.105 | -0.11 | -0.042 | -0.087 | -0.0187 |
| tas | -4.38 | -3.81 | +0.567 | -5.9 | -1.52 | -5.46 | -1.08 |
| prw | +1.07 | +2.47 | +1.4 | +0.556 | -0.514 | +0.387 | -0.683 |
| lwp | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| low_cf | -0.159 | -0.102 | +0.0576 | -0.0712 | +0.0878 | -0.146 | +0.0129 |
| clt | +10.8 | +14.5 | +3.69 | +12.8 | +1.99 | +10.5 | -0.282 |

**Arabia 18-30N**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | +3.54 | +2.44 | -1.1 | +11.8 | +8.25 | +5.81 | +2.27 |
| rlut | -10.3 | -13.4 | -3.05 | -13.7 | -3.36 | -12.6 | -2.24 |
| rsutcs | -1.53 | -0.993 | +0.535 | -3.23 | -1.7 | -2.57 | -1.04 |
| rlutcs | -9.07 | -9.91 | -0.842 | -9.55 | -0.485 | -8.98 | +0.0885 |
| swcre | -5.07 | -3.43 | +1.64 | -15 | -9.95 | -8.38 | -3.31 |
| lwcre | +1.26 | +3.47 | +2.21 | +4.13 | +2.87 | +3.59 | +2.33 |
| pr | +0.00478 | -0.341 | -0.345 | +0.694 | +0.689 | +0.585 | +0.58 |
| tas | -2.95 | -3.05 | -0.0955 | -2.25 | +0.703 | -2.61 | +0.34 |
| prw | +1.64 | +1.47 | -0.177 | +4.02 | +2.37 | +3.43 | +1.79 |
| lwp | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| low_cf | +0.00351 | -0.0491 | -0.0526 | -0.097 | -0.101 | +0.0364 | +0.0329 |
| clt | -2.07 | -1.79 | +0.286 | +3 | +5.07 | +3.86 | +5.93 |

**Kalahari**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | +1.77 | +1.47 | -0.3 | -4.85 | -6.62 | -0.569 | -2.34 |
| rlut | -37.9 | -34.1 | +3.78 | -25.5 | +12.3 | -32.6 | +5.29 |
| rsutcs | -5.69 | -4.49 | +1.2 | -3.5 | +2.2 | -4.9 | +0.796 |
| rlutcs | -12.2 | -10.2 | +2 | -9.89 | +2.28 | -12.7 | -0.5 |
| swcre | -7.47 | -5.96 | +1.5 | +1.36 | +8.82 | -4.33 | +3.14 |
| lwcre | +25.7 | +23.9 | -1.78 | +15.6 | -10.1 | +19.9 | -5.79 |
| pr | -0.348 | -0.813 | -0.465 | -0.554 | -0.207 | -0.159 | +0.189 |
| tas | -3.06 | -3.1 | -0.0432 | -2.93 | +0.13 | -2.97 | +0.0874 |
| prw | +1.17 | -0.789 | -1.96 | -0.62 | -1.79 | +1.59 | +0.418 |
| lwp | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| low_cf | -0.163 | -0.131 | +0.0319 | -0.144 | +0.0194 | -0.14 | +0.0236 |
| clt | +17.8 | +14.8 | -3.02 | +6.13 | -11.7 | +12.6 | -5.16 |

**Australia int**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | -3.5 | +3.08 | +6.58 | -7.91 | -4.41 | -12.8 | -9.3 |
| rlut | -8.97 | -18.5 | -9.52 | +6.14 | +15.1 | +5.9 | +14.9 |
| rsutcs | +10.7 | +10.4 | -0.279 | +11 | +0.282 | +10.5 | -0.201 |
| rlutcs | -0.318 | -1.64 | -1.32 | +0.0801 | +0.398 | -0.954 | -0.636 |
| swcre | +14.2 | +7.34 | -6.86 | +18.9 | +4.69 | +23.3 | +9.1 |
| lwcre | +8.65 | +16.8 | +8.19 | -6.06 | -14.7 | -6.86 | -15.5 |
| pr | -1.51 | -1.45 | +0.0598 | -1.58 | -0.0655 | -1.56 | -0.0526 |
| tas | -2.34 | -2.63 | -0.289 | -2.04 | +0.308 | -1.34 | +1 |
| prw | -4.54 | -3.74 | +0.8 | -4.42 | +0.122 | -1.41 | +3.13 |
| lwp | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| low_cf | -0.114 | -0.1 | +0.0136 | -0.117 | -0.00366 | -0.109 | +0.00507 |
| clt | +1.85 | +11.1 | +9.27 | -8.46 | -10.3 | -8.5 | -10.4 |

**Gobi/Taklamakan**

| variable | control bias | fct bias | fct - control | ncaero bias | ncaero - control | ctl1027 bias | ctl1027 - control |
|---|---|---|---|---|---|---|---|
| rsut | -9.12 | -11.8 | -2.72 | -10.7 | -1.61 | -7.03 | +2.1 |
| rlut | +3.43 | +3.87 | +0.439 | +3.12 | -0.311 | +1.75 | -1.68 |
| rsutcs | -9.79 | -12.9 | -3.14 | -10.9 | -1.07 | -10.8 | -0.99 |
| rlutcs | -0.777 | +0.54 | +1.32 | -0.555 | +0.221 | -0.341 | +0.435 |
| swcre | -0.672 | -1.09 | -0.415 | -0.124 | +0.547 | -3.76 | -3.09 |
| lwcre | -4.2 | -3.33 | +0.878 | -3.67 | +0.532 | -2.09 | +2.12 |
| pr | +0.0629 | +0.0534 | -0.00956 | +0.0271 | -0.0358 | +0.0665 | +0.00359 |
| tas | +0.629 | +1.36 | +0.73 | +0.374 | -0.256 | +0.821 | +0.192 |
| prw | +0.604 | +0.511 | -0.0922 | +0.364 | -0.239 | +1.11 | +0.502 |
| lwp | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| low_cf | -0.163 | -0.187 | -0.0245 | -0.175 | -0.0125 | -0.0731 | +0.0896 |
| clt | -0.472 | +1.42 | +1.89 | -5.92 | -5.45 | +5.15 | +5.62 |

</details>

### CMIP6 AMIP ranks (global RMS bias)

| run | albedo | clt | evspsbl | pr | prw | rlut | rsut | tas |
|---|---|---|---|---|---|---|---|---|
| control | 41 of 42 | 42 of 43 | 37 of 40 | 32 of 47 | 41 of 43 | 43 of 43 | 41 of 42 | 31 of 48 |
| fct | 41 of 42 | 42 of 43 | 37 of 40 | 29 of 47 | 41 of 43 | 43 of 43 | 41 of 42 | 32 of 48 |
| ncaero | 41 of 42 | 42 of 43 | 36 of 40 | 17 of 47 | 40 of 43 | 43 of 43 | 41 of 42 | 36 of 48 |
| ctl1027 | 41 of 42 | 42 of 43 | 36 of 40 | 30 of 47 | 40 of 43 | 43 of 43 | 41 of 42 | 34 of 48 |

### Maps

- [maps_jan1979_main1027_detrain.png](../figures/amip_compare/maps_jan1979_main1027_detrain.png)
- [maps_jan1979_fct.png](../figures/amip_compare/maps_jan1979_fct.png)
- [maps_jan1979_main1027_ncaero.png](../figures/amip_compare/maps_jan1979_main1027_ncaero.png)
- [maps_jan1979_main1027.png](../figures/amip_compare/maps_jan1979_main1027.png)
- [diff_jan1979_fct_minus_jan1979_main1027_detrain.png](../figures/amip_compare/diff_jan1979_fct_minus_jan1979_main1027_detrain.png)
- [diff_jan1979_main1027_ncaero_minus_jan1979_main1027_detrain.png](../figures/amip_compare/diff_jan1979_main1027_ncaero_minus_jan1979_main1027_detrain.png)
- [diff_jan1979_main1027_minus_jan1979_main1027_detrain.png](../figures/amip_compare/diff_jan1979_main1027_minus_jan1979_main1027_detrain.png)

<!-- END compare_runs.py -->
