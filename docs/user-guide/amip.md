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
- **Radiation**: RRTMGP correlated-k (`radiation: rrtmg`, an alias of the
  same scheme) with the full reference gas tables (`rrtmgp_gas_tables: full`,
  LW 256 / SW 224 g-points), McICA cloud overlap, no in-cloud inhomogeneity
  thinning (`cloud_inhomogeneity_factor: 1.0`).
- **Convection**: Zhang–McFarlane (CAM6 port).
- **Turbulence + cloud fraction**: prognostic CLUBB; `clouds: cam6_clubb`.
- **Microphysics**: Morrison double-moment with CAM6 MG2 in-cloud warm rain.
- **Gravity-wave drag**: McFarlane (orographic).
- **Surface**: CESM Large–Yeager bulk fluxes; interactive multilayer land
  with the two-leaf canopy (`land_surface_scheme: two_leaf`).

The same physics deck runs on other grids through the shared column loop;
each of these decks inherits `amip_production.yaml` (directly, or through
another per-grid deck) and overrides grid, dynamics, cadence, input-file and
radiation-execution rows:

| Deck | Grid / dycore |
|------|---------------|
| `config/amip/amip_production_latlon48.yaml` | lat-lon C-grid, 48 x 96, L32 |
| `config/amip/amip_production_spectral_t31.yaml` | Gaussian/spectral T31, L32 |
| `config/amip/amip_production_fv3duo_c24.yaml` | cubed sphere, FV3 duo column lane, C24 L32 |
| `config/amip/amip_production_fv3duo_c48.yaml` | cubed sphere, FV3 duo column lane, C48 L32 |

The previous production deck (Sundqvist clouds, L36, MPAS) is kept runnable
as `config/amip/amip_sundqvist_l36.yaml`.

**Cubed sphere:** the FV3 duo is the only cubed-sphere atmosphere dycore.
`--grid-type cubed_sphere` resolves to `--discretization fv3_duo`, and the
retired cubed-sphere selections (`centered`, `finite_volume`, `cdgrid`) are
refused. Full physics on the cubed sphere runs only through the FV3 duo
column lane (the two `fv3duo` decks above); see
[cube_duo_only_retirement.md](../architecture/cube_duo_only_retirement.md).

## How to run an AMIP CMIP simulation

Production AMIP is `scripts/run/run_amip.py --config
config/amip/amip_production.yaml` plus the machine input paths of
`config/amip/amip_production.sh` (Levante) or
`config/amip/amip_production.ginsburg.sh` (Ginsburg).

`scripts/run/run_amip_smoke_deck.py` (formerly `run_amip_cmip6_deck.py`) is
NOT production: it wraps `run_amip.py` with a historical resolution-16, L30 Sundqvist / SBM /
Louis smoke stack on flat terrain (no land) and synthetic forcing by default,
to exercise the transient forcing plumbing (prescribed SST/SIC + GHG, ozone,
solar, aerosol, volcanic) on lat-lon, Gaussian/spectral and MPAS/Voronoi.
Its default grid is `--grid-type latlon`; `gaussian` and `voronoi` also run,
while `cubed_sphere` (with `--discretization finite_volume`) is a retired
cubed-sphere selection and is refused. On `latlon` the deck's aerosol-CCN
coupling is off by default (`--no-aerosol-ccn`), because `--aerosol-ccn` is
refused together with its Sundqvist clouds (`cloud scheme 'sundqvist' with an
in-cloud (aerosol/CCN) droplet number: no reference ...`).

Pick the level that matches what you want:

### A. Quickest — pipeline smoke (synthetic forcing, minutes)

Checks that the forcing pipeline runs end to end.  No data needed for the
synthetic channels; the deck generates CMIP6-shape forcing with
`--auto-generate`.  The aerosol channel defaults to the production aerosol
file (a Levante path); elsewhere pass `--aerosol-file` or `--no-aerosol`.

```bash
# Gray radiation, 2 days per case (the script's default --days):
python scripts/validate/smoke_test_amip_all_grids.py
#   latlon/{centered,finite_volume,latlon_cgrid}
#   gaussian/spectral
#   voronoi/mpas   (--turbulence none --allow-disabled-physics)
#   (no cube case: this full-physics smoke setup is refused on the cube
#   until FV3-duo parity, so the cube cases were removed from this matrix, #2782)

# Or a single short run on one grid (a 1-day run of this command, with
# --days 1, passed on 2026-12-03 at da9d4a82b2):
JAX_ENABLE_X64=1 python scripts/run/run_amip_smoke_deck.py \
    --grid-type latlon --discretization finite_volume \
    --resolution 24 --days 30 --ic default --no-aerosol-ccn --auto-generate \
    --output results/amip_smoke
```

> The synthetic deck has **fake SST** (noise) — fine for a pipeline check,
> NOT scientific AMIP.  For realism use the real-data path below.

### B. Realistic — ERA5 initial condition (no credentials)

The deck default `--ic era5` pulls the initial atmospheric state from the
**public ARCO ERA5** store on GCS (no account needed), giving real winds +
moisture and avoiding the cold-start drift of the uniform IC.  The deck
uses the ERA5 IC on lat-lon and Gaussian; on MPAS it falls back to the
uniform IC (and refuses an explicit `--ic era5`), although `run_amip.py`
itself loads ERA5 on MPAS (the production deck sets `ic: era5`).

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip_smoke_deck.py \
    --grid-type latlon --discretization finite_volume \
    --resolution 72 --days 120 --dt "${DT:?set an independently validated lat-lon timestep}" \
    --radiation rrtmg --ic era5 --no-aerosol-ccn \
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
    --grid-type latlon --discretization finite_volume \
    --resolution 72 --days 10950 --dt "${DT:?set an independently validated lat-lon timestep}" \
    --rad-update-steps 18 --diag-days 30 --checkpoint-days 365 \
    --radiation rrtmg --ic era5 --no-aerosol-ccn \
    --sst-file /data/tosbcs_input4MIPs_*_PCMDI-AMIP-1-1-9_gn_*.nc \
    --output results/amip30y_latlon

# 3. Or the per-grid launcher (checkpointed + resumable; lat-lon, Gaussian
#    and Voronoi rows only, its refused cube row was removed in #2782):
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
`--dt-auto` uses the RCE stability ladder in
`legoesm.driver.rce_dt.auto_dt_rce` (T47→150 s, voronoi→300 s).
Lat-lon has no independently measured ladder: automatic selection is refused
and no startup timestep advice is given. Supply an explicitly validated `--dt`;
the examples above require that value in `DT`. The all-grid launchers (which use
`--dt-auto`) carry no lat-lon case; run lat-lon directly with an explicit `--dt`.

### 2.5° resolution per grid

| Grid | `--grid-type / --discretization` | `--resolution` |
|------|----------------------------------|----------------|
| Lat-lon | `latlon / finite_volume` | `72` |
| Gaussian | `gaussian / spectral` | `47` (T47) |
| Voronoi/MPAS | `voronoi / mpas` | `5` (level 5) |

### Forcing files

The deck reads five CMIP6-schema files from `--forcing-dir` (default
`data/forcing_amip`; generated synthetic with `--auto-generate`, or drop real
input4MIPs files in with these names) and the aerosol file from
`--aerosol-file` (default: the production aerosol file, a Levante path):

| File | Purpose | Schema reference |
|------|---------|------------------|
| `sst_sic_amip_<sy>-<ey>.nc` | SST + SIC monthly | HadISST (or `--sst-file` for input4MIPs AMIP II bcs) |
| `ghg_amip_<sy>-<ey>.nc` | Annual GHG | input4MIPs `greenhouse_historical_plus` |
| `ozone_amip_clim.nc` (or `_<sy>-<ey>.nc`) | Ozone clim or interannual | input4MIPs vmro3 (CCMI-1-0) |
| `solar_amip_<sy>-<ey>.nc` | Daily TSI + 14-band | MPI-M `swflux_14band_cmip6_*` |
| `--aerosol-file` (generator writes `aerosol_amip_clim.nc`) | Monthly AOD | Kinne-style |
| `volcanic_amip_<sy>-<ey>.nc` | Volcanic AOD | CMIP6 `bc_aeropt_cmip6_volc_*` |

Regenerate / seed the synthetic deck (non-SST channels are units-correct):

```bash
python scripts/data/generate_amip_forcing.py --out data/forcing_amip \
    --start-year 1979 --end-year 2014
```

### Validate a finished run

```bash
python scripts/validate/validate_amip_run.py results/amip30y_latlon
```

See [`amip_cmip_allgrids.md`](amip_cmip_allgrids.md) for the all-grids
forcing/physics-wiring runbook and [`forcing/AMIP.md`](forcing/AMIP.md) for
the build trace.

## Overview

The AMIP driver (`scripts/run/run_amip.py`) couples the components below.
Defaults shown are the bare-CLI defaults; production runs set every scheme
explicitly through `--config` (see above).

- **Dynamics**: `--grid-type {cubed_sphere,gaussian,latlon,mpas,voronoi,icosahedral,mpas_voronoi}`
  (unset resolves to `cubed_sphere`) with `--discretization` (unset resolves
  per grid: `fv3_duo` on the cubed sphere, `mpas` on Voronoi, `centered`
  otherwise); `--vertical-coord {sigma,hybrid,cam_l32}` (default `hybrid`).
  The unset-grid default therefore selects the FV3 duo main lane, which
  refuses the full-physics defaults below (and `--nlev` other than 5 or 10):
  pass `--grid-type` or `--config`.
- **Radiation**: `--radiation {none,gray,rrtmgp,rrtmg,ecrad_ifs}` (default `gray`)
  - **Gray**: Two-stream (Frierson 2006) with moisture-dependent LW optical depth
  - **RRTMGP** (`rrtmgp`; `rrtmg` is an alias for the same scheme): correlated-k
    (Pincus et al. 2019) via bundled jax-rrtmgp
  - Optional diurnal cycle (`--diurnal-cycle`) with instantaneous solar zenith angle
- **Convection**: `--convection` (default `tiedtke`; production `zhang_mcfarlane`)
- **Turbulence**: `--turbulence` (default `louis`; production `clubb`)
- **Surface fluxes**: `--surface-bulk-scheme {constant,coare3,large_yeager,large_yeager_cesm,none}` (default `constant`)
- **Clouds**: `--clouds {none,sundqvist,xu_randall,cam6_clubb,resolved}` (default `xu_randall`; `cam6_clubb` runs only on the column loop: MPAS or a `column_lane` deck)
- **Microphysics**: `--microphysics {none,kessler,sundqvist,seifert_beheng,morrison,thompson,thompson_aerosol,p3,sdm,fast_sbm,ifs_cloudsc,icon_graupel,icon_cloudice,icon_cloudice2mom,icon_aes_graupel}` (default `sundqvist`; production `morrison`). `thompson_aerosol` runs on the hydrostatic MPAS grid only, and both Thompson schemes need `--precision fp64` or another 64-bit mode. Their options go into a block `thompson:` or `thompson_aerosol:` of the deck, or `--thompson` / `--thompson-aerosol` as JSON; [which scheme?](choosing_options.md#4-which-microphysics)
- **Gravity-wave drag**: `--gravity-wave-drag` (default `mcfarlane`; `+`-joined compositions such as `hines+mcfarlane` accepted)
- **Ozone**: `--ozone-source {standard,analytical,mls,none}` or `--ozone-forcing external --ozone-file …`
- **GHG / aerosol**: `--ghg-forcing {constant,external}`, `--aerosol-forcing {off,external}`, `--aerosol-ccn`
- **Paleoclimate**: `config/paleo/` holds the PMIP4 orbit, gases and solar constant of 1850, 6 ka and 21 ka;
  see [forcing/paleoclimate.md](forcing/paleoclimate.md)
- **Land**: `--use-multilayer-land` (interactive Richards land; production on; refused off the column loop)
- **Surface**: Prescribed SST + SIC from NetCDF, blending surface temperature,
  albedo, and emissivity
- **Diagnostics**: Energy budget tracking, optional monthly-mean accumulation (`--monthly-means`)

## Radiation modes

> **The bare-CLI `run_amip.py --grid-type latlon` examples in this section and in
> [Example commands](#example-commands) do not run on current `main`.** Checked
> 2026-12-03 at `da9d4a82b2` with 1-day runs (analytical SST): with the default
> hybrid vertical coordinate they are refused with `convection='tiedtke' needs
> omega, which is diagnosed by PURE-sigma continuity; a hybrid coordinate would
> get a wrong omega`; with `--vertical-coord sigma` added they stop with
> `TypeError: scan body function carry input and carry output must have equal
> types`. They are kept as flag references. The production decks above and the
> smoke deck with `--no-aerosol-ccn` (below; a 1-day lat-lon run passed on
> 2026-12-03) are the supported paths; the production decks were not re-run here.

### Gray radiation (default)

The Frierson (2006) gray two-stream scheme:
- LW optical depth depends on latitude and moisture: dtau_k = tau_moist_coeff * q_v * dp_k / g [m²/kg]
- SW uses Beer-Lambert absorption (no scattering)
- Seasonal solar cycle; daily-mean insolation (default) or diurnal cycle
- Fast, stable, well-tested; suitable for idealized experiments

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip.py --grid-type latlon \
    --radiation gray \
    --dataset cobe --forcing-path /path/to/COBE-SST2.nc \
    --days 30 --resolution 16 --dt 600
```

### RRTMG radiation

RRTMGP correlated-k radiation (Pincus et al. 2019):
- Gas tables `reduced` (default; LW 128 / SW 112 g-points) or `full`
  (LW 256 / SW 224, the production deck's choice)
- Full gas absorption: H2O (interactive), CO2, CH4, N2O, O3
- Seasonal solar geometry; daily-mean (default) or diurnal cycle cos zenith
- Sea-ice/ocean blended surface albedo and emissivity
- Optional cloud-radiation coupling (`--clouds`)
- Ozone from `--ozone-source` (default `standard`) or a file (`--ozone-forcing external`)

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip.py --grid-type latlon \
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
| CFC-11, CFC-12 and other halogens | **Active, prescribed** | Fixed global means in the RRTMGP builder; CFC-11/12 (and optional halogens) from `--ghg-file` under `--ghg-forcing external` | Uniform in space |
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

See the warning under [Radiation modes](#radiation-modes): these bare-CLI
examples do not run on current `main`.

### Gray radiation (default, fast)

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip.py --grid-type latlon \
    --dataset cobe \
    --forcing-path /path/to/MODEL.SST.COBE-SST2.nc \
    --days 30 --resolution 16 --dt 600
```

### RRTMG radiation with checkpointing

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip.py --grid-type latlon \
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
JAX_ENABLE_X64=1 python scripts/run/run_amip.py --grid-type latlon \
    --radiation rrtmg \
    --dataset cobe \
    --forcing-path /path/to/COBE-SST2.nc \
    --co2-ppmv 830 \
    --days 200
```

### Full-physics RRTMG with clouds and diurnal cycle

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip.py --grid-type latlon \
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

### Restart from checkpoint

```bash
JAX_ENABLE_X64=1 python scripts/run/run_amip.py --grid-type latlon \
    --restart-from results/amip_rrtmg_1yr/checkpoint_day_0030.npz \
    --forcing-path /path/to/HadISST_sst.nc \
    --days 365
```

## Expected outputs

Each run creates a timestamped subdirectory under `results/amip/` (or the
path given by `--output`) containing:

| File | Description |
|------|-------------|
| `experiment_config.json` | The resolved run configuration |
| `run_manifest.json` | Reproducibility record (resolved config, code version, final-state digest) |
| `results.txt` | Configuration, radiation scheme, diagnostics table, wall time |
| `timeseries.npz` | NumPy archive with all time series arrays |
| `snapshots.npz` | 2-D fields at selected days |
| `checkpoint_day_NNNN.npz` | Checkpoint files (if `--checkpoint-days` > 0) |
| `monthly_means.npz` | Zonal/global monthly means (if `--monthly-means` enabled) |

The driver writes no figures by default; pass `--plot`, or run
`scripts/plot/plot_amip.py <run_dir>` on `timeseries.npz`.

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
| Column energy | Total energy: enthalpy, latent, kinetic, surface geopotential [J/m²] | Both |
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
| Checkpoint/restart | **Active** | NPZ-based, reproducible |
| Experiment config | **Active** | JSON-serializable `AMIPExperimentConfig` |
| Diurnal cycle | **Active** | Instantaneous cos(SZA) per column; `--diurnal-cycle` |
| Cloud-radiation coupling | **Active** | `--clouds` cloud fraction → RRTMGP cloud optics |
| Microphysics | **Active** | Sundqvist default; Kessler, Morrison (MG2/SAM), Thompson (also aerosol-aware), P3, … via `--microphysics` |
| Ozone | **Active** | Standard (US Std Atm), analytical (lat-dependent), or MLS climatology; `--ozone-source` |
| Dynamic albedo | **Active** | Temperature/zenith-dependent ice+snow albedo; `--dynamic-albedo` |
| Energy budget | **Active** | Online column energy, TOA balance, residual tracking |
| Monthly means | **Active** | Zonal-mean and global-mean monthly accumulation; `--monthly-means` |
| GHG time-varying | **Active** | `GHGConfig(source="file")` with NetCDF time interpolation |
| Experiment templates | **Active** | piControl, historical, SSP2-4.5, SSP5-8.5, AMIP, 1pctCO₂; `create_experiment_config()`; default grid MPAS level 4 (on MPAS `resolution` is the subdivision level) |
| CMOR output | **Active** | CF-1.8/CMIP6 DRS NetCDF via `CFWriter` |
| Restart/reproducibility | **Active** | SHA-256 state digests, config hashes; `verify_reproducibility()` |
| Tuning validation | **Active** | `legoesm.tuning.validate_tuning()` |
| Ozone from file | **Active** | `--ozone-forcing external --ozone-file …` (CMIP6 `vmro3`, climatology or interannual) |
| Aerosol from file | **Active** | `--aerosol-forcing external --aerosol-file …`; CCN coupling via `--aerosol-ccn` |
| Solar TSI variation | **Active** | `SolarConfig(source="file")` with NetCDF time interpolation |

## Recommended stable settings

For a first run:

- **Grid**: pass `--grid-type` explicitly (see the Dynamics bullet above), or
  start from one of the production decks with `--config`.
- **Time step**: `--dt-auto` picks the RCE stability-ladder value for supported
  grids and resolutions. Lat-lon requires an explicitly validated `--dt`;
  automatic advice is unavailable until independently measured.
- **Diagnostics**: every 5 days (`--diag-days 5`, the default)
- **Radiation**: `gray` for fast iteration, `rrtmg` for realistic forcing
- **Radiation cadence**: every step by default; `--rad-update-steps N` to call
  RRTMGP every N steps

## CLI reference

```
# Grid and integration
--config PATH                     YAML run config (e.g. config/amip/amip_production.yaml)
--grid-type {cubed_sphere,gaussian,latlon,mpas,voronoi,icosahedral,mpas_voronoi}
                                  Grid (unset resolves to cubed_sphere -> fv3_duo)
--discretization NAME             Dycore (unset: fv3_duo / mpas / centered per grid)
--dt-auto                         Use the RCE stability-ladder dt (unavailable for lat-lon)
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
--radiation {none,gray,rrtmgp,rrtmg,ecrad_ifs}  Radiation scheme (default: gray)
--rad-update-steps INT            Radiation call frequency [steps] (default: 1)
--diurnal-cycle                   Use instantaneous solar zenith angle (default: off)
--co2-ppmv FLOAT                  CO2 concentration [ppmv] for RRTMG (default: 415)
--ch4-ppbv FLOAT                  CH4 concentration [ppbv] for RRTMG (default: 1900)
--n2o-ppbv FLOAT                  N2O concentration [ppbv] for RRTMG (default: 332)
--ozone-source {standard,analytical,mls,none}  Ozone profile (default: standard)
--clouds {none,sundqvist,xu_randall,cam6_clubb,resolved}  Cloud fraction scheme (default: xu_randall)

# Physics
--microphysics {none,kessler,sundqvist,seifert_beheng,morrison,thompson,thompson_aerosol,p3,sdm,fast_sbm,ifs_cloudsc,icon_graupel,icon_cloudice,icon_cloudice2mom,icon_aes_graupel}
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

`scripts/validate/validate_amip_run.py` reads `timeseries.npz` and
`results.txt` from a run directory and checks bounds for blow-up and
conservation, not agreement with observations:

```bash
python scripts/validate/validate_amip_run.py results/amip_run/ [--strict]
```

| Check | Bound | Failure |
|-------|-------|---------|
| Final global-mean T_atm | 200 < T < 320 K | fatal |
| Final global-mean precipitation | 0–30 mm/day | warning (skipped if absent) |
| Final global-mean CWV | 0 < CWV < 200 kg/m² | fatal (skipped if absent) |
| Final global-mean SIC | 0–1 | fatal (skipped if absent) |
| Final max wind | ≤ 200 m/s | fatal |
| TOA energy residual | < 500 / 200 / 50 W/m² (cold start / spin-up / production, by simulated days) | fatal |
| `sw_up_toa`, `lw_up_toa`, `sw_net_sfc`, `lw_net_sfc` | within ±2000 W/m² | fatal (skipped if NaN or infinite) |
| Mean p_s relative change | < 5 % | fatal |
| Moisture residual | < 5 mm/day | warning |

The script also checks the time-mean maximum cell latent heat flux and the
convective energy/water pairing; read the script for those thresholds.
