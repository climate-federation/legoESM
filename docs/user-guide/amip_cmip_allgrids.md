# AMIP on all grid types

## Production physics on other grids

The CAM6 production deck `config/amip/amip_production.yaml` (MPAS/Voronoi
level 6, L32) runs on the other grids through the shared column loop. Each
per-grid deck inherits it (directly, or through another per-grid deck) and
overrides grid, dynamics, cadence, input-file and radiation-execution rows; see the
table in [amip.md](amip.md#production-configuration-legoesm-10):
`amip_production_latlon48.yaml` (lat-lon), `amip_production_spectral_t31.yaml`
(Gaussian/spectral), `amip_production_fv3duo_c24.yaml` and
`amip_production_fv3duo_c48.yaml` (cubed sphere, FV3 duo column lane).

A standalone spectral run (without `column_lane: true`, which the spectral
production deck sets) still refuses physics schemes that carry prognostic state
between steps, because that loop does not thread the physics carry.

The FV3 duo is the only cubed-sphere atmosphere dycore. The retired
cubed-sphere discretizations (`centered`, `finite_volume`, `cdgrid`) are
refused; see
[cube_duo_only_retirement.md](../architecture/cube_duo_only_retirement.md).

## Forcing smoke deck

`scripts/run/run_amip_smoke_deck.py` is **not** the production
configuration. It wraps `run_amip.py` with a fixed smoke stack and synthetic
forcing to exercise the forcing plumbing. Its defaults: radiation `rrtmg`,
clouds `sundqvist`, microphysics `morrison` (with the `kk2000` warm-rain
law), convection `sbm`, turbulence `louis`, gravity-wave drag `mcfarlane`,
and `--aerosol-ccn`, `--dynamic-albedo`, `--diurnal-cycle` on. Its default
`--grid-type cubed_sphere` resolves to the retired `finite_volume` cube and
is refused, so pass another grid. On lat-lon the default `--aerosol-ccn` is also
refused together with the default Sundqvist clouds, so pass `--no-aerosol-ccn`
(the deck forwards aerosol-CCN and dynamic albedo only on the cubed-sphere and
lat-lon pipeline paths and skips them on Gaussian and MPAS; a
1-day lat-lon run with it passed on 2026-12-03 at `da9d4a82b2`).

### 2.5° resolution map

| Grid | `--grid-type/--discretization` | `--resolution` | approx |
|------|-------------------------------|----------------|--------|
| Lat-lon | latlon / finite_volume | 72 | 2.5° |
| Gaussian | gaussian / spectral | 47 (T47) | ~2.5° |
| Voronoi | voronoi / mpas | 5 (level 5, 10242 cells) | ~2.2° |

### 30-year run template

```bash
JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 \
  .venv/bin/python scripts/run/run_amip_smoke_deck.py \
  --forcing-dir data/forcing_amip --auto-generate \
  --start-year 1979 --end-year 2009 \
  --grid-type latlon --discretization finite_volume \
  --resolution 72 --nlev 30 --days 10950 \
  --checkpoint-days 365 --diag-days 30 \
  --radiation rrtmg --no-aerosol-ccn --output results/amip30y_latlon \
  --extra --production-profile
```

Repeat with the other rows of the resolution map. `--extra` forwards the
remaining arguments to `run_amip.py`.

### Time step and integrator

- `--dt-auto` (run_amip and the deck) takes the timestep from
  `legoesm.driver.rce_dt.auto_dt_rce`: T47→150 s, voronoi→300 s.
  Lat-lon automatic selection is refused and startup advice is withheld until
  independently measured; supply an explicitly validated `--dt`. The all-grid
  launcher therefore refuses its lat-lon auto-dt case; run that case directly
  with an explicit `--dt` instead.
- `--time-integrator auto` (the run_amip default) lets the component factory
  pick each dycore's own integrator (`ssp_rk54_scan` on MPAS). An explicit
  integrator name is forwarded unchanged.

## The real-data combination

A realistic AMIP run combines GHG, an ERA5 initial condition, observed
SST/SIC and spin-up. Each piece is wired:

| Piece | Source | Credentials | How |
|-------|--------|-------------|-----|
| GHG/ozone/solar/volcanic | synthetic deck (units-correct) or real input4MIPs | none | `--auto-generate` or drop real files in `--forcing-dir` |
| Aerosol | `--aerosol-file` (default: the production aerosol file, Levante path) | none | `--aerosol-file <path>` or `--no-aerosol` |
| **ERA5 IC** | **public ARCO ERA5** (`gs://gcp-public-data-arco-era5/...`) | **none** | deck default `--ic era5` uses it; override `--ic-path` |
| **Observed SST/SIC** | PCMDI / input4MIPs AMIP II bcs (`tosbcs` K, `siconcbcs` %) | ESGF account | `--sst-file <path>` (deck defaults the var/unit flags) |
| **Spin-up** | checkpointed multi-year run | n/a | `--checkpoint-days 365` |

The synthetic forcing (noise SST, historical GHG) is a pipeline check, not
a scientific AMIP: its SST is not observed.

### Stage + run

```bash
# 1. Verify ERA5 reachability + (once downloaded) validate the real SST:
python scripts/data/stage_amip_realdata.py --print-esgf          # ESGF steps
python scripts/data/stage_amip_realdata.py --sst-file /data/tosbcs_*.nc

# 2. Checkpointed campaign over the grids in the launcher:
export ERA5_IC_PATH=gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3
export SST_FILE=/data/tosbcs_input4MIPs_*_PCMDI-AMIP-1-1-9_gn_187001-202112.nc
bash scripts/run/run_amip30y_allgrids_local.sh   # era5 IC + real SST + dt-auto
```

The launcher has no cubed-sphere row: its old `cubed_sphere finite_volume 36`
row selected the retired finite_volume cube and was refused, so it was removed (#2782).

The units-attribute guard in `legoesm.forcing.amip` cross-checks the SST
file's Kelvin/Celsius and percent/fraction against the deck flags, so a
wrong file/flag combination fails (tests/unit/test_amip_real_sst.py). The
deck uses the ERA5 IC on lat-lon and Gaussian; on Voronoi/MPAS it falls
back to the uniform IC and refuses an explicit `--ic era5`, although
`run_amip.py` itself loads ERA5 on MPAS (`era5_to_mpas_carry`).
