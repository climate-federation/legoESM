# AMIP Forcing Files — `scripts/run/run_amip.py`

## 1. Expected schema (from loader code)

| Forcing File | Variables | Dimensions/Shape | Bands/Levels | Code Line/Notes |
|---|---|---|---|---|
| SST/SIC — `--forcing-path` (COBE preset) | `SST_cpl` [K], `ice_cov` [%], `time`, `lat`, `lon` | `(ntime, nlat, nlon)` regular lat-lon; regridded to `(ntime, 6, n, n)` CS or `(ntime, n_lat, n_lon)` Gaussian | Surface only (no vertical, no bands) | `amip.py` preset; `amip.py` loader (`load_amip_forcing`); `sic_scale=0.01` (% → fraction), `sst_offset=0.0` |
| SST/SIC — `--forcing-path` (HadISST preset) | `sst` [°C], `sic` [fraction], `time`, `lat`, `lon` | `(ntime, nlat, nlon)` | Surface only | `amip.py`; `sst_offset=+273.15` (°C → K), `sic_scale=1.0` |
| SST/SIC — `--forcing-path` (custom) | `--sst-var`/`--sic-var` (user-set), `time`, `lat`, `lon` | `(ntime, nlat, nlon)` or `(nlat, nlon)` → broadcast to `(1, nlat, nlon)` | Surface only | `model_driver.py`; `amip.py` |
| SST/SIC — `--forcing-path` (ICON unstructured) | `<sst_var>`, `<sic_var>`, `clon` [rad], `clat` [rad], `time` | `(ntime, ncell)` unstructured; KD-tree nearest-neighbour regridded to target | Surface only | `amip.py` `_load_icon_unstructured`; detected by presence of `cell` dim + `clon`/`clat` |
| SIC split file — `--sic-path` (ICON) | `<sic_var>` only | `(ntime, ncell)` | Surface only | `amip.py`; opened separately when `sic_path` non-empty |
| Ozone — `--ozone-file` (when `--ozone-forcing external`) | auto-detected: `ozone` / `vmro3` / `o3` / `O3` / `tro3` [mol/mol], `time`, `lat`, optional `plev`/`level`/`lev` | `(time, lat[, plev])`; CMIP6 `(time, plev, lat[, lon])` → zonal mean, axes swapped to `(time, lat, plev)` | Vertical levels from `plev` (Pa; hPa auto-converted when the units are hPa/mb/millibar/mbar, or unitless with a maximum below 1500) | `external.py` `get_ozone_at_time`; `_detect_ozone_varname`, `_load_monthly_zonal_with_levels`; 12 records → cyclic monthly interpolation, more than 12 → non-cyclic interpolation on the file's calendar (`_interp_monthly_noncyclic`) |
| GHG annual — `--ghg-file` (when `--ghg-forcing external`) | `CO2` [1e-6], `CH4` [1e-9], `N2O` [1e-9], `CFC_11` [1e-12], `CFC_12` [1e-12], `time` (fractional year, "year as %Y.%f") | `(time, lat=1, lon=1)` → squeezed to `(time,)`; 5 separate 1-D series | Global-mean scalar; no bands/levels | `external.py` `_load_ghg_annual_file`; `external.py` `get_ghg_at_time` annual_file branch; day→year via `start_year + day/365.0` (noleap model clock; 2026-07-21) |
| Solar TSI — `--solar-file` (when `--solar-source file`) | `tsi` (or user `--solar-tsi-var`, e.g. `TSI`; case-insensitive lookup), `time` (days) | `(time,)` 1-D | Broadband scalar; no bands | `external.py`; `_load_timeseries`; abs-day via calendar-date `_simday_to_file_day(day, start_year, anchor)` (no fixed 1850 ref; 2026-07-21) |
| Solar spectral — `--solar-file` (when `--solar-source spectral_file`) | TSI (`--solar-tsi-var`, required: a missing TSI variable raises), `solar_fraction_by_gpt` (or `--solar-spectral-var`), `time`; names looked up case-insensitively | `time` `(N,)`; spectral `(time, nspec)` | Per-band input (`nspec` equal to the SW table's band count, 14) is expanded to the table's g-points via `bnd_limits_gpt`, distributing each band's fraction in proportion to the table's `solar_source_quiet`; `--solar-spectral-band-order rrtmg_sw` rotates an RRTMG-SW-ordered file (the MPI-M CMIP6 file) to RRTMGP order | `external.py` `get_solar_forcing_at_time`, `_load_time_gpt`, `_expand_bands_to_gpoints` |
| Aerosol — `--aerosol-file` (when `--aerosol-forcing external`) | `aod` [dimensionless], `time`, `lat`/`latitude`, optional `lon`, optional band axis | `(time, [band,] lat[, lon])` | A band axis with SW band edges is collapsed solar-weighted (`band="gray"`, radiation) or to the 550 nm band (`band="vis"`, droplet number); when the caller passes model longitudes the file must have a `lon` axis and is regridded bilinearly per column, otherwise it is zonally averaged | `external.py` `get_aerosol_at_time`, `_load_monthly_zonal_anchored`, `_collapse_sw_bands`; 12 records cyclic, more non-cyclic |
| Volcanic aerosol — `--volcanic-aerosol-file` | CMIP6 `ext_sun` (+ `ext_earth`, `omega_sun`, `g_sun`) on an `altitude` axis, or a legacy column `aod` | CMIP6: `(solar_bands, lat, altitude, month)` | CMIP6 files are detected by `ext_sun` and integrated over altitude; scaled by `--volcanic-aerosol-scale` and added on top of the baseline aerosol; a file with only LW `ext_earth` (no `ext_sun`) is rejected | `external.py` `_load_volcanic_auto`, `_load_volcanic_cmip6` |

## 2. Actual file structures on HPC (MPI-M `/pool/data/ICON/grids/public/mpim`)

| File | Dimensions | Key Variables | Bands/Levels | Time axis |
|---|---|---|---|---|
| `common/solar_radiation/swflux_14band_cmip6_1850-2299-v3.2.nc` | `time=5400, numwl=14` | `TSI` (time,) [W/m²], `SSI` (time, numwl) [W/m²], `SSI_frac` (time, numwl), `year`, `month`, `lb`/`ub` (numwl) [nm] | 14 RRTMG-SW bands | `"days since 1850-01-01 00:00:00"`, float64 |
| `independent/greenhouse_gases/greenhouse_historical_plus.nc` | `time=2021, lat=1, lon=1` | `CO2` [1e-6], `CH4` [1e-9], `N2O` [1e-9], `CFC_11` [1e-12], `CFC_12` [1e-12] | Global scalar | `"year as %Y.%f"`, float64 |
| `common/aerosol_kinne/aeropt_kinne_sw_b14_fin_*_rast.nc` (fine mode, SW) | `time=12, lnwl=14, lat=180, lon=360, lev=40` | `aod/asy/ssa` (time, lnwl, lat, lon) [f32], `z_aer_fine_mo` (time, lev, lat, lon), `fp1`/`fp4` (time, lat, lon), `zbot`/`ztop` (lev, lat, lon), `asl` (lat, lon) | 14 SW bands, 40 altitude layers | `"days since 2000-01-01 00:00"`, monthly mid-days 14…349 |
| `common/aerosol_kinne/aeropt_kinne_sw_b14_coa_rast.nc` (coarse, SW) | `time=12, lnwl=14, lat=180, lon=360, lev=40` | `aod/asy/ssa`, `z_aer_coarse_mo`, `zbot`/`ztop`, `asl` | 14 SW bands, 40 layers | Same as above |
| `common/aerosol_kinne/aeropt_kinne_lw_b16_coa_rast.nc` (coarse, LW) | `time=12, lnwl=16, lat=180, lon=360, lev=40` | `aod/asy/ssa`, `z_aer_coarse_mo`, `zbot`/`ztop`, `asl` | **16 LW bands** (matches RRTMG-LW), 40 layers | Same |
| `common/aerosol_volcanic_cmip6/bc_aeropt_cmip6_volc_lw_b16_sw_b14_*.nc` | `solar_bands=14, terrestrial_bands=16, latitude=36, altitude=70, month=12` | `ext_sun`/`omega_sun`/`g_sun` (solar_bands, latitude, altitude, month) [1/km]; `ext_earth`/`omega_earth`/`g_earth` (terrestrial_bands, latitude, altitude, month); `wl1_sun`/`wl2_sun`, `wl1_earth`/`wl2_earth` | 14 SW + 16 LW bands, **70 altitude levels (5 → 39.5 km)** | Dim `month=12`; altitude in km; per-year file |
| `common/ozone_cmip6_forcing/historical/vmro3_input4MIPs_ozone_CMIP_UReading-CCMI-1-0_gn_*.nc` | `time=600, plev=66, lat=96, lon=144, bound=2` | `vmro3` (time, plev, lat, lon) [mol mol⁻¹]; `bounds_plev/bounds_lat/bounds_lon` | 66 pressure levels (1000 hPa → 1e-4 hPa) | `"months since 1850-01-01 00:00"`, 1850-01 → 1899-12 |

## 3. Compatibility assessment vs. `run_amip.py`

- **`greenhouse_historical_plus.nc` → `--ghg-forcing external --ghg-file ...`**
  - Read by `_load_ghg_annual_file` (`external.py`): `"year as %Y.%f"` time
    units and the `(time, lat=1, lon=1)` layout; unit scales 1e-6 / 1e-9 /
    1e-12 applied in `get_ghg_at_time`.

- **`swflux_14band_cmip6_*.nc` → `--solar-source spectral_file`**
  - Flags: `--solar-spectral-var SSI_frac` (the default name
    `solar_fraction_by_gpt` is not in the file; TSI and spectral names are
    looked up case-insensitively, so the default `--solar-tsi-var tsi` finds
    `TSI`) and `--solar-spectral-band-order rrtmg_sw` (the file is in
    RRTMG-SW band order). The smoke deck passes all three explicitly.
  - Simulation days are mapped onto the file's `days since 1850-01-01` axis
    by `_simday_to_file_day` from the file's CF anchor.
  - The 14 band fractions are expanded to the SW table's g-points by
    `_expand_bands_to_gpoints` (source-weighted within each band).

- **Kinne `aeropt_kinne_sw_b14_*_rast.nc` → `--aerosol-file`**
  - `aod(time=12, lnwl, lat, lon)` is read by `get_aerosol_at_time`; the
    band axis is collapsed by `_collapse_sw_bands` when the file carries SW
    band edges (a flat mean when it has none).

- **Ozone `vmro3_input4MIPs_*` → `--ozone-forcing external --ozone-file ...`**
  - `"months since 1850-01-01"` time units are converted by
    `_to_days_float`; files with more than 12 records are interpolated
    non-cyclically on their own calendar.

- **Volcanic `bc_aeropt_cmip6_volc_*` → `--volcanic-aerosol-file`**
  - Detected by its `ext_sun` variable (`_load_volcanic_auto`) and
    integrated over `altitude` by `_load_volcanic_cmip6`.

The mismatches recorded by the original audit of this file (ozone
`months since` units, no non-cyclic ozone path, no CMIP6 volcanic loader,
case-sensitive TSI lookup) are all handled by the functions named above.

## 4. Glossary — SW/LW bands and vertical layers

### RRTMG spectral bands

These are the spectral discretization used by **RRTMG** (Rapid Radiative Transfer Model for GCMs, Iacono et al. 2008), the broadband radiation scheme that legoESM's `rrtmg` path targets. RRTMG splits the electromagnetic spectrum into a fixed set of bands; within each band the gaseous absorption is further resolved by *g-points* using the correlated-k method.

**RRTMG-SW: 14 shortwave bands** — covers the *incoming* solar spectrum.
- Range: ~0.2–12 µm (820–50 000 cm⁻¹), spanning UV → visible → near-IR.
- 14 bands, numbered 16–29 in AER's canonical numbering.
- Each band holds 8–16 g-points → **112 g-points total**. legoESM runs the RRTMGP SW tables (112 g-points reduced, 224 full); `_expand_bands_to_gpoints` (`external.py`) turns 14 per-band fractions into per-g-point weights using the table's `bnd_limits_gpt`, splitting each band's fraction over its g-points in proportion to the table's `solar_source_quiet`.
- Band edges isolate specific absorber features (e.g. O₃ Hartley/Huggins UV, H₂O windows, near-IR CO₂).

**RRTMG-LW: 16 longwave bands** — covers the *outgoing* thermal infrared spectrum.
- Range: ~3.1–1000 µm (10–3250 cm⁻¹).
- 16 bands, numbered 1–16; 140 g-points total (standard config).
- Band edges isolate major LW absorbers: H₂O rotation, CO₂ 15 µm (key band for CO₂ forcing), O₃ 9.6 µm, CH₄/N₂O bands, 8–12 µm atmospheric window.

### "Matches RRTMG-LW" / "matches RRTMG-SW"

A compatibility statement about file layout:

- `aeropt_kinne_lw_b16_coa_rast.nc` stores `aod/asy/ssa` on a `lnwl=16` axis.
- Those 16 slots are aligned **1-to-1 with RRTMG-LW's 16 bands**, in the same order and with the same wavelength edges. Band `lnwl=3` in the file *is* RRTMG-LW band 3.
- Consequence: the radiation scheme can feed `aod[t, k, :, :]` for band *k* directly into the RRTMG-LW solver — no spectral remapping or averaging needed.
- Same logic applies to SW Kinne files (`lnwl=14` ↔ RRTMG-SW 14 bands).
- The CMIP6 volcanic file uses `solar_bands=14` + `terrestrial_bands=16` — same band counts, different (but also RRTMG-compatible) naming.

### G-points (correlated-k quadrature points)

**G-points** (also written "g-points" or "gpt") are the fundamental computational unit of the **correlated-k distribution (CKD) method**, the technique RRTMG uses to replace brute-force line-by-line radiative transfer with something a GCM can afford.

**tl;dr**: g-points are *"Gauss quadrature points in sorted-absorption-coefficient space"*. One g-point = one `(k, weight)` pair that represents some fraction of a band's spectral interval, chosen so that fluxes come out right despite the spiky underlying absorption.

**In RRTMG numbers**:

| Band set | Bands | G-points | Speedup vs. LBL |
|---|---|---|---|
| RRTMG-SW | 14 | 112 | ~10 000× |
| RRTMG-LW | 16 | 140 | ~10 000× |

Per-band g-point counts vary (some bands have 2, some have 16) — that's why `bnd_limits_gpt` in the RRTMG-SW lookup table is a `(14, 2)` array giving the `[start, end]` g-point index for each band. `_expand_bands_to_gpoints` (`external.py`) uses that exact table to broadcast a per-band solar fraction to its constituent g-points.

#### The problem they solve

Gas absorption spectra are wildly jagged. Within even a "narrow" band like 15 µm CO₂, the absorption coefficient `k(ν)` oscillates over **~5 orders of magnitude** across thousands of individual spectral lines. To compute flux accurately you'd have to integrate at thousands of wavenumber points per band — ~10⁶ evaluations for the whole spectrum. That's line-by-line (LBL), fine for reference calculations, impossible for a GCM doing this every column, every radiation step.

#### The CKD trick

Within one band, the optical depth `τ(ν) = k(ν)·u` depends only on the *distribution* of `k` values, not on which wavenumber they came from (assuming pressure/temperature don't vary across the band — the key approximation).

So you:

1. Take the spiky `k(ν)` in a band.
2. **Sort it** from smallest to largest. Call the result the **cumulative distribution** `k(g)`, where `g ∈ [0, 1]` is the cumulative probability.
3. `k(g)` is a **smooth, monotonic function** — it can be integrated with a handful of Gauss quadrature points.

Each quadrature point is a **g-point**. It carries:

- a representative absorption coefficient `k_gpt` (tabulated vs. p, T, and absorber amount in the RRTMG LUT),
- a quadrature weight `w_gpt`.

The band flux is then `F_band = Σ_gpt w_gpt · F(k_gpt)`, summed over maybe 8–16 g-points instead of thousands of wavenumbers.

#### "Correlated" — what correlates?

The approximation is that the ordering of `k(ν)` values stays roughly the same across different pressures and temperatures — the strong-absorbing wavenumbers at the surface are still the strong-absorbing ones at the stratopause. That lets RRTMG use one `g(ν)` mapping per band for the whole column. When multiple gases overlap in one band, RRTMG handles the correlation via lookup tables parameterised by `η` (a mixing parameter).

#### Why `run_amip.py` cares

The CMIP6 solar file stores per-band fractions (`SSI_frac`, shape `(time, 14)`). But the radiation solver operates at g-point resolution — it wants one fraction per g-point of the SW table in use, summing to 1. Two ways to get there:

1. **Per-band input** → expand: each band's fraction is split over that band's g-points in proportion to the table's solar source. Taken when `nspec` equals the table's band count (`external.py`, `get_solar_forcing_at_time`).
2. **Per-g-point input** → use directly: file already stores `solar_fraction_by_gpt` with shape `(time, n_gpt)`.

Both end up as a per-g-point weight vector fed into the SW solver so that band-integrated fluxes are weighted by the current solar spectrum (important for solar-cycle and Maunder-Minimum-type experiments).

### "40 layers" in Kinne files

`lev=40` is a **vertical discretization of the aerosol column into 40 altitude bins**, independent of the host model's vertical grid:

- `zbot_abs` / `ztop_abs` (`(lev=40,)`, m): absolute altitudes of each layer's bottom/top above sea level. Fixed vertical grid, identical everywhere.
- `zbot` / `ztop` (`(lev=40, lat=180, lon=360)`, m above ground): same layering but referenced to local surface altitude `asl`. Over mountains, layer 1 starts higher in absolute altitude.
- `z_aer_fine_mo` / `z_aer_coarse_mo` (`(time=12, lev=40, lat, lon)`, 1/m): **vertical profile of the aerosol distribution** — fraction of column AOD per metre of height in each layer. `Σ z_aer · (ztop − zbot) = 1` over `lev` (i.e. 100% of the column).
- Usage: the radiation scheme multiplies `aod[time, band, lat, lon]` (column total) by `z_aer · Δz` to redistribute AOD onto the host model's vertical levels.

**File layout summary**: "how much AOD per band (14 SW or 16 LW) × where in the column (40 layers) × which season (12 months) × where on Earth (180 × 360)."

**Current `run_amip.py` behaviour**: `get_aerosol_at_time` returns a column `aod` per month and latitude (or per column when regridded with longitudes); the band axis is collapsed and the 40-layer vertical distribution is not used.
