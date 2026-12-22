# ICON 2026.10 AES Cariolle linear ozone

Oracle at ICON release-2026.10, `7de853356c97db40d9f57105c58e72c3bf822cb0`.
`src/atm_phy_aes/mo_lcariolle.f90` runs in the gfortran CPU library through
`oracle_wrapper.f90` (BIND(C), `-O0 -ffp-contract=off`, bounds checks).
The build extracts the release source, substitutes table dimensions, and
exports the private oracle instrumentation symbols. The wrapper calls
`lcariolle_init` with in-memory I/O stubs, including its internal
`read_fill_array`, then provides exact fixture pressures in Pa to `pvi`.
The other five routines run from the same source. The wrapper mirrors
`mo_interface_aes_car.f90:89,105-106,114,163` for units and daylight.

The port lives in
`packages/atmosphere/legoesm/atmosphere/physics/radiation/ozone_cariolle.py`.
The MPAS driver carries `o3_ifs` and selects this path with
`ifs_ozone_chem: true` and `ozone_chem_variant: icon`. The IFS arm uses its
existing implicit tendency and cold start. Radiation continues to use its
own prescribed ozone.

## Fortran pattern, guard, and JAX emission

| ID | ICON pattern | Guard | JAX emission |
|---|---|---|---|
| C1 | `lcariolle_init` reads lat, plev and a1–a8 (64–112) | Wired MPAS path uses the packaged IFS HLO table | Verify and interpolate via `load_cariolle_coefficients`, keep exact NPZ Pa levels, convert units in `icon_cariolle_coefficients` |
| C2 | `read_fill_array` fills `a(0:nlat+1,nlev,0:13)` (95–111) | Oracle table layout, with trailing coefficient axis in JAX | Concatenate wrapped months and edge latitude slices. Latitude and month indices already include 0 |
| C3 | `wp1*at1 + wp2*at2`, then latitude, then pressure (151–175, 375–455) | Full ICON interpolation in oracle. The wired path reuses the existing Gaussian latitude and IFS time weights | Weighted pairs in Fortran order; `lcariolle_init_o3` selects a3. Wired `_icon_pressure_coefficients` interpolates column-local tables on traced pressure |
| C4 | Pressure search advances on `p >= plev(ii)` and carries the cursor (205–239) | Ascending climatology pressure, begin/end clamp to a repeated index with weights 0.5 | Right insertion index and cumulative maximum. Rebase Fortran indices by subtracting one. Use a finite inactive denominator on repeated indices |
| C5 | `MAX(INT(order*(lat-rlat(1))*inv_delta+1),0)` (274–282) | Uniform interior grid and padded poles. Both orientations | Cast truncates toward zero before maximum; the array's original lower bound is zero |
| C6 | `0.5*vmr*factor` then `previous_column + previous_half + current_half` (507–527) | `ldown` selects accumulation direction | `lax.scan` in that direction with the two additions in source order |
| C7 | Explicit linear source and optional heterogeneous loss (344, 463–477) | Fixed `cosmu0 > 1e-3` from `mo_interface_aes_car.f90:114`; state cutoff `T <= 195 K` | Literal hard form at zero width. The shared ICON C1 step blends a8 over 195–195.1 K at the default |
| C8 | `q*amd/amo3`, `mair/amd*1e3`, `column*avo*1e-4`, `source*amo3/amd` | `mo_interface_aes_car.f90:105-106,163`; `mo_lcariolle.f90:344` | Same operation order with hydrostatic `mair = dp/g` using run gravity. Dry air and ozone molar masses reuse identical ecRad values. `N_A_icon` uses ICON's value (`mo_physical_constants.f90:41,53,67`) |

The HLO equation in OpenIFS `phys_ec/o3chem.F90:67–74,249–273`
and the original Cariolle module docstring give these dimensional mappings.
`r = ozone mass mixing ratio`; `Σ = overhead ozone mass per area`;
`x = ozone mole fraction`; `C = overhead ozone molecules per cm²`.
`S = avo * 1e-4 / (amo3 * 1e-3)`.

| IFS quantity | Units | ICON coefficient |
|---|---|---|
| k1, reference r | kg/kg | a3 = k1 × amd/amo3, mol/mol |
| k2, net ozone production | (kg/kg)/s | a1 = k2 × amd/amo3, (mol/mol)/s |
| k3, derivative with respect to r | s⁻¹ | a2 = k3, s⁻¹ |
| k4, reference temperature | K | a5 = k4, K |
| k5, derivative with respect to T | (kg/kg)/s/K | a4 = k5 × amd/amo3, (mol/mol)/s/K |
| k6, reference Σ | kg/m² | a7 = k6 × S, molecules/cm² |
| k7, derivative with respect to Σ | (kg/kg)/s per (kg/m²) | a6 = k7 × (amd/amo3)/S, (mol/mol)/s per (molecules/cm²) |
| HLO has no separate heterogeneous field | — | a8 = 0 on the wired path, s⁻¹ |

## Votes

| Vote | Decision | Claude | GLM | Codex |
|---|---|---|---|---|
| V1 | Reuse the loader. Port padding, initialization, pressure and latitude weights, tendency, and column | a | a | a except read_fill_array b |
| V2 | a8 = 0 in the wired path. Exercise a8 ≠ 0 with a synthetic table | a | a | a |
| V3 | Convert the shipped IFS coefficients and use ICON units in the kernel | a | a | a |
| V4 | Gaussian latitude via the loader. Interpolate pressure on traced p_full against NPZ p_std_full | a | a | a |
| V5 | Reuse IFS month weights | a | a | b |
| V6 | Hard daylight mask from the shared MPAS solar-zenith helper | a | a | a |
| V7 | C1 temperature switch, 0.1 K default and 0 K hard limit | a | a | a |
| V8 | Exact piecewise-linear pressure weights. Check gradients away from knots | a | a | a |
| V9 | ICON chemistry has no ozone floor | a | a | a |
| V10 | Select through ExperimentConfig, CLI, and the dedicated AMIP deck. Default IFS | a | a | a |
| V11 | Preserve production cold start for both variants | a | a | a |
| V12 | Compile ICON with fed tables, exercise both fixture families, and reject a mutant | a | a | b |
| V13 | Hard-limit fp64 tolerance of 0 ULP | a | a | b |
| D1 | Daylight mask: repo cos_zenith_angle from per-step day_of_year/seconds_of_day + mesh lat/lon, radiation orbit/obliquity; instantaneous even when radiation is daily-mean; raise if calendar missing | agree | agree | pick |
| D2 | Real fixture: 16 tier-2 IFS L32 columns, one pressure beyond each table end, T 194.95/195/195.05 K day+night, 600 s | agree | agree | pick |
| D3 | Synthetic fixture: deterministic table, negative a8, uniform lats + padded poles, month wrap, opposite lat orientation, ldown T/F | agree | agree | pick |
| D4 | Metrics: max abs [kg/kg/s] + per-column rel to peak hard tendency; each known difference isolated; month weights at Jan 15 00 UTC noleap | agree | agree | pick |
| D5 | Mutant: suppress a8 term; synthetic daylight cold cells reject it | agree | agree | pick |
| D6 | Authoring build accepts dirty tree with hash stamps; committed sbatch requires clean pinned HEAD + ICON SHA | agree | agree | pick |
| D7 | k1-k7 -> a1-a7 one-to-one in units; IFS HLO fit embeds heterogeneous chemistry, so a8 = 0, no fitted a8 (KNOWN DIFFERENCE) | agree | agree | pick |
| D8 | +-80 deg columns for polar day/night; exact 1e-3 threshold cell (kernel-injected cosmu0); real lats N->S, synthetic [-88,88] S->N | agree | agree | pick |
| D9 | Beyond-table pressures halfway to exterior half-level; second smooth-band column; binary-exact synthetic increments | agree | agree | pick |
| P1 | VOTED: IFS-vs-ICON mapping-gap bound 4.0e-11 kg/kg/s (measured peak 3.539e-11 rounded up to one significant digit) | A | A | A |
| P2 | VOTED: per-column mapping gaps stored as key ifs_to_icon_max_abs in tests/atmosphere/icon_cariolle_smooth_gaps.json | A | A | A |
| P3 | VOTED: attribution order at the peak: pressure interpolation, column geometry, temperature clamp, top seed, updated upper layers, implicit denominator, ozone floor | A | A | A |

## Coverage and provenance

The real fixture uses the packaged 64×32 table, 16 L32 tier-2 atmosphere
columns, and the voted conversion. The synthetic 65×91 table varies with
latitude, level, and month and supplies negative a8. Fixtures include
table pressure boundaries, both latitude grid orientations, padded poles,
wrapped December/January months, both directions of column accumulation,
and cold day/night, equality, and inside-band temperatures. Source and
returned mass tendency are independently compared to the compiled oracle.
Banked input arrays and outputs live in `banked/`, with their build and
source hashes in `banked/manifest.txt`.

UNCOVERED

- ICON netCDF, MPI broadcast, device execution, and its outer AES scheduling and radiative feedback.
- Native ICON production coefficients and their heterogeneous loss magnitude. The synthetic amplitude only exercises the implementation.
- Native ICON initialization in the MPAS driver. The standalone a3 initialization is oracle-tested.
- The native calendar and uniform latitude grid in the wired path. The comparison isolates the fixture-scale effect of the two substitutions.
- Hard-path oracle claims for fp32, hardware using FMA, invalid table coordinates, and model halos outside the supplied columns.

## Known differences and measurements

- **a8 absent in the repo data.** OpenIFS HLO embeds heterogeneous chemistry
  in its seven coefficients (o3chem.F90:262–267). Setting the separate ICON
  a8 to zero removes at most 3.933955864680e-10 kg/kg/s in absolute
  tendency on the synthetic fixture (1.424366876704 times the peak absolute
  reference tendency in the most affected column). On the real table a8 is
  identically zero.
- **Month weights.** The IFS weights are day-based with each monthly field
  centered on day 15. ICON uses the actual midpoint times of calendar
  months (`src/shared/mo_bcs_time_interpolation.f90:57–120`).
  On January 15 at 00 UTC in a noleap year, ICON weights December by
  0.04838709677419 and IFS weights December by zero. Changing the weights
  alone changes the real-fixture tendency by at most 3.315523495121e-13
  kg/kg/s, or 0.03575521898422 on the column-relative metric.
- **Latitude.** The wired load interpolates on the actual Gaussian latitudes
  with NumPy. Passing the same Gaussian table through ICON's uniform-grid
  formula changes the real-fixture tendency by up to 2.337140633368e-13
  kg/kg/s, or 0.003605610858882 column-relative.
- **ICON vs IFS tendencies.** The wired variants differ by up to
  3.539039682034e-11 kg/kg/s at 600 s on the real fixture
  (1.105048138703 column-relative with the IFS tendency as reference).
  The comparison includes the explicit midpoint column from the input
  tracer versus the IFS implicit top-down update and the IFS safety
  clamp, ozone floor, top seed, and runtime pressure treatment.
  The column-relative peak (1.105048) is at 759.482 Pa in the second column (`real_cell17416`, 69.333° S). ICON gives +3.364284e-12 and IFS −3.202611e-11 kg/kg/s. Moving from ICON to IFS, the ±15 K clamp raises the temperature used by chemistry from 194.95 K to 236.287 K and shifts the tendency by −3.427450e-11 kg/kg/s. The top seed adds −1.250847e-12, the updated overlying layers −4.817108e-16, and the implicit denominator (1.004229) +1.354281e-13. Removing coefficient pressure interpolation adds +7.614648e-19, and the local column geometry and ozone floor each contribute zero at this level.
- **C1 switch.** The default smooth form extends a fraction of a8 loss
  into the 0.1 K warm-side band. The real-table gap is zero in all 16
  columns. The synthetic gap is nonzero in two of 16 columns, with a peak
  absolute gap of 3.211765202455e-10 kg/kg/s and peak column-relative gap
  of 1.231155172809. The relative metric is the maximum absolute
  difference in a column divided by the peak absolute hard tendency in
  that column. All 32 values are stored in
  `tests/atmosphere/icon_cariolle_smooth_gaps.json` and checked at 1e-6
  relative and 1e-12 absolute tolerance. The hard limit is
  `temperature_width_K=0`. No positivity floor enters ICON chemistry.

## Direct build and comparison

Job 11870568, node g008, base `67dcd4e717`. JAX and jaxlib 0.9.1 in fp64,
`--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp`.
Run `WT=$PWD bash scripts/cluster/icon_physics/build_run_cariolle_oracle.sbatch`
on a compute node. Outputs and the manifest land in the build directory.

```text
RESULT banked real: (64, 32) table, 16 columns, 14 oracle arrays
RESULT banked synthetic: (65, 91) table, 16 columns, 14 oracle arrays
RESULT real: 12/12 arrays bitwise (0 ULP); mismatches: none
RESULT real smooth gap: max abs 0.000000000000e+00 kg/kg/s, max column-relative 0.000000000000e+00, 0 nonzero columns
RESULT Gaussian latitude vs ICON uniform formula (real): max abs 2.337140633368e-13 kg/kg/s, max column-relative 3.605610858882e-03
RESULT explicit ICON vs implicit IFS at dt=600 s (real): max abs 3.539039682034e-11 kg/kg/s, max column-relative 1.105048138703e+00
RESULT January 15 00 UTC month weights: ICON December 4.838709677419e-02, IFS December 0
RESULT IFS month weights vs ICON month weights (real): max abs 3.315523495121e-13 kg/kg/s, max column-relative 3.575521898422e-02
RESULT synthetic: 12/12 arrays bitwise (0 ULP); mismatches: none
RESULT synthetic smooth gap: max abs 3.211765202455e-10 kg/kg/s, max column-relative 1.231155172809e+00, 2 nonzero columns
RESULT a8 removed (synthetic): max abs 3.933955864680e-10 kg/kg/s, max column-relative 1.424366876704e+00
RESULT hard port: 24/24 arrays bitwise
RESULT synthetic: 10/12 arrays bitwise (0 ULP); mismatches: source, tendency
RESULT mutant a8: 22/24 arrays bitwise
RESULT mutant a8: rejected (exit 4)
```

The two extra banked arrays per fixture are the oracle-prepared latitude
geometry and its spacing, fed back as inputs to the ported interpolation.
Pressure indices are compared after the documented Fortran-to-JAX rebase.

## lcariolle_init geometry (stream small-rem, 2026-12-21)

Vote Q10 (Claude a / GLM a / codex a, `/burg-archive/glab/users/pg2328/_codex_icon_review/small-rem/vote1.txt`): port the arithmetic of `lcariolle_init` (mo_lcariolle.f90:64–91: pole pads by orientation, `(acos(-1)/180)*rlat`, `delta_lat = ABS(rlat(1)-rlat(2))`, `l_lat_sn`) as `lcariolle_init_geometry`, compared bitwise with the banked oracle `out_geometry` / `out_delta_lat`. Mutants: `np.deg2rad` and swapped pole pads. The netCDF read and the `plev*100` hPa→Pa step are I/O (the wrapper supplies Pa directly) and are not ported.

Evidence: `test_icon_cariolle_geometry_bitwise` (both orientations) and the harness now feeding the port geometry downstream (28/28 arrays bitwise); both mutants fail; `test_icon_cariolle_oracle.py` passes on head `73ce12141a` (pinned pytest job 11902926). `np.deg2rad` was bitwise-identical to `acos(-1)/180` on both banks, so it was replaced as the mutant (vote Q14 a/a/a). Review: Claude SHIP, GLM SHIP.
