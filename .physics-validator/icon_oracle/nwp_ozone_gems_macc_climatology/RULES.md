# ICON NWP ozone for radiation (GEMS/MACC climatology, o3_pl2ml, o3_timeint) - ForTress rules (CLAUDE.md RULE 6)

Reference: ICON release-2026.10 at `7de853356c97db40d9f57105c58e72c3bf822cb0`, files
`src/atm_phy_schemes/mo_o3_util.f90` (1809 lines), `mo_o3_gems_data.f90`, `mo_o3_macc_data.f90`.
State of this file: stages A to C are done (compiled oracle and fixtures; JAX port
`packages/atmosphere/legoesm/atmosphere/physics/radiation/ozone_icon_nwp.py`, hard form bitwise equal to ICON;
smooth differentiable default with recorded gaps and gradient tests), stage D (final review, pull
request) and stage R (repair after the first independent audit) are recorded at the end of the review
record. Read `## HANDOFF` at the end first.

What the scheme does: it gives radiation the ozone mass mixing ratio [kg/kg] on model levels.
`calc_o3_gems` takes monthly zonal-mean ozone tables (GEMS and MACC, 64 latitudes x 91 pressure
levels x 12 months), interpolates in time and latitude, redistributes the ozone column onto the model
layers as a pressure integral, adds DWD's stratospheric tuning and shifts ozone to follow the
diagnosed thermal tropopause. `o3_timeint` and `o3_pl2ml` do the same job for an ozone climatology
read from a file on pressure levels (two-month blend, then a remap that rescales the model column
to the climatology's column integral; the two integrals do not end at the same level, see U6).

## Scope: one row per routine (votes V2, V12; details in `docs/icon_port/schemes/nwp_ozone_gems_macc_climatology.json`)

| routine (mo_o3_util.f90) | line | decision |
|---|---|---|
| `o3_interface` | 72 | not applicable - host dispatch on `irad_o3` and scheduling of the file read; its kernels are the three rows marked "port" |
| `o3_timeint` | 258 | ported: `o3_timeint` |
| `o3_pl2ml` | 294 | ported: `o3_pl2ml` |
| `o3_zl2ml` | 523 | not applicable - no caller in ICON 2026.10 (`mo_nwp_phy_init.f90:63,1205`, USE and CALL commented out) |
| `calc_o3_clim` | 576 | not applicable - deprecated GME T5 climatology (vote V36, O1) |
| `o3_par_t5` | 756 | same (called only by `calc_o3_clim`) |
| `legtri_vec` | 974 | same (called only by `calc_o3_clim`) |
| `calc_o3_gems` | 1097 | ported: `calc_o3_gems` with the host-side `climatology_ozone_table`, `climatology_ozone_columns` |

The two data modules contain no routine. Their tables are packaged (O3). Two pieces of ICON that
`calc_o3_gems` and `o3_timeint` need live outside the scheme's three files and are run by the oracle
as well: the ozone tuning set-up of `configure_atm_phy_nwp`
(`src/configure_model/mo_atm_phy_nwp_config.f90:588-699`) and the time weights
(`src/shared/mo_bcs_time_interpolation.f90:44`). Both are ported in the same module (vote V16):
`ozone_tuning_setup` and `time_interpolation_weights`.

Search before building (RULE 4), run in the edit tree on 2026-12-23:
`grep -rIl -i -E 'rghg7|o3_gems|o3_macc|o3_pl2ml|calc_o3|o3_timeint|gems.*ozone|ozone.*gems|su_ghgclim|icpl_o3|itune_o3|fac_ozone|shapefunc_ozone' packages src/legoesm .physics-validator tests scripts docs`
returned nothing: no table, no routine and no oracle of this lineage exists in the repository. Same
process, other lineage: `radiation/ozone_cariolle.py` (its `cariolle_month_weights` puts the months
on day 15 of a no-leap calendar, which is not ICON's rule - see T13), `ozone_mls.py`, `ozone_ml.py`.
For the fixture generator: `tiedtke_bechtold/fixtures.py::level_indices` computes k850 by the same
ICON rule but does not return it and belongs to another oracle, so the six-line rule is written again
in `fixtures.py::k850`.

Second search, for the port (2026-12-24): `grep -rn -E 'def .*tropopause|WMO'` and
`grep -rn -i -E 'def .*(seq_sum|sequential|running_sum|cumsum)'` in `packages`. Used from the repository:
`step_rel`, `min_rel`, `positive_part_rel`, `validate_smoothing_width` (`core/smooth.py`), `fmin_gf10`,
`fmax_gf10` (`microphysics/icon_switches.py`), and ICON's constants `R_d_icon`, `g_icon`, `M_air_ecrad`,
`M_gas_ecrad["o3"]` (28.970 and 47.9982 g/mol, the values of `amd` and `amo3`); no constant was added.
Looked at and not used: `forcing/surface_utils.py::wmo_tropopause_pressure` (another tropopause rule: `<=`,
logarithmic layer depths, search to 50 hPa, no sharpness; it cannot return ICON's level) and the private
copies of a sequential sum in `mynnedmf_wrf.py`, `sbm.py` and `fv3_nh_core.py` (private symbols are not
imported across modules; the port has its own, `_running_sum`).

## Oracle

- **O1 whole files.** `mo_o3_util.f90`, `mo_o3_gems_data.f90`, `mo_o3_macc_data.f90` are compiled
  unmodified, with the real `mo_kind`, `mo_physical_constants`, `mo_impl_constants(_grf)`,
  `mo_bcs_time_interpolation`, iconmath `mo_math_constants` / `mo_math_types`, fortran-support
  `mo_iconlib_kind` and the mtime library (C and Fortran) at the commits ICON pins as submodules
  (mtime `9e4c2bf28a`, iconmath `a66ba16b44`, fortran-support `f15d8eb5e6`; clones under
  `/burg-archive/glab/users/pg2328/_icon2_build/nwp_ozone_gems_macc_climatology/ext/`).
  `stubs.f90` stands in for the 16 framework modules `mo_o3_util` USEs: storage, switches and
  loop bounds only (one block, `nproma = ncol`), no arithmetic.
- **O2 wrapper.** `oracle_wrapper.f90` has BIND(C) entry points that fill ICON's types from plain
  arrays and call the public ICON routines `calc_o3_gems`, `o3_timeint`, `o3_pl2ml` and
  `calculate_time_interpolation_weights`. No arithmetic is typed in it.
- **O3 tables.** `extract_tables.py` parses the Fortran literals of `rghg7`, `rghg7_macc` and of
  the `zrefp`, `zmday`, `zytime` PARAMETER arrays local to `calc_o3_gems` with Python `float`
  and writes `packages/atmosphere/legoesm/atmosphere/physics/radiation/data/icon_o3_gems_macc.npz`
  (float64, 1,046,494 bytes) with a `.json` sidecar (ICON commit, source sha256, per-array sha256,
  licence Apache-2.0 of the ECMWF-derived files). The oracle job compares all 139,891 values bitwise
  with the compiled code (the tables as module variables, the three local arrays through a
  wrapper routine that INCLUDEs the declaration span `mo_o3_util.f90:1112-1148`), and the committed
  file with a fresh extraction.
- **O4 tuning set-up.** The wrapper INCLUDEs `mo_atm_phy_nwp_config.f90:588-699` byte for byte
  (sha256 in `banked/manifest.txt`), with local variables of ICON's names. It yields `fac_ozone`,
  `shapefunc_ozone`, `ozone_maxinc` and the `itune_o3` that ICON resets to 0 unless `irad_o3` is
  7, 79 or 97. Every `calc_o3_gems` case is fed these outputs, computed from the family's own
  reference heights and latitudes, so no `irad_o3` x `itune_o3` combination and no tuning field
  that ICON cannot produce is banked.
- **O5 abort.** The stub of `finish` counts the call and returns. A case with a count above 0 banks
  the count, its inputs and the outputs of the tuning set-up (which ran before the abort); its
  ozone is stored as NaN: what ICON computes after an abort is not defined.
- **O6 builds** (gfortran 10.2.0, `scripts/cluster/icon_physics/build_run_o3_gems_oracle.sbatch`):
  `oracle` = `-O0 -ffp-contract=off` (source of the bank); `r8` = oracle + `-fdefault-real-8`;
  `guard` = oracle + `-finit-real=snan -finit-integer=-9999999 -fcheck=bounds`; `cov` = oracle +
  `--coverage`. mtime is built once with the plain flags and linked into all four (vote V13).

## Translation rules (pattern, guard, emission)

Audit record of every rule: section "Audit records" below. "Static" means the value does not depend
on traced model state (table grid, date, options, latitude, reference heights).

| ID | ICON pattern (mo_o3_util.f90 unless noted) | Guard | JAX emission |
|---|---|---|---|
| T1 | Month selection :1234-1270: `IDY = day-1`; February uses `IF(IDY == 28) IDY=IDY-1` and the literal `1452.8571`; `MOD(ZXTIME, 525960)`; three branches give `im1, im2, ztimi`; knots with `<=` | date is host input, never traced | plain Python/NumPy float64 in ICON's operation order before tracing |
| T2 | Climatology half levels :1273-1285: `ZPRESH(0)=0`, `ZPRESH(91)=110000`, else `(zrefp(k)+zrefp(k+1))*0.5` | static | constant array |
| T3 | Latitudes :1290-1295: `zlatint = 180/64`; `zlat(jl) = (-90+0.5*zlatint+(jl-1)*zlatint)*deg2rad`, jl = 0..65 | static; the array keeps lower bound 0 | constant array of 66 values, index not rebased |
| T4 | Table preparation :1300-1510 per `irad_o3` arm (7 and 10: GEMS; 9: MACC; 79, 97: blend with the masks `wfac_lat`, `wfac_p`, `wfac_tr`, `wfac_p_tr`, `wfac_p_tr2`, `wfac_p_mst`, `tuneo3_1`, `tuneo3_2`, `wfac_p_ant`, the `MERGE(.., 0, im1==11)` and `im>=1 .AND. im<=5` terms, `trfac`), then `* (ZPRESH(JK)-ZPRESH(JK-1))`; pad rows 0 and 65 copy rows 1 and 64 | static; `irad_o3` in {7, 9, 79, 97, 10} - any other value leaves `zozn` unassigned in ICON | NumPy on constants with the same operation order (`amo3/amd * trfac * (..)` left to right; `wfac_lat**2` as `x*x`); Python `if` on options and months; `ValueError` on another `irad_o3` |
| T5 | Latitude interpolation :1538-1547: `zjl = 1+(rad2deg*lat+90-.5*zlatint)/zlatint`; `INT(zjl)` (truncation; `zjl >= 0.5` for lat >= -90 deg); `a + (b-a)/(zlat(i)-zlat(i+1))*(zlat(i)-lat)` | latitude is a grid property, not traced | index pick exact; weight linear in lat |
| T6 | Column accumulation :1560-1570: `zozovi(k) = zozovi(k-1) + zo3(k)`, top to bottom | - | sequential left-to-right sum (not a tree or pairwise reduction) |
| T7 | Redistribution :1587-1631: for each model interface find `jkk` with `RCLPR(jkk) <= p < RCLPR(jkk+1)`; `zint`; for `3 <= jkk <= 88` the spline-like form with `z1`, `z2`, `zgrad` and `zint**2`, else linear | `0 <= p < 110000 Pa`, see U1; the level pick depends on TRACED pressure | hard form = exact pick; `zint**2` as `zint*zint`; stage C decides the smooth form (the function is continuous at the knots) |
| T8 | `o3 = (zviozo(jk)-zviozo(jk-1))/dpres_mc` :1641 | - | same |
| T9 | Tuning :1645-1650: `zadd = MIN(ozone_maxinc, o3*fac_ozone(jk)*MERGE(shapefunc, 1, fac_ozone(jk) > 0))` under `itune_o3 >= 1` | `MERGE` condition static; the `MIN` caps a TRACED value | gfortran 10.2 operand order `fmin_gf10(maxinc, x)`; stage C smooths the cap |
| T10 | Tropopause coupling :1662-1796 (`icpl_o3_tp` 1 or 2): layer thickness and lapse rate :1667-1669; WMO search with the -2 K/km threshold and the 2 km check :1685-1711; sharpness weight :1706-1708; 100 hPa level and `wfac2` :1715-1725; copy `o3_clim` :1733-1735; blend with weight `wfac` :1736-1789. Variant 1: a level above the tropopause takes the 100 hPa value (`o3_clim(k100)`, `o3_clim(k100-1)` weighted with `wfac2`) while its pressure is below 22500 Pa, otherwise `o3_clim(jk1)` of the level `jk1` found by `p(jk)-p(jk1-1) >= o3_shift > p(jk)-p(jk1)`, `o3_shift = 12500 Pa`. Variant 2: one source level `jkk` is found the same way from the tropopause level (or `k100`), and only levels within 12500 Pa above the tropopause take `o3_clim(jkk)`, `o3_clim(jkk-1)` weighted with `wfac2`. In both, levels below the tropopause take `o3_clim(k375)` | latitude threshold 25 deg static; everything else switches on TRACED temperature and pressure | hard form first; `SUM(deltaz(jc,jk1:jk-1))` is recomputed for every `jk1` as an ascending sum from `jk1` (not a running sum); `MIN/MAX` operand order per site (:1707-1708); stage C smooths |
| T11 | `o3_pl2ml` :294-521: constant value above the first / below the last climatology level; linear interpolation `(zdp1*o(jkk-1)+zdp2*o(jkk))/(zdp1+zdp2)`; climatology integral down to `pph(:,klev)` (the interface ABOVE the lowest layer, :473, :487), model integral down to `pph(:,klev+1)` :498-503; `zozonem/zozintm*zozintc` | level picks on TRACED pressure | hard form exact, sequential sums; stage C |
| T12 | `o3_timeint` :287-288: `w1*ext(:,:,m1+1) + w2*ext(:,:,m2+1)` with months 0..13 stored at 1..14 | static weights | same, index rebased |
| T13 | Time weights, `mo_bcs_time_interpolation.f90:44-122`: seconds since the start of the month incl. `ms/1000`; first half (`<=` the middle) `w1 = (mid - s)/(mid + mid_prev)`, `w2 = 1-w1`, months `m-1, m`; second half `w2 = (s - mid)/(mid + mid_next)`, `w1 = 1-w2`, months `m, m+1`; month lengths from the calendar | static; outside the scheme's files (O3 below) | Python before tracing |
| T14 | Tuning set-up, `mo_atm_phy_nwp_config.f90:588-699`: constants per `irad_o3`/`itune_o3`; `fac_ozone` from the reference mid-level height with `sin(..)**2`, `cos(..)**2` and strict inequalities; `shapefunc_ozone` with `COS(lat*90/tune_lat)**2` or `1 - 1*(COS(..))**0.25` | static; outside the scheme's files (O2 below) | NumPy before tracing; `**2` as `x*x`, `**0.25_wp` through `pow` (glibc hooks for the bitwise comparison) |

`calc_o3_gems`, `o3_pl2ml` and `o3_timeint` contain no `exp`, `log`, `sqrt` or non-integer power:
their bitwise comparison needs IEEE add, multiply and divide only.

Traps recorded for stage B (RULE 6 list):

Repeated here so that the decision stands next to the trap: U1 -> NaN in the layers that touch such an
interface (V18); U2 -> `dtdz(nlev) = dtdz(nlev-1)` (V20); U3 -> NaN in exactly the columns ICON aborts in
(V19, V38); U4 -> `ValueError` (V24).

- **U1, measured.** An interface pressure above 110000 Pa sets `l_found` but leaves `zviozo`
  unassigned (:1613-1615); a pressure of exactly 110000 Pa matches neither branch (:1597-1598,
  :1613). `:1641` then reads the unassigned value. Job 11922872, probe: for a 1120 hPa surface
  the plain build returns -6.49e-05 kg/kg and four zeros in the 5 affected layers, for a surface
  of exactly 1100 hPa -5.82e-04 kg/kg in the one affected layer (negative ozone); the guard
  build returns NaN in these 6 layers. ICON's result there is undefined.
- **U2.** `deltaz` and `dtdz` are assigned for levels 1..nlev-1 (:1665-1671). The unassigned
  `dtdz(nlev)` is read at :1689 when the search tests `jk = nlev`, and at :1706 (`dtdz(jc,jk+1)`)
  when a candidate at `jk = nlev-1` survives the 2 km check. The search starts at k850, so both
  need k850 >= nlev-1 (the third-lowest full level at least 1457 m above ground) and a full-level
  pressure below 375 hPa there: a very coarse grid over very high ground.
- **U3.** A model top below the 100 hPa level with a tropopause found gives `k100 = -1` and
  `finish('100 hPa level not found!')` (:1729-1730, :1796). A JAX kernel cannot abort inside
  `jit`. Banked as `gems_low_top` (count 1).
- **U4.** `irad_o3` outside {7, 9, 79, 97, 10} leaves `zozn` unassigned (no `CASE DEFAULT`, :1300-1504).
- **U5.** 29 February is treated as 28 February; the February day length is the literal 1452.8571.
- **U6.** The climatology integral of `o3_pl2ml` stops at `pph(:,klev)`, the model integral at
  `pph(:,klev+1)`: the remap is not exactly column-conserving. Port it as it is.
- **U7.** `MIN/MAX` on traced values: `:1646` (`ozone_maxinc` first), `:1707-1708` (`1` first, `0`
  first). On constants: `:1472-1481`. No fixture INPUT carries NaN or a signed zero, so the
  gfortran 10.2 operand-order rule is not exercised by this bank. (The only NaN in the bank is the
  placeholder stored as ozone of the cases ICON aborts in, O5.)

## Audit records of the port (stage B)

Decisive run: job 11933777 (`port/compare_port.py`, x64, `--xla_cpu_max_isa=SSE4_2
--xla_disable_hlo_passes=algsimp`, glibc sin/cos/pow in the static set-up): every compared array of
the eight fixture files (343) is equal to the compiled ICON output bit for bit, and the ozone of the two
cases ICON aborts in is what ICON's search says (below). "Mutant" names the planted
one-site fault of `compare_port.py --mutants` that breaks the rule and is rejected in the same job.

| Rule | Source span | Port | Evidence | Assumptions and known failure conditions |
|---|---|---|---|---|
| T1 | mo_o3_util.f90:1234-1270 | `gems_month_interpolation` | 12 dates in the four `gems_*` files with a date axis; mutant `month_29_february` | host integers; a month outside 1..12, a day below 1 (V42), an hour outside 0..23 or a minute outside 0..59 (V63) raises ValueError, a fractional part TypeError (V52); days past the end of the month are not checked |
| T2, T3 | :1273-1295 | `load_icon_ozone_tables()["zpresh"]`, `_CLIM_LAT_RAD` | `gems_table_grid` | - |
| T4 | :1300-1513 | `climatology_ozone_table` | `gems_table_grid` (17 option/date cases x 66 latitudes x 90 levels); mutant `table_antarctic_fall` | ICON's `wfac_p_ant` falls from 1 to 0.5 at 4500 Pa because its last ramp divides by 1000; ported as it is |
| T5 | :1538-1547 | `climatology_ozone_columns` | both poles and 64 rows in `gems_table_grid`, 50 latitudes in `gems_columns` | a latitude beyond +-90 deg by more than half a row raises an IndexError in the north and is not checked in the south |
| T6-T8 | :1560-1641 | `ozone_above_interfaces`, first lines of `calc_o3_gems` | all `gems_*` files; mutant `spline_grouping` (one regrouped subtraction, a rounding-size fault) | interface pressure below 110000 Pa, increasing downward |
| T9 | :1645-1650 | `calc_o3_gems` | `gems_columns` with `itune_o3` 1..4; mutant `increment_cap` | the `itune_o3 >= 1` test is dropped: ICON's set-up returns `fac_ozone = 0` for `itune_o3 = 0`, which adds exactly 0 (cases `*_0_*`) |
| T10 | :1662-1796 | `_tropopause_coupling` | `gems_columns`, `gems_near_top`, `gems_bands` in both variants, `gems_low_top`; mutants `wmo_depth`, `sharpness_level`, `variant_2_weight`, `source_level` | pressure increasing strictly downward and at least 3 levels: the loops with EXIT are masks. The 2 km sums are added from the upper level downward, as `SUM` does |
| T11 | :294-521 | `o3_pl2ml` | `pl2ml`; mutant `pl2ml_column_end` | at least 2 climatology levels, increasing; `jcs`, `jce`, `opt_o3_initval` not ported (V22) |
| T12 | :287-288 | `o3_timeint` | `timeint`, 34 dates | - |
| T13 | mo_bcs_time_interpolation.f90:44-122 | `time_interpolation_weights` | `timeint`, three calendars; mutant `month_middle` | the caller names the calendar (V41), an unknown name raises (V43); dates checked as in T1, seconds and milliseconds not. Measured with ICON's mtime, Gregorian and 360-day calendar (job 11937675): it refuses the dates the port refuses (and a second 60 and a millisecond 1000), and accepts 31 April and 30 February, for which the port returns ICON's weights. ICON's month labels 1..12 and years are not returned (`o3_timeint` does not read them) and not compared |
| T14 | mo_atm_phy_nwp_config.f90:588-699 | `ozone_tuning_setup` | `tune_setup` and the set-up outputs of every `gems_*` case; mutant `setup_top_edge` | bitwise with glibc's `sin`, `cos`, `pow`; NumPy's differ by at most 1.1e-16 in `shapefunc_ozone` (job 11932097) |

- Without the exact XLA flags and without glibc's functions, still in float64, the port differs from ICON by round-off only: ozone by at most
  2.1e-19 kg/kg, on fields whose maxima lie between 3.1e-6 and 3.4e-5 kg/kg (second part of job 11937747).
- In the two cases ICON aborts in there is no ICON ozone; they are counted apart from the 343 arrays. ICON's
  search, written out loop by loop in `compare_port.py::icon_search`, says what is expected: the port
  returns NaN in exactly the columns with a tropopause and no 100 hPa level (4 of 8) and the banked
  uncoupled ozone in the columns without a tropopause; two columns have both, have no reference and are
  not compared there.
- Beyond the bank, `port/random_columns.py` (job 11933477, same flags) compares the port with the compiled
  library of the oracle job on seeded random columns of 50 levels, with levels crowded within 1.5 % of 100, 225
  and 375 hPa, pairs of levels 125 hPa apart and one lapse rate in six within 2 % of -2 K/km: 5 option sets x 400
  columns, `400/400 columns bitwise` each (the coupling acts in 187 to 204 of the 400). Then 400 columns whose
  second level lies below the 100 hPa surface, handed to ICON one at a time: ICON aborts in 231; the port is
  NaN in those and bitwise equal in the others, for both variants, at the hard limit and at the default widths.
  The generator's `k850` is an approximation of ICON's rule, the same number for both (V64).
- The two set-up cases with `irad_o3` 0 and 5 have no table climatology; the port refuses them (V24).

## Smooth default (stage C, CLAUDE.md RULE 5)

`IconOzoneConfig` holds three widths, all 0.01 and relative to the threshold; 0 (dict
`ICON_NWP_OZONE_HARD_LIMIT`) is the hard form above, same code path. Every comparison is a one-sided C1
step (`core/smooth.py::step_rel`): 0 on the hard form's false side and at the tie, rising to 1 over
1 % of the threshold. The tropopause is a weight per level,
`w(k) = c(k) * prod over the levels below of (1 - c(j))`, with `c` the product of its steps, and the
column is the `w`-weighted mean of the coupled profiles and the unchanged one. So the smooth coupling
is a convex combination of the column's own ozone values: it creates no new extremum and no negative
ozone (`test_smooth_coupling_is_a_convex_combination`, `test_smooth_coupling_of_random_columns`; the
uncoupled ozone itself is positive for every table, `test_ozone_is_positive_for_every_table`). It does not
conserve the ozone column, and neither does ICON's.

Gap = max over levels |smooth - hard| / max over levels |hard| of the column, every switch of the field
at its default, job 11933776; `gems_bands` has one column per switch with its argument at mid-band.

| Switch | ICON | smooth form | width field | gap in its band column (variant 1, 2) |
|---|---|---|---|---|
| increment cap | :1646 `MIN(ozone_maxinc, x)` | `min_rel` | limiter | 2.2e-4, coupling off (`gems_columns/d05_79_2_0` column 4) |
| tropopause below 375 hPa | :1688 `pres < 37500` | step | comparison | 2.3e-2, 3.1e-3 |
| tropopause above 100 hPa | :1688 `pres > 10000` | step | comparison | 1.2e-2, 1.2e-2 |
| lapse rate at the level | :1689 `dtdz(jk) < -2.e-3` | step | comparison | 2.9e-2, 2.9e-2 |
| lapse rate above | :1689 `dtdz(jk-1) > -2.e-3` | step | comparison | 2.9e-2, 2.9e-2 |
| WMO depth | :1694 `dzsum > 2.e3` EXIT | step | comparison | 4.3e-2, 4.3e-2 |
| WMO mean lapse rate | :1696 `dtdzavg < -2.e-3` | step | comparison | 2.5e-2, 2.5e-2 |
| sharpness start | :1708 `MAX(0, tpshp-2.5e-3)` | `positive_part_rel` | positive part | 4.2e-5, 3.0e-5 |
| sharpness end | :1708 `MIN(1, 200*(..))` | `min_rel` | limiter | 1.5e-4, 1.5e-4 |
| level of 375 hPa and end of the changed range | :1686 | difference of steps | comparison | 1.8e-4, 1.8e-4 |
| level of 100 hPa: start of the range, weight `wfac2` of variant 2 (V32) | :1718 | difference of steps | comparison | 5.2e-4, 7.9e-3 |
| model top: the search for the 100 hPa level fails when the second level is below 100 hPa (V38, V40) | :1717-1730 | the whole coupling fades out with a step while the second level goes from 99 to 100 hPa | comparison | 2.1e-1, 2.1e-1 |
| bound of the weight `wfac2`, needed by the smooth form only (V39) | none: the weight is at most 1 at :1719-1720 | `min_rel(1, .)` | limiter | 0, 1.3e-5 |
| 100 hPa value or shifted level | :1742, :1766 `pres < 22500` | step | comparison | 4.9e-3, 1.3e-3; 0, 9.0e-3 when it is the tropopause |
| source level 125 hPa higher up | :1749-1750, :1772-1773 | difference of steps | comparison | 2.5e-3, 0; 3.4e-4, 2.6e-3 from the tropopause |
| depth of the changed layer, variant 2 | :1782 `<= o3_shift` | 1 - step | comparison | -, 9.3e-4 |

Largest recorded gap per field (`gems_columns`, `gems_near_top`, `gems_bands`; the other two files have none, V60):
comparison 2.1e-1 (band column `top_level_100`) and 4.3e-2
without that very low model top (band column `wmo_depth`), limiter
3.3e-4 (`gems_columns/d10_79_2_1` column 37), positive part 4.2e-5 (band column `sharpness_start`). Of the
50 + 6 ordinary columns, 15 fall into a comparison band by chance in some case, with a gap of at most 7.8e-3,
31 into a limiter band and none into the positive-part band; with every field at its default 37 change, by at
most 7.8e-3. In the 2000 random columns above, which have many levels and lapse
rates inside the bands at once, the largest change is 2.1e-1 of the column maximum (variant 1; 1.3e-1 in
variant 2, job 11933477). Invariants: none of the scheme's own is broken (ICON conserves no
column here; positivity holds).

Kept exact, with the reason:

- `ABS(lat) > 25 deg` and its ramp, `k850`, `fac_ozone > 0`, everything on the host side: no model state.
- The level picks inside continuous piecewise interpolation: the climatology interval of an
  interface (:1597-1611), the 100 hPa value of the source (:1718-1720 with the original pair of
  levels), all of `o3_pl2ml`. The value is continuous there, only its slope jumps; the gradient is the
  exact one-sided slope (vote V28, two to one; codex wanted these kinks smoothed as well). Tested
  between knots against finite differences and at a knot against the one-sided difference.
- The NaN rules U1 and U3. In a column whose second level has a pressure above 100 hPa the port does
  what ICON does, at any width: NaN if ICON's own (hard) search finds a tropopause, the uncoupled ozone if
  not (V38). The smooth coupling has faded out by then (V40), so finite ozone does not jump there.

## Fixtures (votes V8-V11, V31, V39; `fixtures.py`, all synthetic and deterministic, no random numbers)

Banked under `banked/`, written by jobs 11922663, 11922787 (table grid) and 11922871 (near top) and
reproduced bitwise by job 11922872. Oracle
outputs are the arrays `out_*` with the case as leading axis; inputs carry their own names.

| file | what | cases x columns x levels | bytes |
|---|---|---|---|
| `gems_table_grid.npz` | `calc_o3_gems` on the climatology's own grid (64 table latitudes + both poles, interfaces on the climatology half levels 0..90), reference heights above every tuning band so that ICON's set-up returns `fac_ozone = 0`, tropopause coupling off: isolates month selection, table preparation, latitude interpolation | 17 x 66 x 90 | 745,822 |
| `gems_columns.npz` | `calc_o3_gems` on 50 hydrostatic columns (top 75 km, heights `75000*(k/90)**2`, 10 tropopause shapes, surface pressure 420..1085 hPa, latitudes on and next to 0, 20, 25, 30, 45, 60, 90 deg): 11 dates, `irad_o3` 7/9/79/97/10, `itune_o3` 0..4, `icpl_o3_tp` 0/1/2, one `l_scm_mode` case | 31 x 50 x 90 | 1,137,586 |
| `gems_near_top.npz` | model top 14 km above 3 km high ground: the 2 km WMO check runs out of levels (level 2, where it stops, is less than 2 km above the tropopause level); a column without tropopause; one case on 30 February of mtime's 360-day calendar (`case_calendar` = 3) | 4 x 6 x 40 | 16,192 |
| `gems_bands.npz` | one column per switch of the coupling at 50 deg N, its argument in the middle of the port's default smoothing band (pressures scaled as a whole, or one temperature / one full-level pressure set); both coupling variants | 2 x 17 x 90 | 45,251 |
| `gems_low_top.npz` | model top below 100 hPa: `finish` count 0 without coupling, 1 with `icpl_o3_tp` 1 and 2 | 3 x 8 x 40 | 16,532 |
| `tune_setup.npz` | the tuning set-up alone, mid-level heights on every multiple of 500 m, latitudes on and one ulp beside 30 and 45 deg | 14 x 49 latitudes x 72 levels | 3,022 |
| `pl2ml.npz` | `o3_pl2ml`: the 50 columns against a 40-level and a short 25-level climatology grid, model levels exactly on climatology levels, one case with `opt_o3_initval` and `jcs = 2, jce = ncol-1` | 3 x 50 x 90 | 185,568 |
| `timeint.npz` | `o3_timeint` and ICON's time weights for 34 dates over the proleptic Gregorian, 365-day and 360-day calendars | 34 dates x 5 columns x 40 levels | 73,217 |

Total banked: 2,223,190 bytes of fixtures plus the 1,046,494-byte table file. The 11 Gregorian
dates reach every branch of the month selection (before mid-January, exactly on the January and
July knots, 29 February, the months that switch each `MERGE` term, after mid-December,
31 December 23:59). `calc_o3_gems` reads only day, month, hour and minute, so the calendar enters
through the day numbers that exist: 30 February (360-day calendar) gives `IDY = 29`, which the
February arm does not clamp. Every case states whether ICON must abort in it; the run stops when
the finish count differs.
`irad_o3 = 10` (`io3_art`) reaches `calc_o3_gems` only through the ART call
`mo_nh_interface_nwp.f90:1082`; it is banked as a kernel case. The short climatology grid of
`pl2ml.npz` ends at 45000 Pa, which is synthetic (ICON's reader ends every grid at 125000 Pa,
`mo_bc_ozone.f90:517`); it is the only way to reach the `MIN(jk1-1, nlev_pres)` clamp at :487.

## Evidence (job 11922872 on commit `57e6cc223e`, node g006, log `oracle_11922872.log`)

All job logs are in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_ozone_gems_macc_climatology/`.

- Tables: `RESULT tables compiled vs extracted: BITWISE (139891 values)` and
  `RESULT tables committed vs extracted: BITWISE (5 arrays + sidecar)`.
- The family `gems_bands` was added on 2026-12-24 and the whole job rerun: job 11932216 on commit
  `4d7b37f852` ends with `O3_ORACLE_JOB_DONE`, the same coverage reports and
  `RESULT compare BITWISE (8 files)` four times. The guard build
  had rejected a first version of the family (job 11932184): one column had a surface above 1100 hPa.
- In stage D the family got two more columns (`weight_100`, `top_level_100`); the other 15 are unchanged bit for
  bit. Jobs 11933317 and 11933762 wrote them (and failed the bank gate, as they must when the bank is older); job
  11933775 on commit `83fe28a5a2` ends with `O3_ORACLE_JOB_DONE`, `RESULT compare BITWISE (8 files)` four times
  and the same coverage reports. `banked/manifest.txt` is from job 11933762. Execution counts quoted below are
  those of job 11922872.
- Fixtures written by the oracle build: `RESULT fixtures 7 families written to .../fix_oracle`;
  `gems_columns` finish counts `[0]`, `gems_near_top` `[0]`, `gems_low_top` `[0, 1]`.
- Controls: `RESULT compare BITWISE (7 files)` four times (oracle against r8, guard, cov, and
  against `banked/`). The r8 library is byte-identical to the oracle library
  (`lib_oracle` = `lib_r8` = `13ab907b17...` in `banked/manifest.txt`): no default-kind real
  reaches the compiled code, although the sources contain default-kind real literals (for
  example `mo_impl_constants.f90:653`, `mo_kind.f90:111-112`). With identical libraries the
  r8 comparison of the fixtures is bitwise by construction; it stays in the job as a tripwire
  for a later change of the harness.
- The coverage reports of the run equal the banked ones line for line (`cmp` gates in the job).
- Guard validated on a known uninitialised read:
  `RESULT probe guard build VALIDATED: ordinary column finite and bitwise equal in both builds = True`,
  with NaN in exactly the layers whose lower interface is at or above 110000 Pa
  (`[85, 86, 87, 88, 89]` for a 1120 hPa surface, `[89]` for a 1100 hPa surface; the probe fails
  unless the NaN mask equals that set). So the bitwise equality of oracle and guard on the bank
  is evidence that no banked number depends on an uninitialised real or integer local or on an
  out-of-bounds read in the Fortran compiled with the guard flags (ICON, iconmath, stubs,
  wrapper). It says nothing about mtime, which is built with the plain flags, nor about the ozone
  of the two aborted cases, which is replaced by NaN before the comparison.
- The tropopause coupling acts: it changes 33 of the 50 columns (`d00_79_2_1` against
  `d00_79_2_0`); the unchanged shapes poleward of 25.1 deg are `none` (no tropopause between 375
  and 100 hPa) and `weak` (sharpness weight 0). The 2 km rule rejected 194 of 2016 tropopause
  candidates (execution counts of :1690 and :1705 over the two coverage passes).
- Harness sanity, a one-off check on job 11922647's files, not a test: on the table grid the
  oracle returns `amo3/amd * (t(im2) + ztimi*(t(im1)-t(im2)))` to a relative 2.5e-12 with
  `t = rghg7` for `irad_o3 = 7` on 2021-01-05 and 9.4e-13 with `t = rghg7_macc` for `irad_o3 = 9`
  on 2021-11-25
  (64 latitudes x 90 levels); the pole columns equal the edge rows exactly.
- Reproducible: the content sha256 of each fixture file (`banked/manifest.txt`) is the same in
  jobs 11922871 (node g207) and 11922872 (node g006); the five files that never changed were
  also reproduced by jobs 11922672 (g006), 11922692 (g207), 11922787 (g064) and 11922808 (g006).
- The bank gate can fail: in job 11922787 three arrays of `gems_table_grid.npz` differed from the
  bank on purpose (new tuning fields, see review round 1) and the job ended with
  `GATE FAILED: banked fixtures differ from this run` and `O3_ORACLE_JOB_FAILED`; the ozone of
  that file was not among the differing arrays. Job 11922871 failed the same gate when the
  near-top family gained a case.

## UNCOVERED (`banked/coverage.txt`, gcc 10.2 `gcov -b -c` of the cov build over all fixtures)

Lines executed: `o3_timeint` 7 of 8, `o3_pl2ml` 67 of 67, `calc_o3_gems` 278 of 285, tuning set-up
span 69 of 70. Never reached by any fixture:

- `calc_o3_gems` :1613-1615, the false outcome of :1624 and the running-out of the loop :1594:
  interface pressure at or above 110000 Pa. ICON's output is undefined there (U1); the probe that
  shows it is not a fixture (vote V7).
- :1722-1723 (`ELSE IF pres < 10000 ... EXIT` in the 100 hPa search): dead for finite pressure.
  The search starts at `ktp` with `pres > 10000` and leaves at the first level whose upper
  neighbour is at or below 10000 Pa (:1718-1721), so every level it visits has `pres > 10000`.
- The running-out of the two shift-source searches :1748, :1771: with pressure increasing
  downward a source level always exists between `k100` and the target level, and the search
  start `jkk` never passes it; a miss needs non-monotone pressure (vote V10).
- :1267-1268 `finish('Problem with time interpolation in suecozc!')`: `im1`/`im2` stay 0 only for
  a non-finite time.
- The fifth outcome of the `SELECT CASE (irad_o3)` (reported on :1497): no matching case (U4);
  ICON's callers never pass another value.
- U2 (`dtdz(nlev)`): no fixture has its lowest two levels above 375 hPa.
- Host-only code: the OpenACC argument (`:1097`, `:1178`, `o3_timeint` :279, `o3_pl2ml` :352), more
  than one block (:1190), allocation-failure paths (:1188, :1807 and the ALLOCATE of the set-up
  span, lines 68-69 of `tune_ozone.inc`), `o3_pl2ml` :296 and `o3_timeint` :260, :292
  (argument and array-descriptor branches).
- gcov artefacts, not gaps: :1750 and :1773 are continuation lines of IF conditions whose bodies
  ran (:1751 1223 times, :1774 113 times over the two coverage passes).
- Reached only in the cases ICON aborts in (`banked/coverage_abort_only.diff`, from a second
  coverage pass without them): :1730, the true outcome of :1729, the running-out of :1717 and the
  call in :1796, i.e. the abort path itself.

Not exercised at all: more than one block or domain, OpenACC, NaN or signed-zero inputs, a
`k850` other than the one ICON's rule gives for the two height grids used (78 for 90 levels,
28 for 40 levels; the table grid passes 90, which is never read because its coupling is off).
Compiled but never run: the GME arm (`calc_o3_clim`, `o3_par_t5`, `legtri_vec`, CASE(6) of
`o3_interface`) and `o3_zl2ml`.

## Votes (author Claude / GLM / codex; majority wins)

Prompt and answers: `vote_A1_prompt.md`, `vote_A1_codex.out` (job 11922622) in the log directory.

| Vote | Decision taken | Claude | GLM | codex |
|---|---|---|---|---|
| V1 | Compile the three ICON files whole and unmodified with storage-only stubs and the real mtime (not byte-copied spans with fed time weights) | A | A | A |
| V2 | The wrapper calls `calc_o3_gems`, `o3_timeint`, `o3_pl2ml` directly; `o3_interface` is not driven | A | A | A |
| V3 | `fac_ozone`, `shapefunc_ozone`, `ozone_maxinc` and the `itune_o3` reset come from the verbatim span `mo_atm_phy_nwp_config.f90:588-699` | A | A | A |
| V4 | Tables extracted by script, every value compared bitwise with the compiled code, one float64 .npz + .json in `radiation/data/`, committed in stage A, single copy | A | A | A |
| V5 | `finish` stub counts and returns; a case with a count above 0 banks no ozone (count, inputs and set-up outputs only) | A | A | A |
| V6 | Fourth "guard" build (`-finit-real=snan -finit-integer -fcheck=bounds`), validated by a positive control | A | A | A |
| V7 | Interface pressure at or above 110000 Pa is not a fixture; UNCOVERED; port behaviour is a stage-B vote | A | A | A |
| V8 | Time-weight fixtures on all three mtime calendars | A | A | A |
| V9 | Synthetic families "table grid", "columns", "low top" (no real columns) | A | A | A |
| V10 | Branches that need unphysical input stay UNCOVERED with the reason | A | A | A |
| V11 | `o3_pl2ml`: two synthetic climatology grids, knot cases, one `opt_o3_initval` case with a reduced column range | A | A | A |
| V12 | Rows of `o3_zl2ml` and `o3_interface` as in the scope table | A | A | A |
| V13 | `-fdefault-real-8` applies to ICON sources, stubs and wrapper; mtime is built once with the plain flags | A | A | A |
| V14 | File names and locations of the harness | A | A | A |

Remarks of the voters, each checked:

- GLM on V6: `-fcheck=bounds` might abort on `k100 = -1` in the low-top case. Measured: the guard
  build ran `gems_low_top` (job 11922872, `fix_guard.log`, finish counts `[0, 1]`); `k100` is used
  as an index only inside the `ELSE` of `IF (k100 < 0)`.
- codex on V5: do not credit coverage that only the aborted cases produce. Done: second coverage
  pass without them, see UNCOVERED; the family `gems_near_top` was added so that the truncated
  2 km check (:1692) and the tropopause search that runs to level 3 (:1685) are reached without an
  abort.
- codex on V7: record "equal to" and "above" 110000 Pa separately. Done: two probe columns.
- codex on V10: "surface pressure below 375 hPa" was imprecise. Correct: the initial value
  `k375 = k850` (:1683) is kept when the level 1457 m above ground is already above 375 hPa, which
  a 420 hPa surface reaches - two such columns were added to `gems_columns`; the unassigned
  `dtdz(nlev)` needs more than that (U2) and stays UNCOVERED.
- codex on V9 and V11: `irad_o3 = 10` labelled kernel-only, the 110000 Pa end point is left out
  of the table grid, the short grid's 45000 Pa end is labelled synthetic. Done (Fixtures).
- V4 quoted "about 0.7 MB" for the table file; it is 1.05 MB (float64 hardly compresses).

### Stages B and C (2026-12-24)

Prompts and answers: `vote_B1_body.md`, `vote_B1_codex.out` (job 11931969); GLM answered the same text.
V31-V35: GLM first, codex in `vote_B2_codex.out` (job 11932904).

| Vote | Decision taken | Claude | GLM | codex |
|---|---|---|---|---|
| V15 | One module `radiation/ozone_icon_nwp.py`, ICON routine names kept | A | A | A |
| V16 | The tuning set-up and the time weights, outside the scheme's files, are ported in it | A | A | A |
| V17 | Everything without model state in host NumPy float64, handed to the traced kernel as arrays | A | A | A |
| V18 | Interface pressure at or above 110000 Pa: NaN in the layers that touch it (not extrapolation, not a clamp) | A | A | A |
| V19 | Tropopause found but no 100 hPa level: NaN in that column (not uncoupled ozone, not a flag) | A | A | A |
| V20 | `dtdz(nlev)`, unassigned in ICON: padded with `dtdz(nlev-1)` | A | A | C (reject such candidates) |
| V21 | Pressure increasing strictly downward is a documented precondition; loops with EXIT become masks | A | A | A |
| V22 | `jcs`, `jce`, `opt_o3_initval` of `o3_pl2ml` not ported; compared on ICON's active rows | A | A | A |
| V23 | `_sin`, `_cos`, `_pow` hooks bound to NumPy, glibc in the comparison | A | A | A |
| V24 | Unknown `irad_o3`, `itune_o3`, `icpl_o3_tp`: `ValueError` | A | A | A |
| V25 | The three options are required arguments; the config holds the widths only | A | A | A |
| V26 | First-hit search as weights `c(k) prod(1-c(j))`, dense nlev x nlev arrays per column | A | A | A |
| V27 | Three widths named as in the repo's ICON ports, default 0.01 | A | A | A |
| V28 | Level picks inside continuous interpolation stay exact | A | A | B (smooth the kinks) |
| V29 | Names and places of tests, gap table, scripts, `ICON_NWP_OZONE_HARD_LIMIT` | A | A | A |
| V30 | ICON's thresholds and DWD's tuning numbers as fixed module constants with source lines | A | A | A |
| V31 | New oracle family `gems_bands`, one column per switch at mid-band | A | A | A |
| V32 | The 100 hPa weight that variant 2 reuses for a shifted pair of levels is smoothed (it jumps when a level crosses 100 hPa) | A | A | A |
| V33 | Gap per fixture column relative to the column's own ozone maximum, non-zero gaps stored, 1e-6 relative / 1e-12 absolute | A | A | A |
| V34 | NaN of V19 as soon as the summed tropopause weight is above 0 | A | A | A |
| V35 | Monotone pressure and valid latitude documented, not turned into NaN (positive temperature added in stage D) | A | A | A |

Remarks, each checked: GLM on V26 ("k850 is a traced selection too"): not so, ICON computes it once from
reference heights above ground (`mo_nwp_phy_init.f90:1367-1387`), no model state. GLM on V26 (0 times NaN):
the NaN rules are applied after the blend, so no weight multiplies a NaN. codex on V26 (keep the
uncoupled profile with the remaining weight): that is how it is written. codex named the jump of V32,
and that the formula put to the vote could exceed 1; bounded as described in the review record.
GLM on V35: a NaN guard would be possible under `jit`; the vote stays with the documented precondition.

### Stage D (2026-12-24)

Prompts and answers: codex voted on V36 and V37 in `review_D1_codex.out` (job 11933241), on V38 and V39 in
`review_D2_codex.out` (job 11933429), on V40 in `review_D3_codex.out` (job 11933797); GLM on all five in
`vote_D_glm.answer` (prompt `vote_D_glm.txt`).

| Vote | Decision taken | Claude | GLM | codex |
|---|---|---|---|---|
| V36 | The deprecated GME climatology stays "not applicable - deprecated", named in the pull request's known limits (not: port it now) | A | A | A |
| V37 | The random columns are a seeded generator in `port/random_columns.py`, not a ninth banked family | A | B (bank them, so that the comparison with ICON runs in the tests) | A |
| V38 | Column without a 100 hPa level: NaN exactly where ICON's own search aborts, else ICON's uncoupled ozone, at any width (replaces V34, which gave NaN for any partial weight) | A | A | A |
| V39 | The bound of the 100 hPa weight gets its own compiled-oracle column (`weight_100`), gap and gradient check; aborted cases counted apart from the bitwise arrays | A | A | A |
| V40 | The smooth coupling fades out over the 1 % below 100 hPa of the second level's pressure, so that V38 makes no jump in finite ozone; own oracle column `top_level_100` (not: leave the jump as a documented one) | A | A | A |

### Stage R (2026-12-24, after the first independent audit)

The audit of `d79cf7c092` found choices that no vote covered: the default calendar, the date check, the tolerances of
the tests. The repair searched the module, the tests and the three scripts of `port/` for more of them and put all it
found to four votes (V41-V50, V51-V57, V53 and V54 again with V58-V63, V64). In the first three the voters were asked
which other choices they saw; what they named went into the next vote. V65 came from the review of the repair. Answers: codex
in `vote_R_codex.out` (job 11937189), `vote_R2_codex.out` (11937370), `vote_R3_codex.out` (11937577), `vote_R4_codex.out`
(11937664), `vote_R5_codex.out` (11937896); GLM in `vote_R_glm.answer` to `vote_R5_glm.answer`. The options that lost are in brackets. The letters are those of the prompts: in
V51 and V52 A was the old state, in V63 A was "not checked", in V65 A was "00:00 only".

| Vote | Decision taken | Claude | GLM | codex |
|---|---|---|---|---|
| V41 | `time_interpolation_weights` has no default calendar, the caller names it [B: keep proleptic Gregorian as the default, which is ICON's fallback] | A | A | B |
| V42 | Both date functions refuse a month outside 1..12 and a day below 1; days past the end of the month are not checked [D: refuse them too where the calendar is known] | A | A | D |
| V43 | Calendar names `proleptic_gregorian`, `noleap`, `360_day`; another name raises ValueError [ICON's strings; ICON's fallback to Gregorian] | A | A | A |
| V44 | The traced kernels compute in the dtype of the model pressure; the static inputs are prepared in float64 and rounded to it [always float64] | A | A | A |
| V45 | At least 3 model levels, at least 2 climatology levels, `k850 >= 2`: documented, not checked [ValueError] | A | A | A |
| V46 | Public names as they are, `time_interpolation_weights` returns w1, w2, m1, m2 only [B: other names] | A | A | A |
| V47 | Test tolerances as listed below, `atol=0` in the gradient checks of the interface interpolation and of `o3_pl2ml` [tighten each to 10 times the measured difference; keep JAX's default `atol`] | A | A | A |
| V48 | `check_grads` with `order=1`: the smooth forms are C1 [order 2 as well] | A | A | A |
| V49 | `port/random_columns.py`: 5 option sets x 400 columns of 50 levels crowded around the thresholds, then 400 columns without a 100 hPa level [B: another design] | A | A | A |
| V50 | The gradient test of a switch sets its whole width field to 0; the records say what it does not notice (stage D, round 2) [B: make each switch hard at its own site] | A | A | B |
| V51 | The cached tables are a read-only mapping (was: a dictionary every caller could change) | A | B | B |
| V52 | `operator.index` on every part of a date in both functions (was: `int()` in one, nothing in the other) | B | B | B |
| V53 | The gradient of a switch is checked for three seeded projections and directions, and the derivative must change by at least 1e-3 of its largest entry when the switch's width field is 0 (was: one, by more than 0). First vote: Claude A (as it was), GLM B (a floor), codex B (three directions). Run-off: A both [B: three directions, change above 0; C: one direction with the floor] | A | A | A |
| V54 | Sign of the climatological ozone at the minimum of the quadratic density in each layer, for the 12 unblended months, with the month weights checked to lie in [0, 1] (was: 20 samples per layer on day 15). First vote: Claude A (as it was), GLM B (unblended months), codex B (analytic minimum). Run-off: A both, weights checked [B: analytic minimum on day 15 only; C: 20 samples of the 12 months] | A | A | A |
| V55 | The tests that look at one case only stay so: float32, jit against eager, interface interpolation, remap, time blend, layer sum, total ozone, crossing of 100 hPa [B: float32 for variant 1 and without coupling, equality at exactly 100 hPa] | A | A | B |
| V56 | Additions of stages A to D that reviewers had asked for stay: `gems_near_top`, two columns of 420 hPa surface pressure, the 11 planted faults [B: other] | A | A | A |
| V57 | `k850` is ICON's 1-based index, computed by the caller [B: 0-based] | A | A | A |
| V58 | `random_columns.py` accepts a NaN in both (its reference NaN is written by the script where ICON aborts), `compare_port.py` asks for identical bits [identical bits in both] | A | A | A |
| V59 | The reference of an aborted case in `compare_port.py` is the only case of that date without coupling, else the script stops [B: match the other options too] | A | A | B |
| V60 | `gems_table_grid` and `gems_low_top` stay out of the gap table: none of their 18 completed cases has a gap at the default widths, one field or all (job 11937536) [B: add them] | A | A | B |
| V61 | The gradient of a switch is checked in the coupling variants in which its band column has a gap; three switches act in one variant only [both variants always] | A | A | A |
| V62 | Generator settings: `gems_bands` at 50 deg N, argument between 0.4 and 0.6 of the band; `weight_100` with a level 0.05 % of its layer above 100 hPa, `top_level_100` with a 16 km top; `random_columns.py` with seeds 0 to 4 and 9, its list `CASES`, pressures squeezed below 100.5 hPa for the columns without a 100 hPa level; projections from seeds 0 to 2; ozone profile 1e-5 to 1e-8 kg/kg; steps of 1e-9 and 1e-3 Pa at the climatology knot [B: other settings] | A | A | A |
| V63 | Both date functions also refuse an hour outside 0..23 and a minute outside 0..59 [A: document only] | A | B | B |
| V64 | `random_columns.py` starts the tropopause search (`k850`) at the first level with more than 0.84 of the surface pressure, about 1.3 to 1.5 km above ground, not at ICON's 1457 m; ICON and the port get the same index [B: compute heights] | A | A | A |
| V65 | The month weights in the test of V54 are checked at 00:00, 12:00 and 23:59 of days 1..31 [A: at 00:00 only] | B | B | B |

Tolerances of the tests (V47, V53, V55), with the largest difference measured in job 11937163 (V53: 11937475). "Noticed": the
smallest relative error planted in the derivative that fails the check (steps of 10).

| Test | setting | measured | noticed |
|---|---|---|---|
| gradient of a switch and of the increment cap | eps 1e-7, rtol 1e-4, atol 1e-6 | 1.5e-7 | 1e-3 |
| change of that derivative without the switch's width | at least 1e-3 of the largest entry | 1.25e-3 to 1.1 (32 switch/variant pairs, 3 seeds) | - |
| gradient of the interface interpolation | eps 1e-4 Pa, rtol 1e-5, atol 0 | 1.7e-6 | 1e-5 (1e-1 with JAX's default atol of 1e-5) |
| gradient of `o3_pl2ml` | eps 1e-6, rtol 1e-6, atol 0 | 4.0e-7 | 1e-5 |
| jit against eager | rtol 1e-12 | 1.0e-15 | - |
| weights of the smooth coupling | none below -1e-15, row sums 1 to 1e-13 | 0; 2.2e-16 | - |
| random columns with a partial weight (1e-6 to 1 - 1e-6) | more than half of 120 | 87.5 % | - |
| coupled ozone within the range of the uncoupled column | 1e-12 | 0 | - |
| value across a climatology knot; slope at the knot against a one-sided difference | 1e-9; 1e-4 | 1.2e-14; 1.3e-7 | - |
| time blend | 1e-7 (NumPy's default) | 1.5e-15 | - |
| layer sum against the climatological column | 1e-12 | 1.3e-16 | - |
| ozone 0.001 Pa on either side of 100 hPa; change at 99 hPa | 1e-6; above 1e-3 | 3.9e-10 | - |
| total ozone, five `irad_o3` with `itune_o3 = 2`, day 15 of the 12 months, table latitudes | 100 to 550 DU | 154.6 to 485.4 DU | - |
| least ozone density inside a climatology layer | above 0 | 0.616 of the layer's mean | - |
| recorded gap per column (V33) | 1e-6 relative, 1e-12 absolute | - | - |

Named by a voter and not a choice of this port: a negative width raises (`core/smooth.py::validate_smoothing_width`, the repository's
rule); 29 February counts as the 28th (ICON, T1).

Choices of stage A: V1-V14 VOTED. Stages B and C: V15-V35 VOTED. Stage D: V36-V40 VOTED. Stage R: V41-V65 VOTED. UNASKED: none.

## Review record

Reviewers: codex (Slurm job, read-only on the pushed commit) and GLM (pasted code). Prompts and
answers are in the log directory (`review_A*_prompt.md`, `review_A*_codex.out`).

### Round 1 (commit `21a5467366`): codex FIX, GLM FIX

codex (job 11922691), 12 findings, all checked and all accepted; none changed a banked ozone value:

1. The guard probe accepted any NaN in the two undefined columns. Fixed: the NaN mask must equal
   the set of layers whose lower interface is at or above 110000 Pa.
2. The coverage report succeeded when a gcov file was missing. Fixed: it fails on a missing file
   and on a routine without an executed line.
3. The cleanliness checks ignored a failing `git status`. Fixed (`clean` in the sbatch file).
4. The compare gates hid the exit status behind `|| true`. Fixed: the gate is the exit status of
   `run_oracle.py compare`.
5. The table-grid family substituted zero tuning fields while `itune_o3` stayed positive, which
   ICON's set-up does not produce. Fixed: the family now gives ICON's set-up reference heights
   above every tuning band. Job 11922787: only `vct_a`, `out_shapefunc_ozone` and
   `out_ozone_maxinc` of that file changed; its ozone is bitwise the same.
6. "292 rejections" counted statements, not candidates. Corrected: 194 of 2010.
7. ICON's namelist default is `irad_o3 = 0`, not 79. Corrected (O2).
8. "No default-kind real in the sources" was too strong. Corrected (Evidence).
9. The guard says nothing about mtime or the aborted cases. Corrected (Evidence).
10. U2 named the wrong statement for `jk = nlev-1`. Corrected.
11. :1722-1723 cannot be reached with any finite pressure, monotone or not; I had written that
    non-monotone pressure reaches it. Corrected (UNCOVERED).
12. "No fixture carries NaN" ignored the NaN placeholder of the aborted cases. Corrected (U7).

GLM, 4 findings, all refuted - each came from the shortened text of the wrapper I had pasted:

1. "Argument order of the `calc_o3_gems` call is scrambled": it read the order of the declaration
   statements as the dummy order. The dummy list (`oracle_wrapper.f90:95-96`) and the ctypes call
   (`run_oracle.py::gems`) are in the same order; with scrambled arrays the table-grid sanity
   check (2.5e-12) could not hold.
2. "`lat_scm` is in radians": ICON converts it with `lat_scm * pi/180._wp` (:1191), so degrees.
3. "The reset `itune_o3` is discarded": `tune` keeps the `c_int` and returns its value; in the
   bank the case `d07_9_2_1` of `gems_columns.npz` (requested `itune_o3 = 2` with `irad_o3 = 9`)
   has `out_itune_eff = 0`, as have the four such cases of `tune_setup.npz`.
4. "No null check and no deallocation of the datetime": both are there
   (`oracle_wrapper.f90:114,145,164,177`); the prompt had left them out.

### Round 2 (commit `94d19e3b9d`): codex FIX, GLM SHIP on the wrapper and FIX on fixtures and gates

codex (job 11922838) confirmed the 12 fixes of round 1 and reported 8 new points, all accepted;
none changed a banked ozone value:

1. The probe did not require the plain build to differ from the guard build in the undefined
   layers. Fixed: the plain build must not return NaN there.
2. `diff ... || true` also hid a failing `diff`. Fixed: only status 0 or 1 is accepted.
3. "k850 follows ICON's rule on all three grids" was wrong for the table grid. Corrected
   (UNCOVERED): its 90 is an input that is never read.
4. T10 said "shift by at most 12500 Pa" for the whole coupling. Corrected: the limit holds above
   the tropopause only.
5. The near-top docstring said the model top is less than 2 km above the tropopause; for column 3
   it is 3 km. Corrected: what matters is level 2, where the check stops.
6. U1 quoted 5 undefined layers; the probe has 6 in two columns. Corrected.
7. More default-kind real literals exist than the one I had named. Corrected (Evidence).
8. `h850_standard` is at `mo_nwp_phy_init.f90:1355`, not 1356. Corrected, with the range of the
   k850 rule (:1367-1387).

GLM, wrapper and call sites pasted verbatim: SHIP ("no calling-convention mismatch, no lifetime
bug affecting results, no wrapper-introduced uninitialised value"); its remark that
`patch%cells%center` is never freed does not hold (allocatable component of a local variable).
GLM, fixtures and gates (described in a prompt, it cannot read files): FIX, 5 points:

1. A case that aborts unexpectedly would be banked as NaN without complaint. Accepted: every case
   now states whether ICON must abort and the run stops otherwise (`fixtures.py` "abort",
   `run_oracle.py::gems_family`). Its second half, "compare does not check the file list against
   a manifest", is covered by the comparison with the committed bank.
2. "The r8 gate cannot fail because the libraries are identical." Accepted as a statement, not as
   a defect: recorded in Evidence that the comparison is bitwise by construction and kept as a
   tripwire; the brief asks for this control.
3. "An `itune_o3 >= 5` branch is missing from the UNCOVERED list." Refuted: the `CASE DEFAULT` of
   :1200-1217 (:1213-1216) is the arm `itune_o3 = 0` takes, and it is executed; ICON documents 0..4 only
   (`mo_nwp_tuning_nml.f90:292-297`).
4. `calc_o3_gems` never saw a date that exists only in another calendar. Accepted: the case
   `d11_79_2_1_cal360` (30 February, 360-day calendar) was added to `gems_near_top.npz`.
5. The coverage gate could hardly fail. Accepted: the job now compares both coverage reports with
   the banked ones line for line.

### Round 3 (commit `eedcb80f62`): codex FIX (all points closed), GLM SHIP

codex (job 11922884, `review_A3_codex.out`), 7 points, all accepted and closed in `f1488c195c`; none changed a banked number:

1. T10 still described variant 2 as if it moved ozone by at most 12500 Pa. Corrected: both variants as the Fortran has them.
2. The cleanliness check ignored untracked files, which the build of mtime would have compiled. Fixed.
3. The coverage report counted the branch outcomes never taken on a line without naming them. Fixed: it names them.
4. The guard probe did not look at the finish counts and accepted an infinity in the ordinary column. Fixed.
5. The sanity check on the table grid quoted the GEMS formula for `irad_o3 = 9`. Corrected (Evidence).
6. The introduction called `o3_pl2ml` column-preserving, against U6. Corrected.
7. "An aborted case banks its inputs and the count only" left out the outputs of the tuning set-up. Corrected (O5).

GLM (`review_A3_glm.answer`): the five points of round 2 closed; it first asked for a case on a 29 February in a leap year. There
are two (date 2, `d02_79_2_1` and `d02_7_0`), and gcov shows both outcomes of :1239 taken four times each. On that evidence: SHIP.

### Hard port, one check at the end of stage B: codex FIX (all points closed), GLM FIX (refuted, one NIT closed)

codex (job 11932322, commit `ba47c326c1`) named no difference between port and ICON for a valid
column; 5 points:

1. One model level: the coupling cannot be traced. Accepted as documentation: at least 3 levels.
2. Integer pressure arrays make `o3_pl2ml` round the climatology's pressures. Not a defect: ICON's
   arguments are reals, and so are the port's.
3. The comparison of the cases ICON aborts in accepted NaN in any column. Fixed: the expected columns now
   come from ICON's search written out loop by loop (`icon_search`).
4. The count of bitwise arrays included the two refused options, and ICON's month labels and years are not
   compared. Fixed: refusals are reported apart (345 arrays instead of 347); the labels are named as not
   ported (T13).
5. The docstring described `k850` with a rounded threshold and without its lower bound. Fixed.

codex again (job 11932904, commit `7400a39ecc`, together with the votes V31-V35): points 3 and 4 and
the time-weight labels closed, no remaining jump in finite ozone at the default widths, one finding, FIX:

6. The smooth 100 hPa weight of variant 2 could exceed 1 when two levels lie within the smoothing band
   above 100 hPa (9900, 10050, 10100 Pa gives 7/6), so a negative weight on ozone. Right. Fixed in
   `a84366d72e`: the bracket weight is `MIN(1, .)` with the limiter width; at the hard limit nothing changes.
   New test `test_smooth_coupling_is_a_convex_combination`: the derivative of the coupled profile
   with respect to the ozone profile has no negative entry and rows that sum to 1, for the 15 band
   columns and codex's column, in both variants.

GLM (prompt `glm_B_hard2.txt` with the Fortran and the port as of `a84366d72e` pasted; answer
`review_B_glm.answer`, 2026-12-24 11:43): VERDICT FIX with two RISKs and one NIT; everything else on its list (ties at
every threshold, k850 at its ends, the EXIT loops as masks, month selection, blending masks, tuning set-up, month
lengths, lower end of `o3_pl2ml`, signs, units, index bases) "checked, no defect found". Both RISKs come from
statements the pasted Fortran had left out, as in round 1 of stage A:

1. "The pad rows 0 and 65 are unassigned in ICON." Refuted: :1507-1510 assigns them, `zozn(0,JK) = zozn(1,jk)` and
   `zozn(ilat+1,jk) = zozn(ilat,jk)`. Both poles are columns of `gems_table_grid` and 89.9 deg one of
   `gems_columns`, bitwise.
2. "`o3_pl2ml` above the first climatology level reads out of bounds in ICON." Refuted: :378-392 sets those levels to
   the first climatology value, and the interpolation loop starts below them (`jk >= jk1`). `pl2ml.npz` has 42 such levels in
   one grid and 418 in the other, bitwise; the guard build (`-fcheck=bounds`) runs them.
3. NIT, right: the docstring of `_tropopause_coupling` called every comparison on traced state a weight. It now names
   the two that stay hard.

### Stage D, round 1 (commit `46ddb3b114`): codex FIX

codex (job 11933241) starts with the fix of finding 6: "For finite, defined physical columns, the fix holds in
exact arithmetic"; no sign, unit, index, MIN/MAX or summation defect; votes V36 A, V37 A. Five points, all
right, all closed in `0e00517624` and the commits after it:

1. The smooth default returned NaN where ICON returns finite ozone: a column without a 100 hPa level whose only
   candidate ICON's 2 km check rejects by less than the smoothing band. Fixed (V38); its column is the test
   `test_rejected_tropopause_without_a_100_hpa_level_leaves_ozone_alone`, and 400 random columns of this
   kind agree with ICON one by one (job 11933318).
2. The bound of the 100 hPa weight had no gap and gradient check of its own. Fixed: band column `weight_100`.
3. The bitwise count included the two aborted cases, in which two columns were compared with themselves. Fixed:
   343 arrays, and the aborted cases apart, without those columns.
4. The largest smooth change was quoted from the bank only. The random columns' 2.1e-1 now stands next to it.
5. Two tests claimed more than they checked (`irad_o3 = 10` and the last thin layer missing; NaN columns not
   compared with an exact set). Fixed.

### Stage D, round 2 (commit `4e4faa71f7`): codex FIX

codex (job 11933429): "All five first-round findings are closed"; no further difference between port and Fortran.
Three new points, all right:

1. The new rule of V38 made finite ozone jump at the default widths: a candidate with a partial weight, which
   ICON rejects, coupled the column as long as the second level was above 100 hPa and not a hair further. Fixed
   in `46d90e22b7`: the coupling fades out over the last 1 % (V40), with an oracle column and a test at the crossing.
2. `random_columns.py` tested numerical equality and called it bitwise. Fixed: it compares the bits; job 11933477,
   same counts.
3. The votes of stage D were called complete before all three voters had answered. Corrected; they are now.

Found while planting faults (job 11933424): the gradient test of a switch compared the default with the form
that has all widths 0, so a switch of one field could hide the missing smoothing of another. It now sets only the width field of
the switch to 0. That is still not one switch at a time: the comparison width serves 12 of the 16. The audit made each
switch hard at its own site (job 11936194). The gradient test fails for 13 of 15; it passes for the 225 hPa switch
and for the model-top fade-out, because other comparisons lie inside their bands in the same columns (job
11937100). The recorded-gap test fails for both. The gradient itself is checked for each: with the derivative of one
comparison switch removed at its site, the gradient test of that switch fails for all 12 sites (job 11937099); since V53 for all 15 (jobs 11938357 to 11938359). Vote V50 kept it so.

### Stage D, round 3 (commit `57c9662d72`): codex SHIP

codex (job 11933797): "All four changes are correct"; "No other finite ozone jump found in either kernel for valid,
strictly increasing pressure columns"; vote V40 A. One NIT: at exactly 10000 Pa ICON accepts the second level
as the upper one of the 100 hPa pair, so the abort condition is "pressure above 100 hPa", not "not above the 100 hPa
surface". Reworded in the module docstring and here.
On this commit: job 11933796, `56 passed`; job 11933795, 8 planted faults, `RESULT mutants surviving: none`.

### Stage D, GLM on the smooth default and the tests (commit `42295349b4`): SHIP

Prompt `glm_D1.txt`, answer `review_D1_glm.answer`. GLM proves the convex combination step by step ("no weight
counter-example exists for any input with finite dtdz"), finds no sign, unit or index error and no jump beyond the
documented ones. Its remarks:

1. Two neighbouring levels at 0 K give NaN (layer depth 0, so 0/0 in dT/dz). Right: positive temperature is now a
   stated precondition of the coupling.
2. The test of the planted faults compared their number with itself. Right: it now asks for 11 of 11.
3. "The total-ozone test looks at one latitude index." Refuted: the 15 it read as an index is the day of the month; all
   66 latitudes, 5 tables and 12 months are checked (with `itune_o3 = 2` only).
4. "The jit test runs one variant." Refuted: it loops over both; one column, which is so.
5. Gaps are recorded per width field, not per switch. So it is; that each band column sits in the band of its switch is
   checked where the column is built (`fixtures.py::gems_bands`, `add`). The limiter gap of `weight_100` is not the
   increment cap's: it is 0 in variant 1 of the same column.

### Stage D, round 4 (commit `926c452e26`): GLM SHIP, codex FIX

GLM (`review_D2_glm.answer`) accepts both refutations and the rebuttals of its remarks; three NITs on the wording of
two docstrings, taken over. codex (job 11935551): "No arithmetic changed. Both GLM refutations hold"; its
findings are about the text of the pull request (how many ordinary columns the default changes: 37, not 15; which
climatology the NaN rules belong to; what the round-off bound was measured for), all corrected there, and one about
remark 1 above, corrected.

### Stage D, round 5 (commit `d79cf7c092`): codex SHIP, GLM SHIP

codex (job 11936000, `review_D5_codex.out`): no BUG, no RISK; two NITs, on the largest field maximum quoted next to the round-off bound (corrected in
the pull request, and now above) and on the name of the failing rule check (corrected in stage R). GLM (`review_D3_glm.answer`): no findings.

### Stage R, repair after the independent audit of `d79cf7c092`

The audit (`audit_E1_issues.md`) re-ran everything green and failed the records. Its points and what was done:

1. "UNASKED: none" was not true: a default calendar, the date check and the test tolerances had no vote. Voted, together with
   everything else a search found: V41-V64, and V65 from the review. Changed by the votes: no default calendar (V41); both date functions refuse impossible months,
   days below 1, hours, minutes and fractions (V42, V52, V63); read-only table cache (V51); `atol=0` in two gradient checks (V47),
   without which the one of the interface interpolation noticed only a derivative error of 10 %; three directions and a floor in the gradient
   test of a switch (V53); positivity at the analytic minimum of the unblended months (V54).
2. Round 3 of stage A was missing in this record. Added above.
3. The note on planted faults in stage D, round 2 claimed too much. Rewritten there with the audit's measurement.
4. The failing rule check had a wrong name in the handoff. Corrected.

codex also noticed that `compare_port.py::icon_search` added the 2 km layer depths from the bottom up, ICON from the top down. Now as ICON;
the result is the same (2/2 aborted cases as expected).

On commit `9210e8e998`: `57 passed` (job 11937669); `343/343 arrays bitwise, 2/2 aborted cases as expected`, `mutants: 11/11
rejected` (11937670); random columns `BITWISE` (11937671); rule checks `15369 passed`, `120 passed`, `4 failed, 80 passed` with the four known failures
(11937672, 11937673, 11937674). The changed tests can fail: 15 planted faults, `RESULT mutants surviving: none` (job 11937677).

Review of this repair, round 1 (commit `280c2ce1be`): codex SHIP (job 11937779, `review_R1_codex.out`); GLM's request was withdrawn from the
queue before it was sent and went out for the next commit instead. codex found no difference in the port's arithmetic and confirmed the positivity test ("Four samples determine the cubic, its derivative
is quadratic, and the endpoints plus the clipped vertex cover its minimum"). Its three NITs:

1. The month weights were checked at midnight only. Now also at 12:00 and 23:59 (V65).
2. "All tables" was too much for the total-ozone test, which uses `itune_o3 = 2`. Corrected in the table of tolerances.
3. The pull request named the verdicts before they existed. Its last line is written after both answers.

Round 2 (commit `5d263112cd`): codex SHIP (job 11938014, `review_R2_codex.out`), GLM SHIP (`review_R2_glm.answer`), no BUG and no RISK. GLM: "No valid ICON date is
refused"; "The positivity mathematics is right"; "No unvoted choice found". On this commit: `57 passed` (job 11938008), `343/343 arrays bitwise`, `11/11
rejected` (11938009), random columns `BITWISE` (11938010), rule checks as before (11938011, 11938012, 11938013). Two NITs on this file, both corrected: the
run-off options of V53 and V54 were not written out (GLM), and a rounded lower bound of the field maxima was above the measured 3.164e-6 (codex).
Round 3 looks at these corrections only; its answers are in `verdicts.txt` and in the pull request. No remark is open.

The verdicts on the final commit are in `verdicts.txt` in the log directory.

## OPEN FOR COORDINATOR

- **O1 GME arm.** `calc_o3_clim`, `o3_par_t5`, `legtri_vec` and the CASE(6) arithmetic of
  `o3_interface` (about 550 lines) are "not applicable - deprecated" (vote V36): `irad_o3 = 6` aborts in
  `mo_nml_crosscheck.f90:496-502` unless ICON is built with `-D__DEPRECATED`, and ecRad refuses it. If it is ever
  wanted: the routines are already inside `liboracle.so` (whole-file build with the real mtime); it needs
  wrapper entry points and fixtures, and `calc_o3_clim` keeps a SAVEd day counter per domain.
- **O2 tuning set-up.** Done in stage B (V16). Background: `fac_ozone`, `shapefunc_ozone`, `ozone_maxinc` and the `itune_o3` reset
  are computed in `mo_atm_phy_nwp_config.f90:588-699`, a file of no scope-2 group. Without them
  `calc_o3_gems` cannot run as most ICON NWP run scripts use it (`irad_o3 = 79` with the default
  `itune_o3 = 2`; the namelist default itself is `irad_o3 = 0`, no ozone).
  The oracle banks them (`tune_setup.npz`). For information: `k850` (`mo_nwp_phy_init.f90:1367-1387`)
  is taken as a plain integer input.
- **O3 time weights.** Done in stage B (V16). Background: `o3_timeint` gets its weights from
  `src/shared/mo_bcs_time_interpolation.f90` (124 lines, calendar arithmetic, no scope-2 group). No
  repository helper implements ICON's rule. The oracle banks the weights for 34 dates.
- **O4 abort and undefined inputs.** ICON aborts when the model top is below 100 hPa and a
  tropopause is found (U3) and returns undefined ozone for interface pressures at or above
  1100 hPa (U1). The port returns NaN there (V18, V19, V38). A case with a surface pressure of 1100 hPa or more would
  therefore get NaN ozone in its lowest layers: to be decided when the scheme is wired.
- **O5 for information.** The oracle build needs clones of three ICON submodules that the ICON
  tree does not check out (mtime, iconmath, fortran-support) under `_icon2_build/<key>/ext/`; the
  job refuses to run unless they are at ICON's pinned commits and clean. The 1.05 MB table file
  is new package data from Apache-2.0 sources (licence recorded in the sidecar).

## HANDOFF

- Branch `feat/icon2-nwp_ozone_gems_macc_climatology`, pull request #3081. Stages A to D are complete. The first independent audit
  (stage E) failed on the records; stage R settled its points (review record). The reviewed commit, both final verdicts and
  the job ids of its tests are in `verdicts.txt` in the log directory. Next is a second audit.
- Files: port `packages/atmosphere/legoesm/atmosphere/physics/radiation/ozone_icon_nwp.py`; scripts
  `port/compare_port.py`, `port/smooth_gaps.py`, `port/random_columns.py` in this directory; tests
  `tests/atmosphere/test_icon_nwp_ozone_oracle.py` with `tests/atmosphere/icon_nwp_ozone_smooth_gaps.json`; one
  line in `param_collector.SPEC_MODULES`; `docs/icon_port/schemes/nwp_ozone_gems_macc_climatology.json`.
- Proof (logs in the log directory):
  - compiled ICON: job 11933775, `RESULT compare BITWISE (8 files)` four times (r8, guard, cov, banked),
    `RESULT probe guard build VALIDATED`, `O3_ORACLE_JOB_DONE`;
  - port: job 11933777, `RESULT hard port: 343/343 arrays bitwise, 2/2 aborted cases as expected`,
    `RESULT mutants: 11/11 rejected`;
  - random columns against the compiled library: job 11933477, `RESULT random columns: BITWISE`;
  - gap table: job 11933776 (the widths and the smooth forms have not changed since);
  - the tests can fail: one planted fault per test in a throwaway tree, jobs 11932994 (14 faults) and 11933795
    (8 faults, among them jit against eager and the range check
    `test_coupled_ozone_stays_within_the_uncoupled_column`), and 11937677 (15 faults for the tests changed in stage R),
    `RESULT mutants surviving: none` in all three;
  - tests and rule checks on the reviewed commit: `verdicts.txt` and the pull request.
- The 4 failures of the rule checks are on the branch's base `5aee8e3658` as well (job 11932636,
  `4 failed, 61 passed`): `test_no_canonical_formula_reimpl[exner_potential_temperature]` (red on main too) and three tests of
  `test_param_collector.py` about other modules (from the branch's old base, green on main since `fce314a316`).
- To rerun: `sub.sh <tag> "<command>"` in the log directory runs a command on the job tree's commit;
  `push.sh "<message>" <paths>` commits, pushes and moves the job tree. The oracle:
  `sbatch --export=ALL,WT=<job tree>,EXPECT_SHA=<sha> -o <log> scripts/cluster/icon_physics/build_run_o3_gems_oracle.sbatch`.
  A change of the smooth form or a width needs a new gap table:
  `python port/smooth_gaps.py banked OUT.json` under the exact XLA flags, copied over the JSON file.
- Nothing is wired: no lane, driver, flag or default selects this module.
- OPEN FOR COORDINATOR: O4 (NaN at 1100 hPa and above), O5; O1 is decided by vote V36, O2 and O3 are done.
