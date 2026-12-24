# ICON NWP radheat + solar zenith angle (mo_radiation.f90) — ForTress rules (CLAUDE.md RULE 6)

State: STAGE A DONE (compiled oracle, banked fixtures, controls, coverage), STAGE B DONE (hard-form JAX port,
bitwise), STAGE C DONE (smooth default, tests, records), STAGE D (final review): see "Review record" and HANDOFF. The port: `packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_radheat.py`
(`icon_radheat`) and `icon_zenith.py` (`icon_cos_zenith_interval`, `icon_cos_zenith_heat`). Wired nowhere.

Oracle: ICON release-2026.10-public 7de853356c, `src/atm_phy_schemes/mo_radiation.f90` (sha256 7c5818df...,
pinned in `extract.py`). The file USEs about 25 modules that this tree cannot build (lrtm, srtm, ART, Kinne
aerosol, mo_nonhydro_state ...), so the three routines are copied BYTE FOR BYTE into a generated module
(`extract.py`; span sha256 in `banked/manifest.txt`):
`pre_radiation_nwp_steps` :106-459, `pre_radiation_nwp` :461-762, `radheat` :1726-2293.
Compiled whole next to them: ICON `mo_kind`, `mo_physical_constants` (+ granules), `mo_impl_constants`,
`mo_radiation_config`; libiconmath a66ba16b `mo_math_constants`, `mo_math_types`; fortran-support f15d8eb5
`mo_iconlib_kind`, `mo_io_units`; the real libmtime (C + Fortran) at ICON's submodule pin 9e4c2bf2.
Storage-only stubs (`stubs.f90`, no arithmetic): `mo_model_domain`, `mo_time_config`, `mo_lnd_nwp_config`,
`mo_extpar_config`, `mo_nh_testcases_nml`, `mo_grid_config`, `mo_scm_nml`, `mo_exception`, `mo_fortran_tools`.
gfortran 10.2.0 `-O0 -ffp-contract=off`. Harness: `oracle_wrapper.f90` (BIND(C) entries, no arithmetic of the
scheme), `fixtures.py`, `run_oracle.py`, `scripts/cluster/icon_physics/build_run_radheat_zenith_oracle.sbatch`.
libmtime is not in the repository: it is a clone of `icon-libraries/libmtime` in the build directory
(`/burg-archive/glab/users/pg2328/_icon2_build/nwp_radheat_zenith/ext/mtime`); the job refuses to run unless it is
at ICON's pin and clean.

## Scope (vote D1; `docs/icon_port/schemes/nwp_radheat_zenith.json`)

| line | routine | decision |
|---|---|---|
| 106 | `pre_radiation_nwp_steps` | ported — cos(zenith) over the radiation interval (izenith 0-6), solar constant |
| 461 | `pre_radiation_nwp` | ported — cos(zenith) at the heating step, slope cosine, horizon shading mask |
| 777 | `radiation_nwp` | not applicable — legacy RRTM driver (scope vote V2i: RRTMG never) |
| 1078 | `gas_profile` | not applicable — gas profiles of that driver only |
| 1170 | `rrtm_interface` | not applicable — cloud optics, aerosol and the lrtm / srtm calls |
| 1726 | `radheat` | ported without the per-tile surface fluxes (:2093-2218, vote B3) — every-step SW/LW fluxes and constant-volume heating rates |

What the three routines do, in the model's words. `radheat` runs every fast-physics step: it multiplies the
shortwave transmissivities stored by the last radiation call by the current top-of-atmosphere insolation, corrects
the stored longwave net flux for the change of surface temperature since that call, and turns the flux divergence
into heating rates with the moist constant-volume heat capacity of the layer; it also splits the surface fluxes
over surface tiles (tile albedo, tile temperature) and applies optional slope and shading factors. The two zenith
routines give the cosine of the solar zenith angle (and the solar constant at the time of year), once averaged
over the radiation interval for the solver and once at the heating step for `radheat`.

RULE 4 search (2026-12-23, edit tree at 5aee8e3658): `grep -rn -i -E 'radheat|trsolall|lwflxall'
--include='*.py' packages src/legoesm` finds only the IFS RADHEATN port (`radiation/ecrad_ifs/ifs_interface.py`,
`lane.py`, `physics_state.py`, `combined.py`), which is another formulation (IFS lineage). The Spencer series
(`grep -rn -E '0\.006918|0\.399912|0\.001868|1\.000110|0\.034221|0\.000075'`) exists only for the declination in
`packages/land/legoesm/land/canopy/clm_ml_interface.py:823`. Solar geometry of the atmosphere is
`radiation/solar.py` (Berger 1978 / Kepler) behind `driver/orbit.py` ("one Earth orbit shared by every
solar-geometry consumer"). No ICON radheat or ICON zenith code exists in the repository.

## Rules found so far

Stage A established the O rows; the T rows were read off the source and the object file and are confirmed by the
bitwise comparison of stage B (job 11932119: 426 of 426 arrays), except T2 and the tile parts of T6 and T9, which
belong to the block that is not ported. The audit record of each T row follows the table.

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| O1 | routines of a module that cannot be compiled whole | span copied byte for byte, file sha256 pinned, span sha256 printed | `extract.py` |
| O2 | framework modules (`t_patch`, `time_config`, config variables) | storage only, values set from the fixture settings | `stubs.f90`, `oracle_set_config` |
| O3 | mtime date arithmetic | real libmtime at ICON's pin; ICON's own decode lines (:326-339, :608-621) and sub-step count (:322) included byte for byte | `oracle_time_steps`, `oracle_time_heat`, `oracle_nsteps` -> `dgn_time` (NaN where ICON does not decode), `dgn_nsteps` |
| O4 | SAVE variables (`itaja_zsct_previous`, `zsct_save`, `zdtzgl`, `zdeksin`, `zdekcos`) | process-global state | every zenith case is a call sequence in a fresh process; port: explicit carry |
| O5 | outputs ICON does not write | INTENT(INOUT/OUT) | prefilled: zeros for the six fields ICON's call site zeroes (mo_nh_interface_nwp.f90:1850-1853, 1878-1879), NaN elsewhere; `wrt_*` masks banked |
| T1 | `DO jk; DO jc = jcs, jce`, level 1 = TOA, `klevp1` = surface | whole block | vectorise over the leading column axis, 0-based levels |
| T2 | `(0.25_wp*tqv)**0.15` (:2100): exponent WITHOUT kind | default REAL is 4 bytes (ICON is not built with -fdefault-real-8) | `pow(x, float64(float32(0.15)))` = `pow(x, 0.15000000596046448)`; measured: r8 control differs only there, literal control equals r8 |
| T3 | real exponents `**0.333_wp`, `**0.33_wp`, `(1-albedo)**(expr)`; `EXP(a*LOG(x))` written out (:2117-2118), `EXP`, `LOG` | -O0: libm calls (object file: 4 `pow`, 5 `exp`, 4 `log`) | glibc `pow` / `exp` / `log` hooks; keep `exp(a*log(x))`, never `pow` |
| T4 | `ptsfc**3` (:2067) | -O0: one `__powidf2` call = `x*(x*x)` | `x*x*x` (multiplication commutes: same bits) |
| T5 | `x**2` (:273, :374, :383, :675) | integer power 2 expanded inline | `x*x` |
| T6 | `MAX` / `MIN` (19 `maxsd`/`minsd` in the object file): :273, :383, :404, :1999 (three operands), :2000 (two), :2066, :2080 (two), :2100, :2101, :2117 (two), :2118, :2131, :2145, :2158, :2171 | gfortran 10.2 picks the operand order per call site | `icon_switches.fmax_gf10 / fmin_gf10` with the order read from the job's `radheat_zenith_x.objdump`; `nan_dry_column` shows that the NaN born at :2100 at night never reaches a written output |
| T7 | `MERGE(a, b, tqv > 15._wp)` (:2070-2071), `MERGE(0, 1, zha_sun > ...)` (:715) | strict `>`; `rh_thresholds_klev1` has tqv exactly 15, 10, 1 and both neighbours | `jnp.where` in the hard form |
| T8 | `DO jk = klev,1,-1` sums of tqv, intclw, intcli (:2054-2061) | sequential, surface upward | loop from the last level; no pairwise reduction |
| T9 | index lists `idx_lst_t(ic,jt)`, `list_*_idx(ic)` with counts | surface geometry, state independent (RULE 5 out of scope) | masks or index scatter; elements outside the lists are not produced |
| T10 | `PRESENT(x)`, `opt_nh_corr`, `use_trsolclr_sfc`, `ASSOCIATED(swflxall)`, `islope_rad`, `ntiles`, `izenith` | static configuration | Python branches on static values; unknown `izenith` raises (repo dispatch rule) |
| T11 | `NINT(p_inc_rad/p_inc_radheat)` (:241, :322) | -O0: `lround`, half away from zero; ratio 2.5 -> 3 in `steps_izenith4_nint_ms` | not `round`; static integer |
| T12 | `INT(1000.0_wp*t, i8)` milliseconds, then mtime | truncation toward zero | year, day of year and hour come from the caller's calendar; ICON's values are banked (`dgn_time`) |
| T13 | `REAL((jj-1949)/4, wp)` (:344, :642) | INTEGER division truncates toward zero | integer `//` only for jj >= 1949; otherwise truncate |
| T14 | `SIN`, `COS`, `ASIN`, `ATAN2` | -O0: libm calls (object file: 30 `cos`, 22 `sin`, 1 `asin`, 1 `atan2`) | the existing compare scripts hook only `exp`/`pow`/`log`: stage B must add or measure `sin`/`cos`/`asin`/`atan2` |
| T16 | `SQRT` (:296, :374, :404, :675, :2078) | inline `sqrtsd` (5 in the object file, no libm call) | `jnp.sqrt` (correctly rounded in both) |
| T15 | `lat_scm * pi/180.`, `zphi_sun < 0.0` | default-real literals that are exact | plain float64 |

Audit records (assumption; evidence; known failure condition). Comparison = `port/compare_port.py`, job 11932119 at
25997fc7d1, `RESULT port-vs-oracle (hard, libm=True, mutant=None): 32 cases, 426 arrays compared, 426 BITWISE, 0 differ`.

| id | in the port | evidence | known failure condition |
|---|---|---|---|
| T1 | leading column axis, levels last, index 0 = top | all 14 radheat cases | none known |
| T3 | `exp(e * logtqv)`; the module hooks `_exp`, `_log` | bitwise with glibc hooks; 18 arrays differ with XLA's own functions (job 11922891) | not bitwise without the hooks |
| T4 | `T * (T * T)` | `lwflx_up_sfc` of all cases | none known |
| T5 | `x * x` | zenith cases | none known |
| T6 | `fmax_gf10` / `fmin_gf10` at width 0; operand order from `radheat_zenith_x.objdump`: :1999 `fmax(fmax(q, 0.1), diffuse)`, :2000 `fmin(slope / fmax(cosmu0, 1e-5), 10)`, :2066 `fmax(tqv, 1)`, :2080 `fmin(0.30119, fmax(path, 1.008e-3))`, :273 = :383 `fmax(1e-3, z)`, :404 `fmax(sqrt, 0.05)` | values bitwise; the ORDER is visible only with a NaN operand, which no fixture has (vote C9): UNCOVERED item 11 | NaN inputs |
| T7 | `where(tqv > 15, moist result, dry result)`: both products are formed and one is selected; same bits as merging coefficient and exponent first | `rh_thresholds_klev1` (tqv exactly 15 and its neighbours) | none known |
| T8 | `lax.scan(..., reverse=True)`, each layer `q * ((p_below - p_above) / grav)` | all cases with the longwave correction | a pairwise `sum` is not bitwise |
| T10 | static Python branches; unknown `izenith`, `islope_rad` and missing inputs raise | unit tests | none known |
| T11 | `icon_zenith_substeps` (half away from zero, plain Python) | the 32 interval calls against `dgn_nsteps` (the heating routine has no sub-steps); unit test with ratio 2.5 | none known |
| T12 | not ported: the caller's calendar supplies year, day of year, hour; the times are `icon_zenith_substep_times` | the times equal the banked ones in all calls | a caller that does not truncate to milliseconds |
| T13 | `trunc((jj - 1949) / 4)` | years 2021-2025 only | years before 1949: read off the source, UNCOVERED item 12 |
| T14 | hooks `_sin`, `_cos`, `_asin`, `_atan2` | as T3 | as T3 |
| T16 | `sqrt`; where the argument can be exactly 0, `safe_sqrt` (same value, derivative 0) or, at the surface interface, the constant 1 | bitwise; finite derivatives (smooth test file) | a layer without thickness above the surface: infinite pressure derivative (its heating rate is a division by zero in ICON too, :1950); positive layer mass is required (vote S13) |
| O4 | explicit carry `IconZenithStepsCarry` / `IconZenithHeatCarry`; the series is evaluated at each call and selected with `where` | call sequences across midnight and across the year change | hazard H2 (never-assigned value: NaN in the port) |

"Bitwise" always means: hard limit, glibc's `exp`, `log`, `sin`, `cos`, `asin`, `atan2` swapped in, and the fixed XLA flags. Hard limit without
either (XLA's own functions, default flags; job 11937767 at ff203c8089): 331 of 426 arrays are still bitwise, 95 differ, by at most 5.7e-14 W/m2,
2.9e-18 K/s and 4.8e-15 in a cosine; solar constants and shading masks are equal.

## Smooth default (stage C, RULE 5)

`IconRadheatConfig(limiter_rel_width=0.01, comparison_rel_width=0.01)`; `ICON_RADHEAT_HARD_LIMIT` sets both to 0 and
gives ICON bitwise. "Largest gap" is relative: |smooth - hard| / max|hard| of the output over the case (job 11933346
at a6f3983847; 14 banked cases / synthetic probe columns). The probe columns are NOT oracle output: one column per
operand pair, placed inside that switch's band only, because no banked column lies in the bands of the slope factors or of
the cloud-path clamp (vote S7).

| site | ICON | smooth form | width field | largest gap bank / probe | invariant |
|---|---|---|---|---|---|
| :1999 floor | `MAX(q, 0.1)`, q = trans/(1 - albedo) | one-sided: 0.1 + `positive_part_rel(q - 0.1)` | limiter | 0 / 1.5e-4 | kept: never below 0.1 |
| :1999 `solrad` | `MAX(floored q, diffuse)` = diffuse + direct beam | one-sided: diffuse + `positive_part_rel(floored q - diffuse)` | limiter | 0 / 1.4e-3 | kept: no beam in ICON = no beam (factors exactly 1), unshaded factor 1, never below the diffuse part. ICON's floor is not: near it the result is up to 0.3 % below 0.1 (positive denominator) |
| :2000 floor | `MAX(1e-5, cosmu0)` | `max_rel` | limiter | 0 / 9.2e-4 | kept |
| :2000 cap | `MIN(10, slope/floor)` | `min_rel` | limiter | 0 / 1.5e-3 | kept: never above 10 |
| :2066 | `LOG(MAX(1, tqv))` | `max_rel` | limiter | 2.1e-5 (3 columns of `rh_thresholds_klev1`, tqv = 1 and its neighbours) / 2.2e-5 | kept: logarithm >= 0 |
| :2080 | `MIN(0.30119, MAX(1.008e-3, path))` | `min_rel(max_rel)` | limiter | 0 / 2.4e-5 | kept: cloud factor stays in (0, 1) |
| :2070-2071 | `MERGE(.., .., tqv > 15)` twice | one weight `step_rel(tqv - 15, tqv + 15, w)` blends the two products | comparison | 1.7e-4 / 1.7e-4 | none broken |

Largest gap over all limiter sites in the bank: see `gaps_D4_11933346.log` (absolute: 4.3e-3 W/m2 of net longwave
flux, 4.0e-5 K/day; regime switch 8.1e-3 W/m2, 2.7e-3 K/day). A weak direct beam loses at
most 4/27 of the 1 % band per maximum: 0.15 % of the total, 0.30 % where the diffuse part is also within 1 % of the floor
0.1. The slope factor multiplies that by up to 9: at most -1.3 % of the surface shortwave, -2.6 % near the floor
(`test_weak_direct_beam_on_a_slope_facing_a_low_sun` holds all four bounds). Column energy: heating times heat capacity still equals
the flux difference (test).

Zenith kernels: no smoothed switch (vote S4, 3:0). Their selections (:272 and :382 sun-up test, :273 and :383 floor 1e-3,
:404 floor 0.05, :694 slope cosine < 1e-3, :715 shading) depend on latitude, longitude, slope and calendar only, never on
the model state (RULE 5, "out of scope"); the same reading as the daylight mask of the ICON Cariolle port. Derivatives
with respect to latitude, longitude, slope angles and solar irradiance are finite in the 48 columns of the banked geometry
(`heat_izenith4_slope3`: both poles, equator, date line), for izenith 3 and 4 on 21 June at the hours of the test, dark
columns included; at the poles this needs `safe_sqrt` for `SQRT(1 - sin(lat)**2)` (derivative of the root set to
0 where the root is 0), and the test shows that ICON's plain `SQRT` gives NaN exactly there.

## Fixture design (`fixtures.py`; votes D5-D7, D11, D13, D14, F1, F3, G2-G4)

All inputs are synthetic and seeded. One block (`nblks_c = 1`, `npromz_c = kbdim`). ICON's constants are read back
from the compiled library and banked as `const_*` (pi, rpi, rad2deg, grav 9.80665, stbo 5.6704e-8,
cvd 717.5999999999999, cvv 1407.95, cosmu0_dark -1e-9). `pcd = cvd`, `pcv = cvv` as at ICON's call site
(mo_nh_interface_nwp.f90:1911-1912).

radheat, 14 cases, one call each, 32 columns x 24 layers: `rh_tiles` (call site :1896, 3 land tiles + 3 water
tiles), `rh_tiles_calc_trsolclr` and `rh_tiles_calc_trsolclr_absent` (clear-sky transmissivity parameterised at
:2100), `rh_tiles_slope1`, `rh_tiles_slope3` (slope and shading factors), `rh_onetile_lists`,
`rh_onetile_lists_slope1` (one tile with tile fields), `rh_minimal` (call site :1985), `rh_minimal_noflux`
(the four net-flux outputs absent), `rh_no_nh_corr_absent`, `rh_no_nh_corr_false` (see hazard H1),
`rh_thresholds_klev1` (one layer; column water vapour exactly 15, 10 and 1 kg/m2 and the neighbouring float on
each side, checked in float64 by the generator; these nine columns have a surface temperature change of
-3.5 K so that the longwave correction, which carries the `tqv > 15` switch, is not zero), `rh_subrange` (`jcs = 3`, `jce = 30`), `nan_dry_column`
(zero water vapour). Columns: surface pressure 500-1040 hPa; column water vapour 0.2-72 kg/m2; cloud paths 0,
5e-4 ... 1.3 kg/m2; cos(zenith) 0, 1e-6 ... 1; surface transmissivity 0, 5e-4 ... 0.8; four columns built to hit
the 0.1 floor of the tile shortwave flux. Surface layout: land columns 0-17, lake 18-20, open water 21-28, sea ice
26-31; land tile 2 / 3 = every 2nd / 3rd land column.

Zenith, 18 cases, each a SEQUENCE of calls in its own process (O4), 48 columns with both poles, the equator and
the date line: `steps_*` (8 cases, 32 calls) for `pre_radiation_nwp_steps`, `heat_*` (10 cases, 52 calls) for
`pre_radiation_nwp`. Covered: every izenith 0-6 with and without `zsct`; single-column mode; first call, a
second call on the same day (saved solar constant), an interval across midnight, a first call across midnight
and across the year change 2024 (leap, day 366) -> 2025 (two evaluations averaged), `isolrad = 2`; a step ratio
of exactly 2.5 and times with fractional milliseconds; `islope_rad` 0, 1, 2, 3 with 24 and 7 horizon sectors.
Per sub-step, ICON's decoded (time, year, day of year, hour) is banked in `dgn_time` (NaN in the rows ICON does
not compute: sub-steps beyond `dgn_nsteps`, and the static zenith modes), with ICON's own sub-step count in
`dgn_nsteps`.

npz layout: `in_*` inputs, `set_*` settings (`set_absent`: OPTIONAL arguments not passed; `set_undefined`:
outputs ICON leaves undefined, not banked), `out_*` oracle outputs, `wrt_*` expected-written masks (`wrt_tiles` only where the tile outputs are passed), `dgn_*`
design diagnostics computed by the generator (NOT oracle output), `const_*`. Zenith arrays carry a leading call
axis. The generator refuses to write a case whose NaN pattern differs from the expected "ICON does not write
this element" mask, or (outside `nan_*` cases) whose written elements are not finite.

## Evidence

All logs are in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_radheat_zenith/` (`oracle_<job>.log`).

- The banked fixtures are the output of job 11922698 (commit a12655336b, node g006, `NO_BANK=1`):
  `RESULT fixtures 32 cases written` for each of the four builds, `ORACLE_JOB_DONE`.
- Coverage build vs oracle, same job: `RESULT compare BITWISE: 1792 arrays of 32 cases equal, 0 unexpected`.
- `-fdefault-real-8` control vs oracle: `RESULT compare-r8 BITWISE: 1789 arrays of 32 cases equal, 0 unexpected;
  3 expected-different arrays differ` — the three are `out_pflxsfcsw_t` of `rh_tiles_calc_trsolclr` (23 of 192
  elements, max relative difference 1.3e-9), `rh_tiles_calc_trsolclr_absent` (23, 6.6e-9) and
  `rh_thresholds_klev1` (21, 3.4e-9). This is rule T2: the exponent `0.15` at :2100 has no kind.
- Literal control (the extracted copy with that one token written `0.15_wp`, default flags) vs the
  `-fdefault-real-8` build: `RESULT compare BITWISE: 1792 arrays of 32 cases equal, 0 unexpected`. So that literal
  is the only kind-sensitive site the fixtures reach in the three routines; the banked oracle stays the unpatched
  ICON.
- The bank is reproduced from the committed tree: job 11922720 (commit b338db1eab, node g064; the bank was
  written on g006): the fourth comparison of its log, fresh oracle output vs `banked/`, is `RESULT compare
  BITWISE: 1792 arrays of 32 cases equal, 0 unexpected`, followed by `ORACLE_JOB_DONE`.
- The new gates can fail (run by hand with `run_oracle.py compare`, numpy only): an allow-listed case removed
  from both directories gives `MISSING expected-different arrays: 2 seen, 3 listed in fixtures.R8_DIFF`, exit 1
  (`planted_r8_missing_allowlisted_case.log`); identical directories under `--r8` give exit 1
  (`planted_r8_identical_dirs.log`); the missing-bank gate: job 11922744 at a12655336b (a pushed commit without
  banked files, run without `NO_BANK=1`) ends with `GATE FAILED: no banked fixtures in ...` and
  `ORACLE_JOB_FAILED` (`planted_missing_bank_11922744.log`, Slurm state FAILED).
- The compare gate can fail: comparing the bank with the `-fdefault-real-8` output WITHOUT the allow-list gives
  `RESULT compare FAILED: 1774 arrays of 32 cases equal, 3 unexpected`, exit status 1
  (`planted_compare_r8_no_allowlist.log`, first bank).
- Input labelling, checked on `rh_tiles` with exact identities in numpy (bitwise): `swflxall = ptrmsw*pi0`,
  `pflxsfcsw`, `pflxtoasw`, the seven `swflx_* = pi0*trsol_*`, `pdtdtradsw = (F(k)-F(k+1))*zconv` with
  `zconv = 1/(pmair*(pcd+(pcv-pcd)*pqv))` (the reciprocal first, then the product, as ICON :1950, :2231; a
  direct division can round differently), and unchanged `pflxsfclw`, `lwflx_up_sfc` where `ptsfc = ptsfctrad`. The 69 dummies of the wrapper are in
  the same order as the Python call and the 70 keywords of the call of radheat are `name=name` except `jg=1`,
  `lacc=.FALSE.`, `swflxall=` pointer (the wrapper has `nt`, which ICON has not, and lacks `jg`, `lacc`).
- Physical sanity of the bank: solar constant 1317.22 W/m2 on 20 June and 1409.10 around 1 January for
  `tsi_radt` 1361.371 (factors 0.968 and 1.035); cos(zenith) at the north pole on 20 June 0.3978 = sin(23.44 deg);
  the static modes return `tsi/4`, `tsi/pi`, `cos(lat)`, `cos(lat)/pi`, `cos(38 deg)`; date decoding 2024 day 366
  -> 2025 day 1 across the year change.
- History: job 11922640 (daf74c3e37) and job 11922652 (6f2756bbf0) produced the first bank; job 11922662
  (b400a21576, another node) reproduced it bitwise (three `RESULT compare BITWISE: 1777 arrays` lines: coverage
  build, literal control, fresh output vs bank; and the r8 line with 1774 equal and 3 expected differences). Review
  round 1 then changed the fixtures; `rebank_diff_b400a21576_vs_11922698.log`: 1759 arrays unchanged; changed only
  `rh_thresholds_klev1` (`in_ptsfc`, `in_ptsfc_t` and its five longwave outputs), `dgn_time` (unused rows NaN, used
  rows bitwise unchanged), `dgn_nsteps` added (18 cases), `wrt_tiles` removed from the three cases without tile
  outputs.
- Banked size: 1 180 584 bytes in 32 npz files (`banked/manifest.txt` lists their sha256), plus `manifest.txt`,
  `coverage.txt`, `census.txt`.
- Census of switch sides (`banked/census.txt`; from the inputs, the tile floor from the outputs): both sides of
  tqv > 15, tqv < 1, tqv > 10; all three regimes of the cloud-path clamp; surface transmissivity below and above
  1e-3; 3 cos(zenith) below and above 0.25; tile flux floor active (4-16 tile points per tile case) and inactive;
  all three operands of the slope `MAX` (:1999); angle ratio above and below 10; shaded and unshaded columns;
  zenith: dark columns (`cosmu0_dark`), the 0.05 floor, slope cosine zero and positive, shading 0 and 1.
- The bank is the result of ICON compiled at `-O0 -ffp-contract=off` (the convention of all oracles here), not
  of a production binary with contracted multiply-adds.

## UNCOVERED (not reached by any fixture; nothing here is "passing")

Line coverage of the three routines (gcov 10.2, `banked/coverage.txt`): 440 of 442 executable lines.
1. :1915 and :1924 — the two `finish()` aborts of radheat (missing optional arguments).
2. `izenith` outside 0..6 (the not-taken side of :439 and :722): ICON writes no zenith angle; the port will raise.
3. More than one block (the `kbdim` side of `ie = MERGE(kbdim, npromz_c, jb /= nblks_c)`, vote F2), and a last
   block shorter than `kbdim` (`npromz_c < kbdim`): the tail of the zenith outputs is not computed; it is zero
   for izenith 3/4 in `pre_radiation_nwp_steps`, which zeroes the whole array first (:238, :317), and untouched
   in every other case.
4. OpenACC-only lines (`#ifdef _OPENACC`) are not compiled.
5. The 365-day and 360-day calendars (vote D9); mtime runs with ICON's default, proleptic Gregorian.
6. radheat without the non-hydrostatic correction: the longwave outputs (hazard H1) are not banked.
7. The call order of hazard H2.
8. Sides of `MAX`/`MIN` that no fixture is known to reach: the 1e-3 side of `MAX(1.e-3_wp, trsolclr)` (:2117)
   when trsolclr is computed (needs an albedo near 1); the 1e-3 side of `MAX(1.e-3_wp, z_cosmu0)` at :383
   (izenith 4; the identical expression at :273, izenith 3, reaches it at both poles: output exactly 1e-3).
9. Ties other than tqv = 15: a horizon angle exactly equal to the solar elevation (:715), cos(zenith) exactly -1e-5
   (:272, :382), a slope cosine exactly 1e-3 (:694).
10. gcov reports further never-taken branches that are compiler-generated (allocation failure, array
    descriptors of optional arguments, routine exit); they are listed in `banked/coverage.txt`.
11. Port side: the operand order of `MAX` / `MIN` (T6) for NaN operands (vote C9), and slope outputs without the
    non-hydrostatic correction (`opt_nh_corr` false with `islope_rad >= 1`; ICON's two call sites pass `.TRUE.`): no
    fixture has them; the second is a unit test read off the source (:1959-1960, :2255-2256; vote S9).
12. Years before 1949 (T13), and calendars of the caller that are not proleptic Gregorian.
13. What the bank does not pin although the line runs. `port/pin_sweep.py` changes the numbers, comparisons, MAX, MIN,
    `where` and `|` written in the functions and constants of the two modules, one at a time (numbers by 1e-9 relative, then by up to a factor 10; integers
    by 1), and repeats the comparison with the 426 banked arrays: 460 changes, 75 of them not seen at the smallest size
    (jobs 11938002 to 11938007 at 7affcdc523); of the 385 seen, 103 are seen because the port refuses the change
    (shape, index or setting error). The 75, by group (line numbers of `icon_zenith.py`, "z", and
    `icon_radheat.py`, "r"):
    - FOUR ICON THRESHOLDS (9 changes). The slope cosine cut at 1e-3 (z109; ICON :694): any cut between -0.020 and 0.0039 gives the same
      bits. The sun-up test cos(zenith) > -1e-5 (z106; :272, :382): any value between -2.9e-4 and -6.2e-17 does. The floor 1e-5 of
      cos(zenith) in the slope ratio (r139, r259; :2000): 1e-6 to 1e-4, and no floor at all, do; with ICON's own slope cosine (0 or at least
      1e-3) it cannot be seen, because the ratio is then 0 or above the cap of 10. The cap `MIN(nhori-1, .)` of the horizon sector
      (z285; :709): one banked column reaches it (7 sectors of 51 degrees end at 357) and its mask is 1 with and without the cap.
      The port's values agree with the Fortran by reading; `test_selections_that_no_fixture_pins` checks the first three 1 % on either side
      and the cap at 356 and 359 degrees, with ICON's literals (votes R8, R9, R11). That is a reading of the source, not oracle evidence.
    - Ties (3): `>` against `>=` at z199, `<` against `<=` at z351, `>` against `>=` at z292. Item 9.
    - Numbers that only select an integer or a sector (7): 360 degrees (z92) and the 4 years of the leap cycle (z182) in one direction,
      the wrap `+ 2 pi` of a negative azimuth and its test `< 0` (z283). A change of 1e-3 (0.1 for the zero) is not seen, 10 % (1) is; the tie at 0 is never seen.
    - `NINT` (z156, 7): the tie 0.5 is pinned from above (ratio 2.5 gives 3), not from below, and no ratio is negative. The unit test
      of `icon_zenith_substeps` pins the lower side (ratios 2.4999999999999996 and 0.49999999999999994); a negative ratio cannot occur.
    - ICON's SAVE state (3: z260, z337, z338): computing the solar constant again instead of reading the saved one gives the same bits,
      because no case changes `tsi_radt` within a day (vote G1, hazard H6). `test_solar_constant_is_computed_once_per_day` checks the
      saved solar constant and the saved day, read off the source (votes R13, R14).
    - Same result by construction (19): declination and equation of time of the same day computed again (z255-z257; 3); the saved day is
      the present day either way (z252, z338; 2); start day +-1 instead of 0 before the first call (z145, z149; 4); the guards `max(n, 1)`
      of divisions whose result is replaced when n = 0, and `n > 1` for `n > 0` where n = 1 gives the same number (z241, z267, z268; 7);
      `1.0 * t` for `t` (z173; 1); index 0 of an axis of length 1 (z289; 2).
    - `max(n, 1)` against `max(n, 2)` in the mean of izenith 4 (z267; 1): no banked column with exactly one sunlit sub-step rises above
      the floor 0.05. The same test compares the mean over one sub-step with the instantaneous cosine.
    - Not ICON's hard form (26, all in `icon_radheat.py`): the smooth branches and `width == 0` tests (r166-r179, r237; 20), which settings
      are accepted (r292, r299; 4), and the factor 1 of the slope outputs without the non-hydrostatic correction (r308; 2; item 11).
    Not part of the sweep but found with it (job 11937175): whether the solar constant of izenith 1 is `tsi * rpi` (:214) or `tsi / pi` (:577)
    gives the same bits at 1361.371 W/m2, the only irradiance banked for it.
    Left out of the sweep: arithmetic operators, `ICON_RADHEAT_HARD_LIMIT`, `validate_config`, the contract and spec dictionaries, and the
    smooth helpers of `core/smooth.py`, which the hard form does not call.
    The two unit tests can fail: 16 of 16 planted changes at these sites are caught (job 11937697, `mutants_R3.py`).

## Hazards of the source (recorded, not repaired)

- H1 `opt_nh_corr` absent or `.FALSE.`: `zflxlw` is never assigned (the copy at :1989-1991 is commented out), so
  `pdtdtradlw`, `pflxsfclw`, `pflxtoalw` are uninitialised memory. Both ICON call sites pass `.TRUE.`. The two
  fixtures of this path bank only what ICON defines (shortwave heating, net shortwave fluxes, `swflxall`).
- H2 `pre_radiation_nwp_steps` assigns the SAVE variable `zsct_save` only when `zsct` is present; a call without
  `zsct` followed by a call with `zsct` on the same day returns a never-assigned value. ICON's only call site
  always passes `zsct`. Not built (vote D15).
- H3 `islope_rad = 2` ("option was removed", mo_radiation_config.f90:61). An NWP run cannot reach it:
  `mo_nml_crosscheck.f90:586-588` stops with "islope_rad = 2 was removed, use islope_rad = 3 instead" (an earlier
  version of this file said the namelist does not reject it; codex, review B1). The routines still accept it:
  `pre_radiation_nwp` writes neither `cosmu0_slp` nor `shading_mask` (`heat_izenith4_slope2`, and
  `heat_static` for izenith other than 4), which radheat would then read.
- H4 the kind-less exponent of rule T2.
- H6 the zenith routines key the saved solar constant on the day of year only. If `tsi_radt` changed within a
  day while `isolrad /= 2`, they would return the stale value. ICON changes `tsi_radt` during a run only for
  `isolrad = 2` (mo_nwp_rad_interface.f90:219-241; otherwise once in mo_nwp_phy_init.f90:1021-1100), so this is
  unreachable there; no fixture banks it (vote G1). The state is observable all the same: an interval across
  midnight returns the solar constant of the new day only (`steps_izenith4_day`, call 4), not a mean.
- H5 zero column water vapour at night gives 0/0 inside `MAX(0.02_wp, .)` at :2100; in the compiled ICON no
  non-finite value reaches a written output (`nan_dry_column`: `nonfinite_written=0`).

## Votes (author Claude / GLM glm-5.4 / codex; majority wins)

Prompts and answers: `icon_port_jobs/scope2/nwp_radheat_zenith/vote_A_body.md`, `vote_A_glm.out`,
`vote_A_codex.out` (job 11922617), `vote_A2_body.md`, `vote_A2_glm.out`, `vote_A2_codex.out` (job 11922621),
`vote_A3_glm.out`, `vote_A3_codex.out` (job 11922694; G2-G6: codex's vote is its own review finding),
`vote_A4_body.md`, `vote_A4_glm.out`, `vote_A4_codex.out` (job 11922781; details chosen while building, voted
at the end).

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| D1 | routine table: port radheat + two zenith routines; RRTM driver routines not applicable (a) / also an oracle for gas_profile (b) | a | a | a | a |
| D2 | build the zenith oracle now, whatever the coordinator decides about a second solar geometry (a) / radheat only (b) | a | a | a | a |
| D3 | fixtures reach the tile branches and bank the tile outputs (a) / no tile fixtures (b) | a | a | a | a |
| D4 | verbatim spans + real ICON constants/config + real libmtime + storage stubs (a) / hand-written date stub (b) | a | a | a | a |
| D5 | zenith cases = call sequences, one fresh process each (a) / one process (b) / single calls (c) | a | a | a | a |
| D6 | prefill of unwritten outputs: zeros (a) / zeros for the six fields ICON zeroes, NaN elsewhere, mask asserted (b) / drop (c) | b | b | b | b |
| D7 | `opt_nh_corr` off: two cases banking only the defined outputs (a) / no case (b) | a | a | b | a |
| D8 | r8 control with an explicit must-differ list plus the literal control build (a) / report only (b) | a | a | a | a |
| D9 | proleptic Gregorian calendar only (a) / one case per calendar (b) | a | a | b | a |
| D10 | bank ICON's date decoding per sub-step from byte-copied lines (a) / outputs only (b) | a | a | a | a |
| D11 | sizes 32 x 24 (+ one klev = 1 threshold case), 48 zenith columns, one block (a) / other (b) | a | a | b | a |
| D12 | invalid izenith, finish aborts, OpenACC lines: UNCOVERED (a) / invalid-izenith case (b) | a | a | a | a |
| D13 | one designated dry-column case (a) / none (b) | a | a | a | a |
| D14 | step ratio exactly 2.5 and fractional milliseconds (a) / not needed (b) | a | a | a | a |
| D15 | hazard H2 sequence not built (a) / built (b) | a | a | a | a |
| F1 | add a `jcs = 3, jce = kbdim-2` radheat case (a) / not (b) | a | b | a | a |
| F2 | add a two-block zenith case (a) / one block everywhere (b) | b | b | a | b |
| F3 | one `pre_radiation_nwp` case with `islope_rad = 2`, radheat with 0/1/3 only (a) / none (b) | a | a | b | a |
| G1 | bank a same-day change of `tsi_radt` with `isolrad = 1` (stale saved value) (a) / hazard in prose only (b) | a | b | b | b |
| G2 | bank ICON's sub-step count and NaN the decode rows ICON does not compute (a) / leave (b) | a | a | a | a |
| G3 | threshold columns get a non-zero surface temperature change (a) / leave (b) | a | a | a | a |
| G4 | `wrt_tiles` only when the tile outputs are passed (a) / leave (b) | a | a | a | a |
| G5 | the r8 gate fails if an allow-listed array was never seen (a) / leave (b) | a | a | a | a |
| G6 | a missing bank fails the job unless `NO_BANK=1` (a) / leave (b) | a | a | a | a |
| U1 | synthetic input ranges, surface layout, dates, seeds as in `fixtures.py`: keep (a) / change (b) | a | a | a | a |
| U2 | npz layout (`in_/set_/out_/wrt_/dgn_/const_`, call axis, decoding for up to 6 sub-steps): keep (a) / change (b) | a | a | a | a |
| U3 | the numpy census of switch sides, banked and labelled as not oracle output: keep (a) / change (b) | a | a | a | a |
| U4 | libmtime C sources with `-std=gnu99 -O0 -fPIC`, its Fortran bindings with ICON's flags: keep (a) / change (b) | a | a | a | a |
| U5 | libiconmath and fortran-support read from the clones of the earlier oracles, pin- and clean-checked: keep (a) / change (b) | a | a | a | a |

Stage B (2026-12-23; `vote_B_body.md`, `vote_B_glm.out`, `vote_B_codex.out` job 11922837) and its closing votes
(C items: `review_B1_codex.out` job 11922898, `vote_C_glm.out`):

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| B1 | flat module `radiation/icon_radheat.py` (a) / sub-package (b) | a | a | a | a |
| B2 | zenith routines ported ICON-exact in their own module while the coordinator item is open (a) / not ported (b) | a | a | a | a |
| B3 | per-tile outputs left out, banked arrays reported NOT COMPARED (a) / ported as a separate function (b) | a | a | a | a |
| B4 | `sigma_sb_icon` after `sigma_sb` (a) / in the ICON block after `Omega_icon` (b) / kernel argument (c) | a | b | b | b |
| B5 | repo-style argument names, ICON's in the docstring (a) / ICON's names (b) | a | a | a | a |
| B6 | `nh_corr` static; False returns `None` for what ICON leaves undefined (a) / raise (b) | a | a | a | a |
| B7 | column sums in ICON's order (a) / repo `column_water_vapor` (b) | a | a | a | a |
| B8 | unwritten outputs `None` (a) / zeros (b) | a | a | a | a |
| B9 | every given column computed (a) / `jcs`, `jce` arguments (b) | a | a | a | a |
| B10 | module-level libm hooks (a) / `core.transcendentals` (b) | a | a | a | a |
| B11 | rounding-class one-site mutants (a) / gross mutants (b) | a | a | a | a |
| B12 | explicit SAVE carry, traced calendar (a) / Python `if` (b) | a | a | a | a |
| B13 | date decoding not ported, checked helpers for the times (a) / Gregorian decode (b) | a | a | a | a |
| B14 | zenith settings as required keywords (a) / a config with namelist defaults (b) | a | a | a | a |
| B15 | outputs unwritten for `islope_rad = 2` are `None` (a) / raise (b) | a | a | a | a |
| B16 | single-column centre as a helper (a) / kernel flag (b) | a | a | a | a |
| C1 | `islope_rad` outside 0-3 raises (a) / no check (b) | a | a | a | a |
| C2 | keep the routine-level behaviour for `islope_rad = 2` although the namelist check stops it (a) / raise (b) | a | a | a | a |
| C3 | never-assigned SAVE reals start as NaN (a) / zeros (b) | a | a | a | a |
| C4 | a missing input raises and is named (a) / no check (b) | a | a | a | a |
| C5 | unrolled sub-step loop (a) / `lax.scan` (b) | a | a | a | a |
| C6 | `sw_clr_sfc` returned when its input is given, net fluxes always (a) / flags (b) | a | a | a | a |
| C7 | one oracle test file for both modules (a) / two (b) | a | a | a | a |
| C8 | helper functions public (a) / underscore-private (b) | a | a | b | a |
| C9 | NaN operand order recorded UNCOVERED (a) / NaN fixtures (b) | a | a | a | a |

Stage C (2026-12-24; `vote_C_body.md`, `vote_C_glm.out`, `vote_C_codex.out` job 11931960):

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| S1 | two width fields with the family names, both 0.01, passed as `config` (a) / one field per site (b) | a | a | a | a |
| S2 | `tqv > 15`: blend the two products (a) / blend coefficient and exponent (b: 23 % above both regimes in mid-band) | a | a | a | a |
| S3 | the two limiters of the slope ratio (solar geometry only) smooth like the others (a) / exact (b) | a | a | b | a |
| S4 | zenith selections exact, derivatives finite and tested (a) / smooth with widths (b) | a | a | a | a |
| S5 | fit coefficients stay module constants, config holds the widths only (a) / tunable fields (b) | a | a | a | a |
| S6 | gap normalised by the output's maximum over the case, tolerances of the other ports (a) / other (b) | a | a | a | a |
| S7 | synthetic probe columns, one per operand pair, labelled as not oracle output (a) / banked columns only (b) | a | a | a | a |
| S8 | width range: common check plus limiter < 2 (a) / common check only (b) | a | a | a | a |
| S9 | slope outputs without `opt_nh_corr`: unit test read off the source plus UNCOVERED (a) / new fixture (b) | a | a | a | a |
| S10 | stage C tests in a new file (a) / existing file (b) | a | a | a | a |

Details chosen while building stage C (`vote_C2_body.md`, `vote_C2_glm.out`, `vote_C2_codex.out` job 11932302):

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| T1 | poles: `safe_sqrt`, derivative of the root 0 where the root is 0 (a) / `cos(lat)`, not bitwise (b) / leave the NaN (c) | a | a | a | a |
| T2 | surface interface of the decay written as 1 (a) / `safe_sqrt` over the column (b) | a | a | a | a |
| T3 | no guard for the empty mean of dark columns, a test pins the finite derivative (a) / guard anyway (b) | a | a | a | a |
| T4 | the probe columns' base values and offsets as in `port/smooth_gaps.py` (a) / change (b) | a | a | a | a |
| T5 | gradient test per switch: `check_grads` eps 1e-7, atol 1e-6, rtol 1e-3 (cloud-cover port), and smooth minus hard derivative > 1e-3 relative (smallest measured 5.0e-3) (a) / change (b) | a | a | a | a |
| T6 | zenith `check_grads` eps 1e-6, atol = rtol = 1e-6 at sunlit columns (a) / change (b) | a | a | a | a |
| T7 | energy closure 1e-12 of the largest flux; eager vs jit rtol 1e-9 (a) / change (b); codex asked for a scale per column: done | a | a | a | a |
| T8 | registered in `SPEC_MODULES` with both widths `excluded` (a) / not registered (b) | a | a | a | a |

Final review (2026-12-24; Claude = author of the fixes; GLM's votes in `review_D2_glm.out`, codex's in `review_D2_codex.out`, S15 in
`review_D3_codex.out`):

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| S11 | `MAX(floored q, diffuse)` at the default: diffuse + one-sided positive part (a) / two-sided C1 MAX, consequence documented (b) | a | a | a | a |
| S12 | probe column of that switch at angle ratio 9, the 0.1-floor probe on the side with a beam, plus the 1.3 % bound as a test (a) / probes unchanged (b) | a | a | a | a |
| S13 | layers without thickness: required positive mass, documented (a) / `safe_sqrt` over the column (b) | a | a | a | a |
| S14 | the day of year is cast to the dtype of the carry (a) / another dtype raises (b) | a | a | a | a |
| S15 | the floor `MAX(q, 0.1)` of the same expression one-sided too, so that q = diffuse near 0.1 has no beam either (a) / two-sided, slope factor 1.0098 there, documented (b) | a | a | a | a |

After the independent audit (stage E, 2026-12-24; `vote_R_body.md`, `vote_R_glm.out`, `vote_R_codex.out` job 11937201; measured values:
job 11937136, `margins.py`). R1-R7 are acceptance numbers and synthetic inputs of `test_icon_radheat_zenith_smooth.py` that had been in the
file since 25997fc7d1, e18830c458 and later WITHOUT a vote; the audit found three of them, the rest is from reading the whole file again:

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| R1 | cos(zenith) = cos(latitude) at equinox noon, rtol 1e-14 (measured 0): keep (a) / change (b) | a | a | a | a |
| R2 | pole on 21 June: 23.44 degrees within 0.1 (measured 23.4521), solar constant / TSI in 0.965-0.970 (0.96744): keep (a) / change (b) | a | a | a | a |
| R3 | unshaded factor 1 with rtol 1e-15 (measured 0): keep (a) / change (b) | a | a | a | a |
| R4 | `lax.scan` vs call by call, rtol 1e-12, atol 1e-15 (measured 1.2e-14 relative): keep (a) / change (b) | a | a | a | a |
| R5 | weak beam: loss >= -1e-15 (measured >= 0), largest loss 0.95-1 of the stated bound (0.979-0.993), equal to the hard form from total = 1.0101 max(diffuse, 0.1) (1.01005): keep (a) / change (b) | a | a | a | a |
| R6 | columns of the zenith `check_grads` (cos(zenith) > 0.3, slope cosine > 0.1, latitude below 1.4 rad, at least 5; measured 12), longwave flux difference > 1 W/m2 in the closure test (174-199), at least 3 solar constants in the scan test, guard 1e-300 in the normalisation: keep (a) / change (b) | a | a | a | a |
| R7 | synthetic latitudes, days, hours, overcast columns and weak-beam grid of the direct unit tests: keep (a) / change (b) | a | a | a | a |
| R8 | the four unpinned thresholds: UNCOVERED only (a) / new oracle columns and a new bank (b) / UNCOVERED plus a unit test read off the source, as S9 (c) | c | c | c | c |
| R9 | numbers of that test, 1 % on either side, exact equality: keep (a) / change (b); codex: add a solar elevation of 21 degrees next to 10 and 30 against the horizon of 20; Claude changed from a to b, done | b | a | b | b |

Second batch, after the first review of these answers (`vote_R2_body.md`, `vote_R2_glm.out`, `vote_R2_codex.out` job 11937700):

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| R10 | the numbers and synthetic inputs of the two test files that no earlier vote named: the six sub-step ratios, the mid-point example (100 s, 360 s, 3), the refused settings, the 4 x 2 arrays of the report test, the pinned counts (426 / 101 / 22 / 276; 14, 12, 10 for the mutants), atol 1e-18 (radheat) and 1e-15 (zenith) of eager vs jit, seed 0 of the random cotangent: keep (a) / change (b) | a | a | a | a |
| R11 | last horizon sector: sun at 356 and 359 degrees, on both sides of 357, each with elevations 10, 21, 30 (a) / 359 only (b) | a | a | a | a |
| R12 | the sweep script is committed as `port/pin_sweep.py` (a) / stays in the log directory (b) | a | a | a | a |
| R13 | the changes the bank does not see: listed by group (a) / listed, and a unit test read off the source for the saved solar constant and the mean over one sub-step (b) | b | b | b | b |
| R14 | numbers of that test: days 172 and 173, 1361 and 1000 W/m2, next day 0.7-0.8 of the first value (1000/1361 = 0.735), three columns at 12 UTC, rtol 1e-14: keep (a) / change (b) | a | a | a | a |

Third batch, after round 2 of that review (`vote_R3_body.md`, `vote_R3_glm.out`, `vote_R3_codex.out` job 11937900):

| id | decision | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| R15 | the smoothing widths a test expects to be refused, -0.1, 2.0 and NaN (range: vote S8), and the count of 15 cases in the gap table: keep (a) / change (b) | a | a | a | a |
| R16 | `port/pin_sweep.py` needs the pinned number of arrays (194 + 232), counts only ValueError, TypeError and IndexError as a refusal, gives a replaced operand the shape of the selection, prints the number of refusals (a) / as it was (b) | a | a | a | a |

The text of R13 said that 30 of the 75 changes cannot touch the hard form; counted from the logs it is 26.

S2: the vote text said the two regimes differ by 1e-4 relative at 15 kg/m2; computed exactly it is 2.3e-4 (0.238642
against 0.238587). The 23 % of option b is confirmed. codex on S3 (dissent): both operands are prescribed solar geometry, which RULE 5 excludes. The majority: the kernel
cannot know where its array arguments come from, and the hard limit is reachable.

Voters' remarks acted on. codex D10: the decode spans are :326-339 and :608-621 (my first numbers were off by
one line and cut the hour expression; checked with sha256: the izenith 3 copy :245-258 is identical to
:326-339). codex D6: `islope_rad = 2` leaves both slope outputs unwritten even for izenith 4 (the expected-written
mask says so; `heat_izenith4_slope2` confirms it). GLM D8: the must-differ arrays need sunlit columns (21-23 elements differ in each).
codex D7 (dissent): "executing undefined longwave reads compromises the oracle" — measured instead: the two
cases are bitwise equal between the oracle, coverage and literal builds on every banked array, so the undefined
values do not leak into what is banked. codex D12: an invalid izenith still executes the final slope
assignments of `pre_radiation_nwp` (:750-751); wording of UNCOVERED item 2 says "no zenith angle" accordingly.

## Review record

### Round 1 — commit b400a21576: codex FIX (job 11922669, `review_A1_codex.out`), GLM FIX (`review_A1_glm.out`)

| who | finding | disposition |
|---|---|---|
| codex 1 | the two `rh_no_nh_corr_*` cases execute undefined longwave arithmetic | kept (vote D7, 2:1). Read off the code: the banked arrays of these cases depend on `zflxsw` only. Measured: they are bitwise equal between the oracle, coverage and literal builds and on two nodes |
| codex 2 | `wrt_tiles` banked true for cases without tile outputs | fixed (G4) |
| codex 3 | the tqv = 15 column had `ptsfc = ptsfctrad`, hiding the strict `>` | fixed (G3) |
| codex 4 | decode rows banked for sub-steps ICON does not run | fixed (G2): NaN rows, `dgn_nsteps` from ICON's line :322 |
| codex 5 | the r8 gate does not notice a missing allow-listed array | fixed (G5) |
| codex 6 | a missing bank passes | fixed (G6) |
| codex 7 | `SQRT` is an inline `sqrtsd`, not a libm call | confirmed (5 `sqrtsd`, no `sqrt` relocation); rule T16 |
| codex 8 | a short last block is not covered and not listed | UNCOVERED item 3 |
| GLM 1a | `swflxall` is assigned as a whole array, so the mask "jcs:jce" is wrong | refuted: :1976-1984 loops `jc = jcs, jce`; `rh_subrange` keeps the NaN prefill outside the range (the generator would have refused the case) |
| GLM 1b | the finite check can abort on the undefined longwave outputs | refuted: `run_oracle.py` skips the check for, and does not bank, the outputs of `UNDEFINED_LW` |
| GLM 2 | `dflxsw_o_dalb`, `trsolclr` are in no mask | refuted: they are local variables of radheat, not arguments; only arguments can be banked without editing ICON's code |
| GLM 3 | no fixture changes `tsi_radt` within a day, a stateless port would pass | vote G1 = b (hazard H6); the state is observable in `steps_izenith4_day` call 4. Loop bound: G2 |
| GLM 4 | the bank is the specification of this -O0 build, not of production | stated under Evidence |
| GLM 5 | "69 dummies, 70 keywords" | explained under Evidence (`nt`; `jg`, `lacc`) |

### Round 2 — commit b338db1eab: codex FIX (job 11922727, `review_A2_codex.out`), documentation only

codex: "Round-1 findings 2-7 are resolved. `oracle_nsteps` receives the same increments as ICON, the maximum is
six banked rows, and unused rows remain NaN. Both gates fail closed for the intended cases. Job 11922720 passes
all four comparisons." Its five remaining findings were all in this file and are corrected here: the tail of a
short last block is zero, not unwritten, for izenith 3/4 in `pre_radiation_nwp_steps` (UNCOVERED item 3); the
heating identity multiplies by the reciprocal `zconv`, as the check did (Evidence); the HANDOFF now says to
compare radheat on the columns `jcs..jce` only; job 11922662 printed three plain BITWISE lines and the r8 line,
not four; the job id of the bank verification is filled in. codex keeps its objection to vote D7 ("an
explicitly accepted undefined-arithmetic risk": agreement across builds shows reproducibility, not defined
Fortran behaviour); the vote stands 2:1 and the longwave outputs of those two cases stay out of the bank.

### Round 3 — commit 2e2996e999: codex FIX (job 11922749, one sentence), GLM SHIP (`review_A2_glm.out`)

codex: the HANDOFF sentence on what to compare for the zenith cases did not cover `out_zsct`, which has no
`wrt_*` mask (corrected: compare it where `set_with_zsct` is true). GLM, on the code of b338db1eab with the
documentation of 2e2996e999: "All five round-1 points are satisfactorily closed ... Nothing remains wrong or
misleading for a bitwise port comparison on this bank." VERDICT: SHIP.

### Round 4 — commit 1b38c11a8b: codex SHIP (job 11922763, `review_A4_codex.out`), GLM SHIP (`review_A4_glm.out`)

Both reviewers answer SHIP on 1b38c11a8b (GLM was given the full context again; it keeps no memory between
calls). GLM's one remark, not blocking: the generator takes "finite" as the sign that ICON wrote `zsct`; a
legitimately non-finite solar constant would stop the generator instead of being banked (fail-closed).
The commits after 1b38c11a8b only add this record and the closing votes U1-U5 to this file.

### Stage B, round 1 — commit 90ab729c80: codex FIX (job 11922898, `review_B1_codex.out`)

| finding | disposition |
|---|---|
| NaN pressure gradient at the surface interface (`SQRT(0)`) | fixed in 0a82e62a06: the exponential is written as 1 there; still bitwise |
| NaN gradients in dark columns of the zenith kernels (`SQRT(0)` of an empty mean) | refuted for the dark columns: with ICON's plain `sqrt` their derivatives are finite, because the infinite factor only reaches the constant start value of the sum (job 11932146, where the planted plain `sqrt` did not produce a NaN for izenith 3); the guard first added there was removed again and a test pins it. The poles, which the finding did not name, do give NaN through `SQRT(1 - sin(lat)**2)`: `safe_sqrt` there, still bitwise; `test_zenith_pole_guard_is_needed` |
| the comparison sliced before it checked the shape | fixed; unit test with planted shapes and dtype |
| UNWRITTEN-OK without looking at the bank | fixed: the banked field must hold its NaN prefill; unit test |
| no case with slope outputs and without `opt_nh_corr` | vote S9: unit test read off the source, UNCOVERED item 11 |
| H3 said the namelist accepts `islope_rad = 2` | corrected |
| docstrings must say that bitwise needs the glibc hooks and the XLA flags | done |

Round 2 — commit 0a82e62a06: codex "All five implementation findings are closed on static inspection. ... HARD PORT:
SHIP" (job 11931960, `vote_C_codex.out`). Jobs on that commit: 11931957 (426 of 426 arrays bitwise), 11931958 (15 passed).
GLM on the hard port and the smooth forms (whole code of 6e836730b6 and the Fortran, `review_B2_glm_prompt.md`, answer
`review_B2_glm.out`): no defects in the port, the derivatives or the smooth forms; "HARD PORT: SHIP", "SMOOTH FORMS: SHIP". It
did not see the two overcast findings of codex below. Its two remarks: the MAX nesting and operand order rest on the object
file (T6; NaN inputs are UNCOVERED item 11), and `lslope_aspect = .TRUE.` (:664) has no counterpart (a local variable that
ICON never reads: `grep -n lslope_aspect` finds the declaration and this assignment only).

### Stage C — commit d6d66e6d42: codex, static look at the smooth forms and tests (job 11932302): "No substantive smooth-form
defect or inherently unfailable test found"; its two remarks (the step ends at 15.303, not 15.3; closure per column) are
done in c9a08e9a22. Planted mutants of the smooth default: `RESULT mutants: 10 of 10 caught` (job 11932335 at
c9a08e9a22, script `mutants_C.py` in the log directory). The final review is stage D.

### Stage D (final review, new reviewer-side agent), round 1 — commit 908889688d: codex FIX (job 11933141, `review_D1_codex.out`)

Verification set at that commit: 11933136 (426 of 426 bitwise), 11933137 (`119 passed`), 11933138 (`15381 passed, 4
skipped`), 11933139 (`1 failed, 149 passed`, the failure of main), 11933140 (CI lint selection `All checks passed!`).

| finding | disposition |
|---|---|
| RISK: the two-sided smooth MAX gives an overcast column (all radiation diffuse) a direct beam of 0.25 %; at the angle ratio 10 the slope factor becomes 1.0224 instead of 1 | confirmed by hand and by the planted mutant `two_sided_solrad`; fixed in e18830c458 with a one-sided form (vote S11): exactly 1 there, tested, and the largest change over the band is measured (-1.3 %) |
| BUG: with an int64 calendar the zenith carries change dtype, `lax.scan` refuses them | confirmed by the planted mutants `carry_dtype_*`; fixed in e18830c458 (vote S14), scan test with int32 and int64 days |
| RISK: a layer without thickness above the surface has an infinite pressure derivative | true and outside the domain: the same layer divides by zero mass in ICON. The requirement is now in the docstring of `icon_radheat` and in T16 (vote S13) |
| NIT: "84 calls" for the sub-step count; "every banked column" for the zenith derivatives; the evidence list ignored later edits of a docstring and of the JSON file | all three corrected |

Round 2 — commit e34a34239b: codex FIX (job 11933272, `review_D2_codex.out`); it votes a on S11-S14.
Verification set at that commit: 11933265 (426 of 426 bitwise), 11933266 (`123 passed`), 11933267 (`15381 passed, 4
skipped`), 11933268 (`1 failed, 149 passed`, the failure of main), 11933271 (`RESULT mutants: 13 of 13 caught`).

| finding | disposition |
|---|---|
| BUG: with q = diffuse = 0.1 the smooth FLOOR is 0.10025, so the one-sided part still sees a beam: slope factor 1.0098 at the angle ratio 10 where ICON gives 1 | confirmed by hand; the floor is one-sided too (vote S15), the test has columns at 0.1 and 0.1003, the largest loss where both bands meet is measured (-2.6 %) |
| NIT: the cloud path of the longwave correction is the path BELOW the interface, the docstrings said above | corrected (three places); the arithmetic follows :2054-2061 |
| NIT: a test docstring still said "smooth MAX never below its operands" | corrected |

Round 3 — commit 32bb2718fe: codex FIX, documentation only (job 11933407, `review_D3_codex.out`): "All previous findings are
closed. The composite is C1 ... No further blocking implementation issue found"; it votes a on S15.

| finding | disposition |
|---|---|
| RISK: the stated loss of a weak beam, 0.15 % of the total, holds for one maximum; where both bands meet it is 0.295 % | confirmed (short script and the test); docstring and this file give both bounds |
| NIT: the total can fall slightly below ICON's floor 0.1 | recorded in the switch table |
| NIT: the tolerance of the weak-beam test let a value past the stated bound pass | the test now asserts the four bounds themselves |

Round 4 — commit 3cb1957ce1: codex SHIP (job 11933447, `review_D4_codex.out`: "All three round 3 findings are closed ... No blocking
BUG or RISK"; one NIT, a line of more than 100 characters, as in the other ICON ports; CI's lint selection passes). GLM FIX
(`review_D2_glm.out`, whole code, Fortran and tests), for one finding that the measurement refutes; it votes a on S11-S15.
Verification set at that commit: 11933442 (426 of 426 bitwise), 11933443 (`124 passed`), 11933444 (`15381 passed, 4 skipped`),
11933445 (`1 failed, 149 passed`, the failure of main), 11933446 (CI lint selection `All checks passed!`); 11933406 at
32bb2718fe, same arithmetic: `RESULT mutants: 14 of 14 caught`.

| finding (GLM) | disposition |
|---|---|
| BUG: the gap test passes `--write`, so it may overwrite its own record and a second run cannot fail (0.4388 -> 0.4389 would survive) | refuted: `icon_gaps` (tests/atmosphere/conftest.py) appends a path in pytest's temporary directory, the stored table is only read. Measured with exactly that mutant, two runs in a row (job 11935056): `19 failed, 26 passed`, then `19 failed, 26 passed`; the only changed tracked file is the mutated source |
| NIT: `orbit_angle` accepts a non-integral year | the docstring says that year and day of year are integers; the caller's calendar supplies them |
| NIT: the gap is normalised by the maximum over the case, not per column | known and voted (S6); the table header says so |

Round 5 — commit d5aa4ca4b1 (records only): codex SHIP (job 11935092, `review_D5_codex.out`: "All recorded votes, verdicts and quoted job
results check out"); its two NITs, both on statements of this file, are corrected in the next commit.

Round 6 — commit 45783c15f5 (records only): codex SHIP (job 11935152, `review_D6_codex.out`), GLM SHIP (`review_D3_glm.out`). Verification
set at that commit: 11935147 (426 of 426 bitwise), 11935148 (`124 passed`), 11935149 (`15381 passed, 4 skipped`), 11935150 (`1 failed,
149 passed`), 11935151 (CI lint selection `All checks passed!`). codex's two NITs were not recorded then (found by the audit):

| finding | disposition |
|---|---|
| NIT: this file said that the answers "are recorded" in `verdicts.txt`, which did not exist yet | the sentence is removed; this round is recorded here |
| NIT: the red formula test was named `test_no_formula_reimpl[...]` | the name is `test_no_canonical_formula_reimpl[exner_potential_temperature]`, corrected under HANDOFF |

### Stage E (independent audit) — commit 45783c15f5: no defect in the port, the oracle, the smooth default or the tests; records failed

| finding | disposition |
|---|---|
| the pull request said that three tests of `test_param_collector.py` are red on `main` too; they were (82d235ac1b), but no longer since 778ac88244 (#3052) | corrected here and in the pull request: they are red on this branch only because its base is older. Audit jobs: 11935994 (`5aee8e3658: 4 failed, 61 passed`, the base; `fce314a316: 1 failed, 73 passed`, main at that time), 11936366 (this branch merged with fce314a316, not pushed: `1 failed, 3583 passed, 3210 skipped`, the formula test) |
| round 6 and its two NITs were not recorded | recorded above |
| acceptance tolerances of three tests never voted, "UNASKED: none" was wrong | votes R1-R7, for those and for the other numbers of the file that no vote had covered; no value changed |
| the values of the slope cut and of the sun-up test are not pinned by any fixture and not listed | true, and two more like them: a sweep over the constants and selections, UNCOVERED item 13, unit test (votes R8, R9) |

Review of these answers, round 1 — commit 510caa0c17: codex FIX (job 11937455, `review_R1_codex.out`: "No physics defect found"), GLM FIX
(`review_R1_glm.out`). Verification set at that commit: 11937449 (426 of 426 bitwise), 11937450 (`125 passed`), 11937451 (`15381 passed, 4
skipped`), 11937452 (`1 failed, 149 passed`), 11937453 (CI lint selection `All checks passed!`), 11937454 (`3 failed, 33 passed`, the
three collector tests of the old base).

| who | finding | disposition |
|---|---|---|
| codex RISK | synthetic inputs of the oracle test file have no vote, so "all VOTED" is not true | votes R10 (inputs, pinned counts, and two absolute tolerances and a seed of the smooth file) |
| codex RISK, GLM RISK | the sweep skipped sites (the year 1949, the tie 0.5 of `NINT`), 360 degrees is not pinned to 1, "the other coefficients are pinned" is too much | true. The hand-made sweep is replaced by one over the syntax tree (vote R12); item 13 lists every change it does not see, the pull request says what it covers |
| codex NIT | the sector test looks at 359 degrees only; the step of the slope angles is in radians | both corrected (vote R11) |
| codex NIT, GLM RISK | the table of the pull request quoted jobs at the previous head | the table is filled with the jobs at the final head |
| GLM BUG | the sun-up part of `test_selections_that_no_fixture_pins` omits the declination, so the test must be red | refuted. It uses `izenith = 3`, whose ICON branch (:257-262) has no declination: cos(zenith) = -cos(lat) cos(lon + hour/24 2 pi). Measured: `125 passed` at that head (11937450); unchanged control `1 passed`, 10 of 10 planted changes fail (11937447). GLM withdrew it (`vote_R2_glm.out`: "my R1 remark was wrong") |
| GLM NIT | the sector test does not pin the sector width | the bank does (`sector_width`: 1 array differs, job 11937175) |

Round 2 — commit 4d8d01c1f2: codex SHIP with four remarks (job 11937844, `review_R2_codex.out`: "All 75 misses reconcile exactly by group ... No physics
defect or merge-blocking evidence gap found"); the remarks were settled before GLM was asked, which therefore reviews the next head. Verification set at
that commit: 11937838 (426 of 426 bitwise), 11937839 (`126 passed`), 11937840 (`15381 passed, 4 skipped`), 11937841 (`1 failed, 149 passed`), 11937842
(CI lint selection `All checks passed!`), 11937843 (`3 failed, 33 passed`, the collector tests of the old base).

| who | finding | disposition |
|---|---|---|
| codex RISK | the sweep accepts an empty bank and counts any exception as seen | fixed (vote R16) and rerun: the same 75 changes are not seen; the six that were "seen" only through an `AttributeError` now change arrays (jobs 11938002 to 11938007) |
| codex NIT | "every" is too much: `ICON_RADHEAT_HARD_LIMIT`, `max_rel` / `min_rel` and chained comparisons are left out | item 13, the script and the pull request name what is left out; the two modules have no chained comparison |
| codex NIT | the run without glibc and flags was made at ff203c8089, not at the head | rerun at the final head |
| codex NIT | no vote names the refused widths -0.1 and NaN | vote R15 |

Round 3 — commit ee673e5ec0: codex SHIP with three remarks (job 11938085, `review_R3_codex.out`: "All four previous remarks are substantively resolved ... No
merge-blocking finding"), settled before GLM was asked. Jobs at that commit: 11938078 (426 of 426 bitwise), 11938083 (331 of 426 without glibc's functions
and flags), 11938079 (`126 passed`), 11938080 (`15381 passed, 4 skipped`), 11938081 (`1 failed, 149 passed`), 11938082 (CI lint selection `All checks passed!`), 11938084 (`3 failed, 33 passed`, the collector tests of the old base).

| who | finding | disposition |
|---|---|---|
| codex NIT | this file said ten `AttributeError` refusals in the first run of the sweep; it was six | corrected above |
| codex NIT | the pull request names the arithmetic operators as left out of the sweep, not the other exclusions | it names all of them now |
| codex NIT | `python -O` would skip the `assert` that refuses an incomplete bank | an explicit exit; planted: a bank with one file less stops the sweep (job 11938122) |

## Choices made in stage A

Every decision above is VOTED (table); the details chosen while building the harness (input ranges, file
layout, census, library build flags and locations) were put to the vote at the end (U1-U5, all 3:0 for keeping
them). UNASKED: none.
Stage B: B1-B16, C1-C9. Stage C: S1-S10, T1-T8. Stage D: S11-S15. After the audit: R1-R16. The numbers under R1-R7,
R10 and R15 stood in the test files without a vote until then. All VOTED now; UNASKED: none.
Not decisions (dictated by ICON or by the brief): compiler and flags, ICON pin, library pins = ICON's own
submodule pins, file locations following the existing oracles.

## Coordinator answers (2026-12-24) and notes for a later wiring

1. The zenith routines stay as standalone kernels. ANY WIRING HAS TO USE THE REPOSITORY'S ONE SHARED ORBIT
   (`driver/orbit.py`, `radiation/solar.py`: Berger 1978 / Kepler), which every solar-geometry consumer reads, and not
   `icon_zenith.py`: ICON's Fourier series in the day of year (declination, equation of time, Earth-Sun distance) is
   another formulation, and one run must not carry two.
2. radheat's per-tile outputs (`pflxsfcsw_t`, `pflxsfclw_t`) stay out: surface tiles belong to the repository's surface
   code (user decision). The oracle and the bank keep them (NOT COMPARED).
3. The three routines of the legacy RRTM driver are not applicable (scope vote V2i): confirmed.
4. radheat consumes transmissivities normalised by the insolation (`trsolall` etc.); the routines that produce
   them belong to other schemes (`nwp_ecrad_interface_kernels`; `radiation_nwp` :1051-1061 for RRTM). Nothing
   in this scheme produces radheat's inputs from a repository radiation solver.
5. The glue between the zenith routine and radheat at the call site (clipping `cosmu0` at zero and
   `flxdwswtoa = cosmu0 * zsct`, mo_nh_interface_nwp.f90:1839-1843) is in the interface file, not in this scheme.

## HANDOFF

- Branch `feat/icon2-nwp_radheat_zenith`; logs in `icon_port_jobs/scope2/nwp_radheat_zenith/` (`jobids.txt` lists every
  job with its commit).
- Stage A (oracle, fixtures) done: bank written by job 11922698, reproduced by job 11922720 (1792 arrays bitwise),
  reviews SHIP/SHIP on 1b38c11a8b.
- Stage B (hard port) done: `icon_radheat.py`, `icon_zenith.py`, `constants.sigma_sb_icon`, `port/compare_port.py`,
  `tests/atmosphere/test_icon_radheat_zenith_oracle.py`. Three one-site mutants change 14, 12 and 10 arrays (jobs
  11922888, 11922890, 11922889, and in the test file).
- Stage C (smooth default, records): `IconRadheatConfig`, `port/smooth_gaps.py`,
  `tests/atmosphere/icon_radheat_smooth_gaps.json`, `tests/atmosphere/test_icon_radheat_zenith_smooth.py`, contracts of
  both modules, `__param_spec__` of `icon_radheat.py` (registered in `SPEC_MODULES`),
  `docs/icon_port/schemes/nwp_radheat_zenith.json`.
- Evidence: the verification set (compare, both test files, rule checks, lint) was run at every head reviewed in stage D; job ids in
  `jobids.txt`, the decisive lines in this file under "Stage D" and, for the final head, in the pull request. Planted mutants of the
  smooth default, all caught: 10 at c9a08e9a22 (11932335), 13 at e34a34239b (11933271), 14 at 32bb2718fe (11933406), at d5aa4ca4b1
  (11935091) and at 6120f0c073 (11937447); the two modules are the same in the last two and at the final head. The two tests read
  off the source: 16 of 16 planted changes fail (11937697).
- Red on this branch: `tests/test_no_formula_reimpl.py::test_no_canonical_formula_reimpl[exner_potential_temperature]`, also red on
  `origin/main` (fce314a316), and three tests of `tests/unit/test_param_collector.py`, red because the branch starts from 5aee8e3658:
  `main` fixed them in 778ac88244 (#3052) and they pass in a merge of this branch with `main` (audit jobs 11935994, 11936366).
- Regenerate the gap table: job with `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' python
  port/smooth_gaps.py banked --write <file>`, then copy it to `tests/atmosphere/icon_radheat_smooth_gaps.json`.
- Rerun the oracle: `sbatch -o <log> --export=ALL,EXPECT_SHA=$(git -C <job tree> rev-parse HEAD)
  <job tree>/scripts/cluster/icon_physics/build_run_radheat_zenith_oracle.sbatch` (about 2 minutes; it compares
  the fresh oracle output with `banked/` and fails if any array moved or the bank is missing).
- Stage D (final review and pull request) done when `verdicts.txt` in the log directory names the head of this branch with both
  SHIP answers. The pull request to main is #3075; it stays open for the coordinator.
- Stage E (independent audit of 45783c15f5) found errors in the records only; stage R answered them (see "Stage E" in the review record)
  and added two unit tests and `port/pin_sweep.py`. The port and the bank are unchanged since 3cb1957ce1 (one docstring sentence
  since then).
- Rerun the sweep of UNCOVERED item 13: `python port/pin_sweep.py rh|iz PART OF` with the XLA flags above (two parts for rh, four for iz:
  2 to 5 minutes each).
- OPEN FOR COORDINATOR: nothing; the answers are above.
