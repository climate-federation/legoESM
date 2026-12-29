# ICON 2026.10 Kinne aerosol optics (`mo_bc_aeropt_kinne`) — ForTress rules (CLAUDE.md RULE 6)

Scheme key `kinne_aerosol_optics`, branch `feat/icon2-kinne_aerosol_optics`. It covers the compiled
reference and its fixtures (stage A), the hard-form JAX port that is bitwise equal to it (stage B) and the
smooth differentiable default (stage C). Port:
`packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_kinne_aerosol.py`. It is a standalone kernel:
no model, driver or default uses it.

Condition of every "bitwise" about the port in this file: float64 and the XLA flags
`--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp`. No glibc hooks are involved, the routine calls no `exp`, `log` or `pow`
(K14). Under XLA's ordinary flags, as shipped, the hard limit differs from ICON by at most 1e-15 relative over the bank, 2.1e-13 in the
one column with a negative profile ("Evidence (stage D)").

## What the scheme does

ICON keeps S. Kinne's monthly aerosol climatology as column quantities: optical depth, single-scattering
albedo and asymmetry factor per shortwave band for a coarse and a fine mode, the coarse mode per longwave
band, and a 40-level extinction profile per mode on a fixed height grid (spacing `dz_clim`, 500 m in the
coupled path, read from the file otherwise). `set_bc_aeropt_kinne` turns this into optical properties of
every model layer: it blends the two months around the current date, looks the profile up at the nearest
climatology level, normalises the profile over the model column, and mixes the two modes into layer optical
depth, single-scattering albedo and asymmetry factor (shortwave) and absorption optical depth (longwave).

## Scope (vote 1 Q8, vote 2 W7)

Oracle: ICON release-2026.10, commit `7de853356c97db40d9f57105c58e72c3bf822cb0`,
`src/atm_phy_bcs/mo_bc_aeropt_kinne.f90` (850 lines, 6 routines). Routine table:
`docs/icon_port/schemes/kinne_aerosol_optics.json`.

| routine (line) | decision |
|---|---|
| `set_bc_aeropt_kinne` (372) | PORTED: `icon_kinne_aerosol.set_bc_aeropt_kinne`. The only routine with physics. |
| `su_bc_aeropt_kinne` (75) | not applicable: allocation and month-range bookkeeping. Its one arithmetic statement `rdz_clim = 1._wp/dz_clim` (:134) moves into the port (rule K3). |
| `shift_months_bc_aeropt_kinne` (181) | not applicable: copies months 12:13 to 0:1 at a change of year. |
| `read_bc_aeropt_kinne` (223) | not applicable: file reading and coupler receive. `rdz_clim = 1._wp/dz_clim` (:351) moves into the port (K3). |
| `read_months_bc_aeropt_kinne` (685) | not applicable: netCDF reading. |
| `read_single_month_bc_aeropt_kinne` (812) | not applicable: netCDF reading. |
| `calculate_time_interpolation_weights` (`src/shared/mo_bcs_time_interpolation.f90`:44) | NOT in the scheme's file list, but the kernel calls it (:434). Compiled unchanged and banked. Not ported here: its results stay plain arguments of the kernel port (coordinator decision, 2026-12-24). |

The coordinator's note is binding: no file reader and no download of the climatology; the port works on
arrays and the fixtures are synthetic. Four of the five "not applicable" routines still RUN in the oracle
(ICON's own `read_`, `su_`, `read_months_` and `read_single_month_` fill the tables from in-memory
records); they are just not ported. `shift_months_` never runs: no fixture crosses a change of year.

Search before building (CLAUDE.md RULE 4), run in the edit tree at `origin/main` 5aee8e3658:
- `grep -rn "time_interpolation_weights\|month1_index\|bcs_time_interpolation" packages src --include=*.py`: no hit.
- `grep -rn "def .*month.*weight\|def .*monthly_interp\|def .*time_interp\|mid_month\|midmonth" packages src --include=*.py`:
  `ozone_cariolle.cariolle_month_weights` (IFS day-of-year weights, a different rule from ICON's, see
  `../cariolle/RULES.md` "Month weights"), `nemo_fld_time_interp` (ocean forcing records),
  `cam6_aerosol_climatology._time_interp`. None is ICON's month-midpoint rule.
- `grep -rn "set_bc_aeropt\|aod_f_s\|aod_c_s\|z_km_aer\|rdz_clim\|bc_aeropt_kinne" packages src --include=*.py`: no hit.
- `grep -rli kinne packages src --include=*.py`: `forcing/external.py`, `driver/physics_pipeline.py`,
  `driver/config.py`, `microphysics/aerosol_activation.py`, `radiation/integration.py`. These are the
  repo's own Kinne path (lat-lon files, one gray optical depth); none is a port of this routine.
- `docs/icon_port/icon_inventory.json`: no row for either Fortran file.
- Harness: structure reused from `../cariolle` (in-memory read stub, one inserted PUBLIC line),
  `../aes_tmx` (oracle / default-real-8 / coverage builds, `compare` mode, manifest) and `../gwd_wms`
  (gcov parser). Nothing existing was changed.

## The oracle harness

| file | role |
|---|---|
| `scripts/cluster/icon_physics/build_run_kinne_oracle.sbatch` | builds four libraries, runs every fixture on each, compares, reports coverage, writes the manifest |
| `oracle_wrapper.f90` | BIND(C) entries; passes arguments through, builds dates with mtime, copies ICON's module state out. No arithmetic. |
| `stubs.f90` | framework modules ICON's file USEs: storage and in-memory "files" only (O2) |
| `fixtures.py` | the cases (numpy only; nothing of the scheme is computed) |
| `run_oracle.py` | `fixtures` (one process per case), `case`, `compare` (bitwise), `coverage` (gcov spans) |
| `banked/` | 12 `.npz` cases, `manifest.txt`, `coverage.txt` |
| `port/compare_port.py` | the port's hard limit against the bank, bitwise; one-site mutants of the port |
| `port/smooth_gaps.py` | the smooth default against the bank, per case and column; jitted against un-jitted |
| `port/smooth_mutants.py` | one-site changes of the port that the tests of the smooth default must catch (throwaway tree only) |
| `port/independent_default.py` | a second implementation of the default in plain numpy, compared with the port; scans through every ramp |

What is compiled (gfortran 10.2.0):
- ICON's own files, byte-identical to the pinned commit: `shared/mo_kind.f90`,
  `shared/mo_impl_constants_grf.f90`, `shared/mo_impl_constants.f90`, `shared/mo_bcs_time_interpolation.f90`.
- `atm_phy_bcs/mo_bc_aeropt_kinne.f90`, whole file, with ONE inserted line after line 33,
  `PUBLIC :: t_ext_aeropt_kinne, ext_aeropt_kinne, pre_year, is_transient, lev_clim, dz_clim, rdz_clim, imonth_beg, imonth_end`,
  so that the wrapper can copy the PRIVATE tables out (O3). The build checks the file's sha256
  (`96f0c6d3...620a8`), inserts the line, and aborts unless `diff` shows exactly that one added line. The
  coverage report subtracts one from line numbers above 33, so every line number in this file is ICON's.
- ICON's pinned calendar library: `externals/mtime` is an empty directory in the ICON checkout, so the
  submodule commit ICON pins (`git ls-tree 7de853356c externals/mtime` = libmtime
  `9e4c2bf28a67b0c3b9639c08909d4cbf318af629`) was cloned from
  `https://gitlab.dkrz.de/icon-libraries/libmtime.git` into
  `/burg-archive/glab/users/pg2328/_icon2_build/kinne_aerosol_optics/ext/mtime` (outside the repo; the build
  refuses any other commit or a dirty tree). 16 C files (`gcc -std=gnu99 -O0 -ffp-contract=off`) and 4
  Fortran files, built once and linked into every library.
- `stubs.f90` and `oracle_wrapper.f90`.

Builds and what each is for:

| build | flags | purpose |
|---|---|---|
| `oracle` | `-O0 -ffp-contract=off` | the banked fixtures |
| `r8` | oracle + `-fdefault-real-8` | control: no un-suffixed literal changes a result (the library is byte-identical to `oracle`: same sha256) |
| `cov` | oracle + `--coverage` | which lines and branches the fixtures reach |
| `chk` | oracle + `-fcheck=bounds -finit-real=snan -finit-integer=-99999` | control (vote 2 W1, W2): an out-of-bounds access aborts, and an uninitialised local that reaches a result changes it. It cannot show that no uninitialised value is read at all. |

How a case runs (one python process per case, because ICON keeps the tables, the year read and the
calendar as SAVEd module state): set the mtime calendar; set the run's start and stop date
(`time_config`); register the in-memory files (12 monthly records each, already in ICON's memory layout
`(nproma, band or level, block, month)`) or the coupled fields; call ICON's `read_bc_aeropt_kinne`, which
allocates, decides which months to read, and fills its tables through the stub reads; copy ICON's tables
out; then call `set_bc_aeropt_kinne` once per date (and per block).

`run_oracle.py` refuses to write a case if: ICON's tables are not the supplied records in the slots the
reader is understood to use (a check of the stubs; the bank keeps ICON's tables, not the expectation);
the kernel left the pre-fill value (-999 in every case) inside `jcs:jce` or wrote outside it; the kernel
changed `zf` or `dz`; any floating-point result, weight or copied state is non-finite. The one exception
is `cg_sw` of the `nan_*` case, which must be NaN exactly where ICON's `tau_sw` is not 0 and its `piz_sw`
is 0, and finite elsewhere (review round 1).

Rerun: `git -C <job tree> checkout --detach <sha>` then
`sbatch --export=ALL,WT=<job tree>,EXPECT_SHA=<sha> <job tree>/scripts/cluster/icon_physics/build_run_kinne_oracle.sbatch`.
With a bank committed the job also regenerates every case and fails unless it equals the bank bitwise.

## Layout of a banked case (`banked/<case>.npz`)

- `set_*`: `calendar` (mtime id), `nblks`, `nb_sw`, `nb_lw`, `run_start`, `run_stop`, `read_date`,
  `filename_year` (ICON's `l_filename_year`), `from_coupler` (-1 argument absent, 0 `.FALSE.`, 1 `.TRUE.`),
  `jcs`, `jce` (1-based, per block), `prefill` (value of the outputs before the call, -999).
- `in_dates` `(ndate, 7)`: year, month, day, hour, minute, second, millisecond.
- `in_zf`, `in_dz` `(ncol, klev)`: full-level height and layer thickness [m], ICON order (index 0 = model top).
- `in_file_<file>__{aod,ssa,asy,profile}` `(ncol, band or 40, 12)` and `__delta_z`: the records handed to
  ICON's reader. `in_coupler_<field>` `(ncol, band or 40)` in the coupler case. Provenance only.
- `out_tiw_{weight1,weight2,month1_index,month2_index,month1,month2,year1,year2}` `(ndate,)`: what ICON's
  `calculate_time_interpolation_weights` returns for each date.
- `out_tab_<table>` `(ncol, band or 40, nmonth)` for the 11 tables `aod|ssa|asy` x `_c_s|_f_s|_c_f`,
  `z_km_aer_c_mo`, `z_km_aer_f_mo`: ICON's tables AFTER its own reader ran, exactly as the kernel indexes
  them. Month slot `s` is at array index `s - out_state_month_beg`. `out_dz_clim`, `out_rdz_clim`,
  `out_state_month_beg`, `out_state_month_end`, `out_state_transient`, `out_state_year_read`.
- `out_tau_sw`, `out_piz_sw`, `out_cg_sw` `(ndate, ncol, klev, nb_sw)`, `out_tau_lw` `(ndate, ncol, klev, nb_lw)`:
  the kernel's results in ICON's "vertically reversed" order (index 0 = LOWEST level).
- Columns are stored block after block (`ncol = nblks * nproma`); a port has no block index.

The inputs of a port are `in_zf`, `in_dz`, `out_tab_*`, `out_dz_clim` and `out_tiw_*` (or the date, if
the weights function is ported too); its results are compared with `out_tau_sw`, `out_piz_sw`,
`out_cg_sw`, `out_tau_lw` on columns `jcs..jce`. The weights-only cases hold `set_calendar`, `in_dates`
and `out_tiw_*`.

## Fixture design (vote 1 Q4-Q7, Q11; vote 2 W3-W5, W8, W9; votes 3 and 4)

All columns have 26 levels. Except for column 9 of `clim` and column 0 of `ramps` (hand-set heights from -1000 m to 100 km,
random thicknesses of 10-900 m), layer thickness grows geometrically from 15-50 m at the ground (several
model levels per climatology bin) to several km aloft (bins skipped), with the uppermost full level at
29-35 km (46 km in the column that starts at 20300 m), so the upper levels lie above the climatology
(40 bins: 20 km at 500 m spacing, 16 km at 400 m). Thickness and height are therefore asymmetric in the
vertical, which detects a missing vertical reversal. Table values are uniform random numbers from
`numpy.random.RandomState` (shortwave optical depth 0.005-0.4, single-scattering albedo 0.75-0.99,
asymmetry 0.55-0.85; longwave optical depth 0.001-0.1, albedo 0.2-0.7; profiles decay with a 1.5-4 km
scale height and are exactly zero above a random bin between 22 and 40). Every case has at least one
column whose profiles are non-zero in all 40 bins (vote 4 Y1), so that a lookup clamped at the table top,
or a table height that ignores `dz_clim`, cannot hide behind zeros. The values are plausible magnitudes,
NOT Kinne's data.

| case | columns x levels x dates | bands SW/LW | what it reaches |
|---|---|---|---|
| `clim` | 12 x 26 x 7 | 14/16 | climatological files, months 0..13, `opt_from_coupler=.FALSE.` passed; see the column list below |
| `transient` | 4 x 26 x 3 | 14/16 | `l_filename_year=.TRUE.`: fine-mode files `_2020`, `_2021`, `_2022` with different data, so slots 0 and 13 differ from 12 and 1; `delta_z = 400` m; non-leap year; `opt_from_coupler` absent |
| `coupler` | 4 x 26 x 2 | 14/16 | `opt_from_coupler=.TRUE.`: one month slot, `dz_clim = 500` hard-wired (:133); ICON computes the month weights and ignores them, so the two dates (Aug 17, Feb 29) must give, and give, bitwise identical results (checked by the runner, vote 4 Y3) |
| `subrange` | 6 x 26 x 1 | 14/16 | kernel called with `jcs=3, jce=4`; outputs pre-filled with -999 |
| `bands53` | 3 x 26 x 2 | 5/3 | nothing is tied to 14 and 16 bands |
| `blocks` | (2 blocks x 3) x 26 x 1 | 14/16 | `nblks_c = 2`, kernel called with `jb = 1` and `jb = 2`, different data per block |
| `short` | 3 x 26 x 3 | 14/16 | run 2020-03-20..2020-06-10: ICON allocates and reads month slots 3..6 only (lower bound not 0) |
| `nan_piz0` | 2 x 26 x 1 | 14/16 | single-scattering albedo 0 in both modes with optical depth not 0: ICON divides 0 by 0 (:663-665). HARD-LIMIT ONLY |
| `ramps` | 5 x 26 x 1 | 14/16 | added in stage B (vote 8 E1, E2): inputs inside the ramps of the port's smooth default; for ICON an ordinary case. Column 0: heights at both ends of, inside and just outside the lookup ramps at the edges of levels 1, 2, 7, 20, 33 and at the table top (20250 m), and 16249.999999999998 m, the one height that tells `z*rdz_clim` from `z/dz_clim`. Columns 1, 2: surface at 20100 and 20150 m, profile integral about 1 % and 0.5 % of the table's. Column 3: shortwave optical depths 1e-8 to 1e-4. Column 4: single-scattering albedos 1e-7 to 1e-3 |
| `tiw_gregorian` | 75 dates | - | month weights only: every month of 2020 plus February 2021, 1900, 2000 |
| `tiw_365`, `tiw_360` | 60 dates each | - | the same for mtime's 365-day and 360-day calendars |

Dates of `clim` (2020, leap year): Jan 1 00:00 (slots 0 and 1), Jan 16 12:00:00.000 (exact middle of the
month: the `<=` arm, weight1 = 0), Jan 16 12:00:00.001 (slots 1 and 2), Feb 20 18:30, Jul 1 00:00,
Dec 20 12:34:56.789 (slots 12 and 13), Dec 31 23:59:59.999. The weight tables use, for every month: its
first millisecond, the millisecond before the middle, the middle, one millisecond later, its last
millisecond.

Columns of `clim` (0-based):

| column | design | arm reached |
|---|---|---|
| 0 | sea level; fourth SW band has zero optical depth in both modes | `tau == 0` inside a normal column |
| 1 | surface at 5500 m | lowest level already in bin 11 |
| 2 | surface at -400 m | `INT(...)` = 0, `MAX(.,1)` clamps to bin 1 |
| 3 | coarse profile zero | `zq_int <= 0 -> 1` (coarse) |
| 4 | fine profile zero | `zq_int <= 0 -> 1` (fine) |
| 5 | both profiles zero | both |
| 6 | SW optical depth zero in both modes | `tau == 0`: albedo 1, asymmetry 0 |
| 7 | coarse profile negative (unphysical data) | the `<` side of `zq_int <= 0` |
| 8 | surface at 20300 m: wholly above the climatology | every `kindex > 40` |
| 9 | heights on, one ulp below and one ulp above the bin edges (n - 1/2) x 500 m for n = 1, 2, 7, 20, 40, 41, plus -1000, -250, 0, 123.456, 15000, 20000, 25000, 1e5 m; every bin of the profile non-zero | the rounding of `z*rdz_clim + 0.5` at bin edges; first height outside the table (20250 m) |
| 10 | coarse SW optical depth zero | fine mode only |
| 11 | fine SW optical depth zero | coarse mode only |

In every file case the coarse SW file and the coarse LW file carry DIFFERENT height profiles. ICON reads
both into the same array (:330, :339), the LW file last; the banked `out_tab_z_km_aer_c_mo` is the LW one.

Instrument check (a physical invariant, not part of the build): because the profile is normalised over
the model column, the sum over levels of `out_tau_sw` must equal the time-blended coarse + fine column
optical depth. On the bank it does, in the regular columns of `clim` (0, 1, 2, 9, 10, 11) on all 7 dates,
to 5.76e-16 relative (see Evidence). Columns 3, 4, 5, 7 and 8 deviate as designed (a missing or
negative profile); in column 6 both sides are exactly 0.

## Translation rules

Columns: Fortran pattern, guard (where the rule is claimed correct), JAX emission in the hard limit. All
kernel rules are verified by the bitwise comparison (stage B); the audit records follow the table.
Arithmetic is real(8), gfortran 10.2 `-O0 -ffp-contract=off` (no fused multiply-add).

| id | Fortran pattern (line) | guard | JAX emission |
|---|---|---|---|
| K1 | `zdeltag_vr(jl,jk)=dz(jl,klev-jk+1)`, `zh_vr(jl,jk)=zf(jl,klev-jk+1)` (:453-459); every later array is indexed with the reversed `jk` | inputs: level 1 = model top; results: level 1 = lowest level | flip the level axis of `zf`, `dz` once; results stay in the reversed order of `out_*` |
| K2 | `kindex = MAX(INT(zh_vr*rdz_clim+0.5_wp),1)`; `IF (kindex > 0 .and. kindex <= lev_clim)` else profile 0 (:476-477, :490-491) | `INT` truncates toward zero; product then sum; \|z rdz_clim + 0.5\| < 2^31; `kindex > 0` is always true after the `MAX` (gfortran folds the test into one range check); `lev_clim = 40` | `t = trunc(z*rdz + 0.5)`, `k = where(t > 1, t, 1)` on the float (vote 6 B6), cast to int32 only inside the table; multiply by the reciprocal, do not divide by `dz_clim`; gather table row `k-1` (1-based to 0-based) where `k <= 40`, else exactly 0 (not a clamped gather) |
| K3 | `rdz_clim = 1._wp/dz_clim` (:134 with `dz_clim = 500.0`, :351 with the file's `delta_z`) | computed outside the kernel | port computes `1.0/dz_clim`; check bitwise against `out_rdz_clim` (0.002 and 0.0025 in the bank) |
| K4 | two-month blend: profiles `X(m1)*w1 + X(m2)*w2` (:493-497); band quantities `w1*X(m1) + w2*X(m2)` (:572-573, :591-592, :620-633) | two products, then one addition with the month-1 term first; no FMA | `w1*x1 + w2*x2` under the bitwise XLA flags; the profile is blended on its 40 levels and then looked up (same bits, vote 6 B15) |
| K5 | tables are indexed by month SLOT `tiw%month1_index`, `tiw%month2_index`, array bounds `imonth_beg:imonth_end` (0..13 for a full year, 3..6 in `short`, 1..1 in `coupler`) | Fortran lower bound is not 1 | array index = slot - `out_state_month_beg`, formed by the caller; a position outside the table gives NaN (votes 6 B7, 7 C1) |
| K6 | `zq_int = zq_int + zq_aod*zdeltag_vr` over `jk = 1..klev` (:510-516, :538-543) | sequential sum starting at 0 from the LOWEST level upward; product, then addition | `lax.scan` over the reversed levels (not `jnp.sum`) |
| K7 | `IF (zq_int <= 0._wp) zq_int = 1._wp` (:520, :547), coarse and fine separately | switch on traced state (data times thickness) | `where(zq_int <= 0, 1, zq_int)` |
| K8 | `zq_aod = zdeltag_vr*zq_aod / zq_int` (:527, :554) | left to right: `(dz*q)/zq_int` | same order |
| K9 | LW: `zs_i = 1._wp - (w1*ssa1 + w2*ssa2)`; `tau_lw = zq_aod_c * zs_i * (w1*aod1 + w2*aod2)` (:572-573, :589-592) | left to right: `(q*zs_i)*aod` | same order |
| K10 | SW (:647-668): `ztaua_c = zt_c*zq_c`, `ztaua_f = zt_f*zq_f`, `tau = ztaua_c + ztaua_f`, `piz = ztaua_c*zs_c + ztaua_f*zs_f`, `IF (tau /= 0) piz = piz/tau ELSE piz = 1`; `cg = ztaua_c*zs_c*zg_c + ztaua_f*zs_f*zg_f`, `IF (tau /= 0) cg = cg/piz/tau ELSE cg = 0` | left to right; `(cg/piz)/tau`; -0 counts as 0; NO guard for `piz = 0` with `tau /= 0` (NaN, case `nan_piz0`) | `den = where(tau != 0, tau, 1)`, `where(tau != 0, x/den, default)`: ICON's values and NaN, finite gradient at `tau = 0` |
| K11 | `from_coupler`: month slot 1, no weights (:478-481, :564, :585-587, :605-612) | static flag, independent of model state | a Python `if` on a static argument; ported exactly, never smoothed |
| K12 | loops run over `jcs:jce`; `INTENT(OUT)` arrays are not touched outside | block-loop bookkeeping | port computes every column; comparisons use `jcs..jce`. That the -999 pre-fill survives outside `jcs:jce` is gfortran behaviour for `INTENT(OUT)` explicit-shape arrays (formally undefined), recorded as such (vote 2 W5) |
| K13 | `tiw = calculate_time_interpolation_weights(current_date)` (:434), also computed and ignored in the coupler path | depends on the date and the calendar only, never on model state | the four numbers `out_tiw_{month1_index,month2_index,weight1,weight2}` are inputs of the kernel port and stay so (coordinator decision, 2026-12-24) |
| K14 | the kernel uses only `+ - * /`, `INT`, `MAX` and comparisons (no `EXP`, `LOG`, `**`, `SQRT`, `MIN`, `NINT` in :372-677; same for the weights function :44-122) | grep of the source | no glibc `exp`/`pow`/`log` hooks are needed for a bitwise comparison; the strict XLA flags are |
| O1 | whole-file compile, one inserted PUBLIC line | sha256 of the file, exact one-line diff | build script |
| O2 | framework modules (`t_patch`, `time_config`, `nproma`, `n_dom`, timers, messages, reads, coupler) | storage, in-memory records, no arithmetic | `stubs.f90` |
| O3 | PRIVATE tables filled by ICON's own reader | copied out after the read | `out_tab_*`, `out_dz_clim`, `out_rdz_clim`, `out_state_*` |

### Audit records of the kernel rules

Evidence for every row: `compare_port.py`, 9 of 9 kernel cases bitwise (job 11932430, see "Evidence (stages B
and C)"). "Sensitivity": the one-site changes of the port that the bank detects (job 11932431), i.e. what the
comparison would not let pass.

| rule | function of the port | sensitivity (mutants the bank detects) | known failure conditions |
|---|---|---|---|
| K1 | `set_bc_aeropt_kinne` | `no_flip` | inputs with index 0 at the ground (the port cannot tell) |
| K2 | `_profile_at_levels` | `no_half`, `no_max`, `no_zero_above_table`, `divide_by_dz_clim` (seen by `ramps` only) | heights with `abs(z*rdz + 0.5) >= 2^31` or NaN: ICON's `INT` is processor-dependent; the port gives 0 above the table and level 1 for NaN. `floor` instead of `trunc` is the same function here because of `MAX(.,1)` (mutant `floor_for_trunc`, not detectable) |
| K3 | `set_bc_aeropt_kinne` | `compare_port.check_case` refuses a bank where `1/dz_clim` is not ICON's `rdz_clim` | none known |
| K4, K5 | `_month_blend` | `month1_twice`, `months_swapped` | a wrong `imonth_beg` that stays inside the table reads another month without a sign |
| K6 | `_normalised_weight` | `sum_from_top` | another precision or a reordering XLA pass changes last bits |
| K7 | `_normalised_weight` | `lt_zero` (seen by `clim` only: columns without a profile) | none known |
| K8 | `_normalised_weight` | `divide_first`, `fine_profile_from_coarse` | none known |
| K9 | `set_bc_aeropt_kinne` | `lw_product_order` | none known |
| K10 | `_solar_ratios` | `piz_zero_tau`, `cg_one_division` | tables of mixed sign can give `piz = 0` with a numerator that is not 0: infinity, as in ICON |
| K11 | `_month_blend` | direct test: coupler path equals the file path at weights (1, 0) and ignores months and weights | none known |
| K12 | none (every column is computed) | `compare_port.active_columns` | none known |
| K13 | arguments `month1`, `month2`, `weight1`, `weight2` | none: ICON's banked numbers are the inputs | the weights function is not ported |
| K14 | none | the comparison is bitwise without libm hooks | none known |

## Switches on traced state and their smooth form (stages C and D; votes 8, 9 and 12 to 19)

Search for switches: `grep -n "where\|clip\|minimum\|maximum\|trunc\|floor\|abs(" icon_kinne_aerosol.py`.
Every hit is in the table or in the list below it.

`IconKinneConfig` holds the three widths; `ICON_KINNE_HARD_LIMIT` sets all to 0 and gives the literal hard
form. The gap columns are the largest differences from compiled ICON with that width alone at its default
(`tests/atmosphere/icon_kinne_smooth_gaps.json`, job 11937643).

| switch (ICON line) | ICON | smooth default | width | largest gap | invariant broken |
|---|---|---|---|---|---|
| nearest climatology level (:476, :490) | `MAX(INT(z*rdz_clim + 0.5), 1)` | `S(1-t)*P(k) + S(t)*P(k+1)`, `t = (z*rdz_clim - k - 1/2)/w + 1/2`, `k = floor(z*rdz_clim)` clipped to 1..40, `S = core.smooth.smoothstep_quintic` (C2, centred on the edge) | `level_width` 0.01 climatology level (5 m at 500 m) | 0.024 in layer optical depth (`clim` column 9, heights exactly on edges) | none (weights still sum to 1) |
| table top (:477, :491) | 0 where `kindex > 40` | the same step, level 41 = 0 | the same field (vote 8 E5) | at 20250 m, `clim` column 9: ICON's layer is empty (piz 1, cg 0), the default's holds half of level 40: 0.82 in cg; 0.21 in piz (`ramps` column 0) | none |
| profile integral (:520, :547) | `IF (zq_int <= 0) zq_int = 1`, `dz*q/zq_int` | `s*(dz*q/zq_int)`, `s = smoothstep_quintic(zq_int/(w*Q_table))`, `Q_table = dz_clim * sum of the profile over the 40 levels` | `overlap_rel_width` 0.01, at most 1 (vote 17 R1) | 0.20 in layer optical depth, 0.18 in `tau*piz` (`ramps` column 2, surface at 20150 m). Negative integral (`clim` column 7, unphysical): no aerosol of that mode, ICON un-normalised negative optical depths; 0.076 in optical depth, 45 in piz | the layer optical depths of a mode sum to `s` times its column optical depth while the column sees less than 1 % of the profile |
| `tau /= 0`, albedo (:652) | `piz = num/tau`, else 1 | `(1 - s) + s*num/tau`, `s` = C1 step of `abs(tau)` | `tau_width` 1e-6 optical depth | 0.21 (`ramps` column 3); 5.4e-8 in `tau*piz` | none |
| `tau /= 0`, asymmetry (:662) | `cg = x/piz/tau`, else 0 | `s*x/(num/tau)/tau`, `s` = C1 step of the scattering optical depth `abs(num)` | the same field | 0.82 (`ramps` columns 3, 4); 1.9e-7 in `tau*piz*cg` | none; finite (0) where ICON is NaN (`nan_piz0`, 368 places); where optical depths of opposite sign cancel (no such climatology, not in the bank) ICON's factor is 0 at `tau == 0` only, the default's keeps its ratio |

What is not smoothed, and why:
- `MAX(., 1)`: below the first edge the level is 1 with or without it, so there is no jump. The `floor` that
  picks the lower level and its clip to 1..40 act only where the step is flat.
- the comparisons in `_faded_quotient` and `in_ramp`: they choose between two forms that agree in value and slope at
  the end of the ramp, or keep an unused division finite. Inside a ramp the quotient `x/y` times its step is formed
  as `(step(t)/t) * (x/w)`, `t = abs(y)/w`, with the division of the step by `t` carried out in the polynomial: in
  float32 the derivative of `x/y` overflows at a tiny `y` and `t*t` underflows (votes 12 J2, 13 K1).
- `abs(tau)` and `abs(scattering)`: their steps are flat at 0. `zq_int <= 0` sets the integral to 0, where the
  C2 step is flat; the weight itself is C1 there.
- `where(y < 0, -y, y)` and the sign of the divisor in `_faded_quotient`: together they make the ramp proportional to `y` near 0, with the
  same slope on both sides (vote 17 R2).
- a table with negative entries whose `Q_table` is <= 0 while the column's integral is > 0 (unphysical) has no ramp and
  gets the full weight (vote 12 J1). In the bank only `clim` column 7 has negative entries; its integral is < 0.
- a NaN in a profile entry that no layer sees: the default gives NaN for that column and mode, because the ramp's scale
  is unknown; the hard limit and ICON never read that entry (vote 13 K2).
- the amplitude of the profile: ICON's weights do not depend on it and are 0 for a zero profile, so scaling a
  whole profile to exactly 0 is still a jump. A ramp would need a width in the file's unknown unit (vote 9 F2).
- K5 (month positions), K11 (`from_coupler`), K13 (weights): independent of the model state, ported exactly.

## Evidence (stage A)

Eleven of the twelve files were written by job 11922736 (node g064, job tree at
`122279ac559d09d07ccb6bf4a00f2a30bb378da5`, gfortran 10.2.0, glibc 2.28, Xeon Gold 6226R, numpy 2.4.3); the
twelfth, `ramps.npz`, by job 11932100 (node g057, tree at `b5cdf58ee1`), which reproduced the other eleven
byte for byte. `manifest.txt` is that of job 11932100. Log of the first job
`/burg-archive/glab/users/pg2328/_icon2_build/kinne_aerosol_optics/logs/kinne-oracle-11922736.out`:

```text
patch: 33a34 >   PUBLIC :: t_ext_aeropt_kinne, ext_aeropt_kinne, pre_year, is_transient, lev_clim, dz_clim, rdz_clim, imonth_beg, imonth_end
built oracle: e867beb5e1157de8  flags='-O0 -ffp-contract=off'
built r8: e867beb5e1157de8  flags='-O0 -ffp-contract=off -fdefault-real-8'
built cov: 747a22607494e910  flags='-O0 -ffp-contract=off --coverage'
built chk: 6ccfc9a19d4c3694  flags='-O0 -ffp-contract=off -fcheck=bounds -finit-real=snan -finit-integer=-99999'
case clim: 7 dates, (7, 12, 26, 14) tau_sw, month slots 0..13, dz_clim 500.0, arrays with NaN: []
case transient: 3 dates, (3, 4, 26, 14) tau_sw, month slots 0..13, dz_clim 400.0, arrays with NaN: []
case coupler: 2 dates, (2, 4, 26, 14) tau_sw, month slots 1..1, dz_clim 500.0, arrays with NaN: []
case subrange: 1 dates, (1, 6, 26, 14) tau_sw, month slots 0..13, dz_clim 500.0, arrays with NaN: []
case bands53: 2 dates, (2, 3, 26, 5) tau_sw, month slots 0..13, dz_clim 500.0, arrays with NaN: []
case blocks: 1 dates, (1, 6, 26, 14) tau_sw, month slots 0..13, dz_clim 500.0, arrays with NaN: []
case short: 3 dates, (3, 3, 26, 14) tau_sw, month slots 3..6, dz_clim 500.0, arrays with NaN: []
case nan_piz0: 1 dates, (1, 2, 26, 14) tau_sw, month slots 0..13, dz_clim 500.0, arrays with NaN: ['cg_sw']
case tiw_gregorian: 75 dates, weights only, arrays with NaN: []
case tiw_365: 60 dates, weights only, arrays with NaN: []
case tiw_360: 60 dates, weights only, arrays with NaN: []
RESULT fixtures 11 cases written to .../out/kinne_11922736/fix_oracle
RESULT compare fix_oracle vs fix_r8: BITWISE (11 cases, 507 arrays)
RESULT compare fix_oracle vs fix_cov: BITWISE (11 cases, 507 arrays)
RESULT compare fix_oracle vs fix_chk: BITWISE (11 cases, 507 arrays)
RESULT coverage set_bc_aeropt_kinne (ICON lines 372-677): 106 executable lines, 3 never executed, 1 lines with a branch never taken
RESULT coverage calculate_time_interpolation_weights (ICON lines 44-122): 38 executable lines, 0 never executed, 0 lines with a branch never taken
RESULT fixture bytes 2217789	total
```

That job ended `ORACLE_JOB_FAILED` on one gate only, as it had to: the bank committed at that commit was
the previous one (`RESULT compare banked vs fix_oracle: 168 DIFFER`, `GATE FAILED: banked fixtures differ
from this build`), which also shows that the comparison can fail. The bank in this directory is that
job's `fix_oracle`, `manifest.txt` and `coverage.txt`; the confirming rerun at the commit that holds the
bank is quoted in HANDOFF.

Size of the bank: 2,478,168 bytes in total (`du -sb banked`), 2,462,068 of them the 12 `.npz`
(`clim` 888 kB, `transient` 327 kB, `blocks` 306 kB, `subrange` 264 kB, `ramps` 244 kB, `short` 168 kB,
`nan_piz0` 106 kB, `bands53` 91 kB, `coupler` 59 kB, the three weight tables 8 kB).

Counts (gcov call counts of the coverage build, job 11932137): the kernel ran 22 times (7 + 3 + 2 + 1 + 2 +
2 + 3 + 1 + 1, `blocks` being one date in two blocks); the weights function ran 256 times, of which 216 are
banked records (195 dates in the three weight tables, 21 dates of the kernel cases), 22 are the kernel's own
calls and 18 are `su_`'s.

The library hash of a rebuild differs from the manifest's although the source is the same: the patched
ICON file is compiled from a path that contains the job id, and gfortran stores that path in the library.
The `oracle` and `r8` libraries of one job are byte-identical to each other.

ICON's reader was really exercised: the log shows, per case, `Allocating Kinne aerosols for months  0 to 13`
(`3 to  6` in `short`, `1 to  1` in `coupler`) and the file names it asked for, e.g.
`bc_aeropt_kinne_sw_b14_fin_2020.nc`, `_2021.nc`, `_2022.nc` in `transient`.

Branch counts of the kernel in the coverage build of job 11932100, all cases together (gcov, ICON line numbers):

| line | test | true | false |
|---|---|---|---|
| 432 | `PRESENT(opt_from_coupler)` | 19 | 3 |
| 471 / 559 / 600 | `from_coupler` | 2 | 20 |
| 477 | `kindex <= lev_clim`, coupler path | 186 | 22 |
| 491 | `kindex <= lev_clim`, file path | 2703 | 573 |
| 520 | `zq_int <= 0` (coarse) | 28 | 106 |
| 547 | `zq_int <= 0` (fine) | 21 | 113 |
| 652, 662 | `tau /= 0` | 33631 | 13741 |
| 436 | stale-data abort | 0 | 22 |
| time interpolation :64 | first half of the month | 155 | 101 |

Instrument checks on the bank (numpy on the committed `.npz`, not part of the build job):
- `clim`, regular columns 0, 1, 2, 9, 10, 11, all 7 dates: the largest relative difference between the sum
  over levels of `out_tau_sw` and the blended coarse + fine column optical depth is 5.76e-16.
- `coupler`: the four results are bitwise identical on the two dates, whose weights differ
  (weight1 0.971 with slots 8, 9 and 0.518 with slots 2, 3).
- `nan_piz0`: 368 NaN in `out_cg_sw`, exactly the 368 places where `out_tau_sw /= 0` and `out_piz_sw = 0`.
- `out_rdz_clim == 1.0 / out_dz_clim` exactly in all 9 kernel cases (0.002 and 0.0025; checked by `compare_port.py`).
- A lookup clamped at the table top instead of returning 0 would change at least one column in every
  kernel case (columns with a level above the table and a non-zero top bin: `bands53` 0; `blocks` 1, 2, 4;
  `clim` 2, 9; `coupler` 2; `nan_piz0` 0, 1; `short` 0; `subrange` 1, 2, 4; `transient` 1).
- `subrange`: columns 0, 1, 4, 5 hold -999 everywhere, columns 2, 3 nowhere.

## Evidence (stages B and C)

Commit `406334c356`. Stage D changed the smooth default afterwards, see "Evidence (stage D)". XLA flags of every
comparison:
`--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp`, float64. Logs:
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/kinne_aerosol_optics/`.

| claim | job, log | decisive line |
|---|---|---|
| the hard limit is ICON, bitwise | 11932430, `c3_compare_11932430.log` | `RESULT hard port: 9/9 kernel cases BITWISE (36/36 arrays, 195832 elements, jitted on every date and un-jitted on the first date of each case); 3 weights-only cases not compared` |
| the comparison can fail | 11932431, `c3_mutants_11932431.log` | `RESULT mutants: 15 one-site mutants, 14 recorded as detected, 1 as not detected, 0 unexpected outcomes` |
| the gap table is what the code gives; jitted equals un-jitted | 11932432, `c3_gaps_11932432.log` | `RESULT un-jitted equals jitted: BITWISE (4 arms, 9 cases, first date)`, `RESULT gap table equals the committed one` |
| the scheme's tests pass | 11932433, `c3_pytest_11932433.log` | `83 passed in 166.46s` |
| the tests of the default can fail | 11932344, `c3_smooth_mutants_11932344.log` | `RESULT smooth mutants: 8 of 8 seen as recorded` |
| a gap that moves is noticed | 11932309 (`c11dd90e2f`, gap table still the one before vote 9 F1) | `4 failed, 62 passed`, the four gap tests of `clim` and `ramps` with the changed ramp |
| repository rule checks | 11932434, `c3_rules_11932434.log` | `1 failed, 15526 passed, 4 skipped` |
| the pytest file fails for a wrong port | 11932143 (throwaway tree, `dz` not flipped) | `3 failed, 9 passed` |
| the bank is what compiled ICON gives | 11932137, `.../_icon2_build/kinne_aerosol_optics/logs/kinne-oracle-11932137.out` | `RESULT compare banked vs fix_oracle: BITWISE (12 cases, 566 arrays)`, `ORACLE_JOB_DONE` |

The one failure of the rule checks, `test_no_canonical_formula_reimpl[exner_potential_temperature]`, names
`idealized/dcmip2008/inertio_gravity_3_2.py` and `idealized/dcmip2012/gravity_wave_3_1.py`, which this branch does
not touch (the brief, section 4, lists it as red on main).

## Evidence (stage D)

Commit `3e5cce3da9`, the last one that touches the port (review rounds 1 to 6 of stage D; the last change of a statement is
`3f8b2f5903`, after it only comments and the docstring). Same log directory as above, and the same flags unless a row says otherwise.

| claim | job, log | decisive line |
|---|---|---|
| the hard limit is ICON, bitwise | 11937643, `d15_compare_11937643.log` | `RESULT hard port: 9/9 kernel cases BITWISE (36/36 arrays, 195832 elements, ...)`, `RESULT mutants: 15 one-site mutants, 14 recorded as detected, 1 as not detected, 0 unexpected outcomes` |
| as shipped, that is under XLA's ordinary flags, the hard limit differs from ICON in the last digits | 11937555, `d14_asshipped_11937555.log` (`compare_port.py` without `XLA_FLAGS`, commit `425adf834a`); 11938124, `d18_finding_11938124.log` (the same split by column, commit `b67237a21c`) | 0 of 36 arrays bitwise. Jitted: largest relative difference 9.2e-16, in `clim` column 7 (negative profile) 2.03e-13; largest absolute 5.6e-17 in shortwave optical depth, 4.4e-16 in albedo and asymmetry factor (column 7: 2.8e-12 and 3.2e-12). Un-jitted, first dates: relative 6.5e-16, shortwave optical depth 1.1e-16, column 7 bitwise |
| jitted equals un-jitted; the gaps are those of the table | 11937643 | `RESULT un-jitted equals jitted: BITWISE (4 arms, 9 cases, first date)`, `RESULT gap table equals the committed one` |
| the scheme's tests pass | 11937645, `d15_pytest_11937645.log` | `95 passed in 170.93s` |
| the tests of the default can fail | 11937649, `d15_smooth_mutants_11937649.log` | `RESULT smooth mutants: 17 of 17 seen as recorded` |
| the default is what this file says it is | 11937644, `d15_independent_11937644.log` (`port/independent_default.py`: numpy loops written from the Fortran and the switch table, not from the port) | `RESULT independent default: worst 8.947e-14 over 36 case-quantity pairs` (relative to the field's maximum) |
| the default has no jump in a layer's height, in the height of a column or in the optical depth; the hard form has | 11937644 | largest step of a scan with 4001 points halves with the spacing at the default (layer optical depth across the 3250 m edge 2.1e-4 to 1.0e-4, table top 5.2e-4 to 2.6e-4, column lifted through the table top 0.42 to 0.22 of 5.6) and does not in the hard form (0.11, 0.28, 5.6); so do the steps of the slope at the default |
| float32 follows float64 in the lookup ramp | 11937644 | `RESULT float32 lookup ramp: 3073 heights, peak slope 0.1988 per m, largest float32 slope error 1.45e-05 per m = 7.3e-05 of the peak` |
| repository rule checks | 11937691, `d15_rules_11937691.log` | `1 failed, 15526 passed, 4 skipped`, the failure being the one named above |
| the branch works with today's main | 11937704, `d15_merged_11937704.log` (throwaway tree, `origin/main` `fce314a316` merged with `3e5cce3da9`, no conflict; the merge was not pushed) | `1 failed, 929 passed` (scheme tests, `test_param_collector`, contracts, specs, coefficients, formulas, private imports, reachability; the same one failure) |

`tests/unit/test_param_collector.py` has three failures on this branch (job 11937556): one compares the registry with modules other than this one that
the branch's old base had not registered, two check parameters of other modules (one is `CLUBBConfig.mf_alphturb`). They come from the
branch's old base and are green on main (job 11937692) and in the merged tree of the last row.

## UNCOVERED

Ported routine `set_bc_aeropt_kinne`, from `banked/coverage.txt` and by construction:
- :437-439 and the true arm of :436: the abort when `is_transient` and the date's year differs from the
  year read. Not executed by vote (Q7): it is an error exit of file management and the port has no year
  state. The first operand was true in `transient` (the year matched).
- The `kindex > 0` half of :477 and :491 cannot be false after `MAX(...,1)`; gfortran compiles the two
  tests into one range check, so gcov shows one two-way branch (both ways taken).
- `calculate_time_interpolation_weights` has no port: its three banked weight tables are compared with nothing.
- The hard limit in float32 is not compared with ICON (vote 7 C4). For the default in float32 there are tests of the
  dtype, of finite gradients, of the derivative at tiny divisors (against float64) and of a profile near the largest number.
- The default in float32 with a profile whose sum over the 40 levels is above 3.4e38 / (`overlap_rel_width` * `dz_clim`), 6.8e37 at the
  default widths and 500 m: the scale of the integral ramp is infinite and the weights are 0 or NaN (D-g8, vote 18 S1). ICON's own
  integral stays finite there only where it is smaller than that scale, that is where the column sees less than 1 % of the profile.
- Heights with `|z*rdz_clim + 0.5| >= 2^31` and NaN heights (`INT` is processor-dependent there).
- `MAX(INT(..),1)` cannot tell truncation from floor in any output: both give 1 for negative arguments.
- OpenACC (`lacc=.TRUE.`): CPU build, `set_acc_host_or_device` returns `.FALSE.`.
- More than one domain (`jg > 1`, `n_dom > 1`).
- Single and mixed precision builds of ICON.
- Kinne's real climatology: not on this machine and not to be downloaded (coordinator). Value ranges and
  profile shapes are synthetic; the physical band order (which wavelength each of the 14 / 16 bands is)
  plays no role in the kernel and is a wiring matter.

`calculate_time_interpolation_weights`: all 38 executable lines and both arms executed (256 calls, three
calendars). Not exercised: dates mtime rejects, calendars other than mtime's three.

Routines that are not ported, for the record (`banked/coverage.txt`): `shift_months_bc_aeropt_kinne` never
ran (0 of 22 lines); the multi-year paths of `su_` and `read_` (:104-108, :285-311), the month-range abort
(:727-732), the `_DOM` file names (:737-739) and the timers did not run.

## Votes

Voters: Claude (author), GLM (`mcp__zai__ask_glm`), codex (Slurm, read-only). Majority wins. Prompts and
answers: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/kinne_aerosol_optics/vote{1,2,3}_*`
(codex jobs 11922614, 11922626).

Vote 1:

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| Q1 | time weights: real mtime (ICON's pin, fetched into the build directory) and real `mo_bcs_time_interpolation` (A) or stubs with injected weights (B) | A | A | A | A |
| Q2 | PRIVATE tables: whole file compiled, filled by ICON's own reader from an in-memory stub (A) or only the kernel extracted (B) | A | A | A | A |
| Q3 | copying the tables out: Fortran SUBMODULE, file unchanged, fall back to B if gfortran 10.2 cannot build it (A); one inserted PUBLIC line (B); no export (C) | A | A | B | A, not buildable, so B (see below) |
| Q4 | bands: 14/16 everywhere (A) or plus one 5/3 case (B) | A | B | B | B |
| Q5 | case list as proposed (A) or changed (B) | A | A | B | A; codex's additions were put to vote 2 |
| Q6 | the unguarded 0/0: separate hard-limit-only case `nan_piz0` (A) or none (B) | A | A | A | A |
| Q7 | stale-data abort: UNCOVERED (A) or run in a child process (B) | A | A | B | A |
| Q8 | a table row for `calculate_time_interpolation_weights` (A) or RULES.md only (B) | A | A | A | A |
| Q9 | `-fcheck=bounds` on the coverage build (A), on all builds (B), nowhere (C) | A | A | B | A, replaced by vote 2 W1 |
| Q10 | file names and npz key convention as in aes_tmx (A) | A | A | A | A (without `oracle_state.f90`, which Q3-B makes unnecessary) |
| Q11 | one python process per case (A) or one process, cases separated by domain (B) | A | A | A | A |

Q3: probe job 11922624 (`.../scope2/kinne_aerosol_optics/probe_submodule_11922624.log`) compiled a module
without a `MODULE PROCEDURE` interface and a submodule of it with gfortran 10.2:
`f951: Fatal Error: Module file 'm.smod' has not been generated, either because the module does not contain a MODULE PROCEDURE or there is an error in the module.`
ICON's module has no such interface, so the voted fallback (B) applies.

Vote 2:

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| W1 | bounds checking pollutes the gcov branch list: keep on the coverage build (A), all builds (B), a fourth build `chk` compared bitwise (C) | C | C | C | C |
| W2 | `chk` also gets `-finit-real=snan -finit-integer=-99999` (A) | A | A | A | A |
| W3 | a case with two blocks and `jb = 2` (A) or one block everywhere (B) | B | A | A | A |
| W4 | case `short` with a month lower bound that is not 0 (A) | A | A | A | A (ICON allocates 3..6 for that run, not 3..7 as the question guessed) |
| W5 | keep `subrange`; -999 survival is gfortran behaviour; comparisons on `jcs:jce` only (A) | A | A | A | A |
| W6 | the PUBLIC line after line 33, sha256 + exact diff, coverage line numbers minus one (A) | A | A | A | A |
| W7 | bank `dz_clim` and `rdz_clim`; the reciprocal moves into the port (A) | A | A | A | A |
| W8 | `numpy.random.RandomState` (A) or `default_rng` (B) | A | A | A | A |
| W9 | sizes as listed, about 2-3 MB (A) | A | A | A | A |

Corrections the voters made to my statements, checked in the source: codex, "`su_` and `read_` also do
arithmetic (`rdz_clim`, :134, :351)" is right (rule K3); codex, "the coupler path computes the time
weights and ignores them" is right (:434, K13). GLM asked whether slots 0 and 13 are filled by the
reader itself: yes (:750-765, :786-801), and `su_` zero-fills every table (:164-174).

Vote 3 (fixture and harness details as built; asked together with review round 1):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| X1 | synthetic value ranges and profile shapes as listed under "Fixture design" (A) | A | A | A | A |
| X2 | column geometry: 26 levels, geometric thickness, surface -400..5500 m, the two special columns (A) | A | A | A | A |
| X3 | dates of the small cases; five instants per month in the weight tables, 75 / 60 / 60 dates (A) | A | A | A | A |
| X4 | mtime built once (`gcc -std=gnu99`, gfortran `-cpp -ffree-line-length-none`, both `-O0 -ffp-contract=off`) and linked into all four libraries (A) | A | A | A | A |
| X5 | stub behaviour: messages printed, `finish` aborts, timers off, read stub aborts on anything unexpected (A) | A | A | A | A |
| X6 | the runner's refusals as first built (A) or stricter (B): finite pre-fill everywhere, exact NaN mask in `nan_*`, weights and state checked | A | B | B | B, implemented |
| X7 | npz layout: blocks flattened to columns, reversed vertical order kept, tables as `out_tab_*`, file records kept (A) | A | A | A | A |
| X8 | one domain everywhere, more domains UNCOVERED (A) | A | A | A | A |
| X9 | bank = npz + manifest + coverage report; no gcov listings, no libraries (A) | A | A | A | A |
| X10 | routine-table notes as first written (A) or with banked records and executions told apart (B) | A | B | B | B, implemented |

Vote 4 (proposals from review round 1):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| Y1 | every case gets a column whose profiles are non-zero in all 40 bins (A) | A | A | A | A |
| Y2 | a longwave band with zero optical depth (A) or not, the longwave path has no branch (B) | B | B | B | B |
| Y3 | a second date in the coupler case, results must be identical (A) | A | A | A | A |

GLM's answer to vote 4 came late: five calls returned `429 Rate limit reached for requests` before one
went through (2026-12-23), by which time the two equal votes of Claude and codex had decided each item
and the change was made.

Vote 5 (leftovers, asked with review round 3):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| Z1 | the wrapper passes `lacc=.FALSE.` whenever it passes `opt_from_coupler` and omits both otherwise (A) | A | A | A | A |
| Z2 | keep the bank of job 11922736 although the `coverage` mode of `run_oracle.py` changed afterwards; the rerun at the newer commit must reproduce every array (A), or re-bank everything (B) | A | A | A | A |

Votes 6 and 7 (stage B, the hard port; questions and answers in `vote6_*`, `vote7_*`, codex jobs 11922843,
11922870):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| B1 | module `radiation/icon_kinne_aerosol.py` (A) | A | A | A | A |
| B2 | ICON's names for the function and the tables; `IconKinneTables`, `IconKinneOptics` (A) | A | A | A | A |
| B3 | months as 0-based positions on the tables' month axis (A) or ICON slot numbers (B) | A | A | A | A |
| B4 | `from_coupler` a required argument (A) or default False (B) | A | A | B | A |
| B5 | results in ICON's reversed order (A) | A | A | A | A |
| B6 | `kindex` as an integer as written (A) or tested on the float, cast only inside the table (B) | B | B | B | B |
| B7 | a month position outside the table gives NaN (A) | A | A | A | A |
| B8 | ordered sum by a local `lax.scan` (A) | A | A | A | A |
| B9 | safe denominator in the `tau /= 0` branch (A) | A | A | A | A |
| B10 | meaning of BITWISE: shape, dtype, bytes on `jcs..jce`; NaN by position in `nan_piz0` only (A) | A | A | A | A |
| B11 | weights-only cases printed as NOT COMPARED (A) | A | A | A | A |
| B12 | source-text mutants plus one pytest run in a mutant tree (A) | A | A | A | A |
| B13 | test file `test_icon_kinne_aerosol_oracle.py` (A) | A | A | A | A |
| B14 | jitted on every date, un-jitted on the first (A) | A | A | A | A |
| B15 | blend the 40-level profile, then look up (A) | A | A | A | A |
| B16 | constant 40 with a shape check (A) | A | A | A | A |
| C1 | a negative month position gives NaN too (A) | A | A | A | A |
| C2 | the physics contract ships with the hard port (A) | A | A | A | A |
| C3 | the expected outcome of every mutant is recorded and tested (A) | A | A | A | A |
| C4 | the kernel computes in the precision of its inputs (A) | A | A | A | A |

Vote 8 (end of stage B, design of the smooth default; codex job 11931959):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| E1 | put the one height that shows `z/dz_clim` into a compiled case (A) or record the mutant as not seen (B) | A | A | A | A |
| E2 | one new compiled case `ramps` (A) or synthetic columns against the port only (B) | A | A | A | A (244 kB, see F6) |
| E3 | lookup: `smooth_round` + `blend_integer_index`, centred on the edge (A) or one-sided ramp (B) | A | A | A | A |
| E4 | its width: 0.01 (A), 0.1 (B), 1 level (C) | A | A | A | A |
| E5 | one width for level edges and table top (A) | A | A | A | A |
| E6 | profile integral: ICON's two arms blended, scale = the profile's own integral (A), other (C) | A | A | C (quintic step, safe division) | A, replaced by vote 9 F1 |
| E7 | its width 0.01 (A) | A | A | A | A |
| E8 | albedo: step to an absolute 1e-6 in optical depth (A), 1 % of the column (B), regularised ratio (C) | A | A | A | A |
| E9 | asymmetry factor: the step in the scattering optical depth (A) | A | A | A (with the raw ratio as divisor: done) | A |
| E10 | names `IconKinneConfig`, `ICON_KINNE_HARD_LIMIT`, three excluded fields (A) | A | A | A | A |
| E11 | gaps against compiled ICON, per width, case, column, for the results and the two moments (A) | A | A | A | A |
| E12 | gradient tests inside each ramp (A) | A | A | B (steps sized to the ramp, compare with the hard slope: done) | A |

Vote 9 (stage C; codex job 11932240):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| F1 | E6's blend carries the profile's unit: keep (A), hard at `Q <= 0` (B), quotient times a quintic step (C) | C | C | C | C |
| F2 | the jump for a profile scaled to exactly 0 stays, documented (A) | A | A | A | A |
| F3 | test: profiles times 2**14 change no bit (A) | A | A | A | A |
| F4 | numbers of the gradient tests: eps 1e-5, rtol = atol = 1e-6, smooth slope above 1e-2, hard slope below 1e-12 (A) | A | A | A | A |
| F5 | jit parity bitwise inside `smooth_gaps.py` (A) | A | A | A | A |
| F6 | file names; 244 kB for `ramps.npz` (A) | A | A | A | A |

Vote 10 (leftovers of stage C; codex job 11932635; GLM: `vote10_glm_answer.txt`):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| G1 | a NaN height gives NaN at the default (A) or level 1 as in the hard limit (B) | A | A | A | A |
| G2 | cubic C1 steps for `tau`, quintic for the staircase and the integral (A) or quintic everywhere (B) | A | A | A | A |
| G3 | exact numbers of the fixture `ramps` (A) | A | A | A | A |
| G4 | the eight mutants of `smooth_mutants.py`, outside the test suite (A) | A | A | A | A |

Votes 11 to 19 (stage D; codex jobs 11932991, 11933284, 11933768, 11934152, 11934889, 11936245, 11937557, 11938230; GLM
`d2_glm_answer.txt`, `d9_glm_answer.txt`, `d14_vote_glm_answer.txt`, `d18_vote_glm_answer.txt`; questions in `d1_votes.md`, `d2_votes.md`,
`d4_votes.md`, `d6_votes.md`, `d8_votes.md`, `d9_votes.md`, `d12_votes.md`, `d14_votes.md`, `d18_votes.md`):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| H1 | keep the fixture seeds 20261223 to 20261230, one per case (A) | A | A | A | A |
| H2 | keep the columns that carry a profile without zeros: `clim` 9, `transient` 1, `coupler` 2, `subrange` 2, `bands53` 0, `blocks` 1 and 4, `short` 0, `nan_piz0` 1, `ramps` 0, 1, 2 (A) | A | A | A | A |
| J1 | `Q_table` as a plain sum (A) or the sum of absolute values of vote 8 E6 (B) | A | A | A | A |
| J2 | in the ramps, the quotient formed after the step has cancelled the divisor (A) or step times quotient, float32 failure listed (B) | A | A | A | A |
| J3 | the three new tests and their numbers: integral and optical depth 2e-38 in float32, both derivative modes; slopes on both sides of a zero entry to 1e-3; asymmetry factor 0 at the 368 places (A) | A | A | A | A |
| J4 | eleven mutants of the smooth default instead of eight (A) | A | A | A | A |
| K1 | `step(t)/t` as a polynomial in the module (A) or the shared step divided by `t`, wrong at `t` = 1e-24 in float32 (B) | A | A | A | A |
| K2 | a NaN in a profile entry no layer sees gives NaN at the default (A) or ICON's full weight (B) | A | A | A | A |
| K3 | at the tiny divisors float32 must give float64's forward derivative to 1e-4 relative, 1e-30 absolute; a fourth point, scattering optical depth 1e-30; a NaN test (A) | A | A | A | A |
| K4 | two more mutants, thirteen in all (A) | A | A | A | A |
| M1 | scale of the integral ramp as `(width * dz_clim) * sum`, with a test and a fourteenth mutant (A) or profiles above about 1e34 documented as float64 only (B) | A | A | A | A |
| M2 | float32 loses the smallest shares at both ends of a lookup ramp: keep the repository helpers (A) or a separate lookup (B) | A, then B | A | B | B, see N1 |
| N1 | the lookup ramp written with the two shares apart from the level number, same C2 step (A) or `smooth_round` + `blend_integer_index` of vote 8 E3 (B) | A | A | A | A |
| N2 | the float32 test at both ends of a ramp and two more mutants, sixteen in all (A) | A | A | A | A |
| P1 | the slope of a ramp at a divisor of exactly 0: the ramp's own (A) or 0, documented (B) | A | A | A | A |
| P2 | asymmetry factor where optical depths of opposite sign cancel: keep the ratio, documented (A) or ICON's 0, a jump (B) | A | A | A | A |
| P3 | one test for both and a seventeenth mutant (A) | A | A | A | A |
| R1 | `overlap_rel_width` at most 1, like `level_width` (A) or no bound (B) | A | A | A | A |
| R2 | the test of cancelling optical depths also checks the slope on both sides (A) | A | A | A | A |
| S1 | float32 overflow of the integral ramp's scale (D-g8): comment corrected and limit stated (A), ratio formed without the product (B), scale capped at the largest number (C) | A | A | A | A |
| S2 | the numbers in the tests that no earlier vote names, listed below: accept (A) or change (B) | A | A | B (my text said "one four-layer column", they are two; "other numbers and tolerances are sound") | A, text corrected |
| S3 | the independent check of the default stays outside the repository (A) or is committed as `port/independent_default.py` (B) | B | B | B | B |
| T1 | the loss of optical depth has a second cause, thick layers that step over a thin maximum (D-c14): state both (A) or change the ramp (B) | A | A | A | A |
| T2 | D-g9, the test that each width has a gap would accept a table of explicit zeros, which the script never writes: no change (A) or compare the values (B) | A | A | A | A |
| T3 | D-g10, heights above 1e12 m: stays in rule K2 and under UNCOVERED (A) or also in the docstring (B) | A | A | A | A |

The numbers of S2. `test_icon_kinne_aerosol_smooth.py`: heights 3250.5 m and 20250.5 m, 0.5 m inside the lookup ramps; for the optical-depth
ramps the layer and band nearest to `0.5 * tau_width`; the two-layer column (800 and 200 m, optical depths 1, albedos 0.5 and 1, asymmetry
factors 0.7 and 0.6, longwave 0.1 and 0.4); near the float32 limit a longwave optical depth above 0.05 (exact 0.06); at the ends of a lookup
ramp a layer optical depth between 0 and 2e-6 (1.4e-6 and 1.1e-8); cancelling optical depths: asymmetry factor 0.7 to 1e-12 relative, slope at
0 to 1e-6 relative; zero profile entry: level 21, coarse levels 1 and 39 filled, slope below -1e-3; refused widths 1.5 and -0.01, -1 and 2, NaN.
`test_icon_kinne_aerosol_oracle.py` (no tolerance): `RandomState(7)`, table ranges like the bank's, two equal four-layer columns from 200 m to
30 km and one such column computed by hand, month weights 0.25 and 0.75, coupler path called with months 7 and 8 and weights 0.3 and
0.9, month positions 2 and -1 as illegal ones. The existing helper `icon_gaps.check` compares gaps to 1e-6 relative, 1e-12 absolute.

## Review rounds

Reviewers: codex (Slurm, read-only on the pushed commit) and GLM (pasted code). The author does not
review his own work; stage D was done by another agent than stages A to C. A finding is a hypothesis: each one below was checked before anything changed.

Round 1, commit `f07e55eb61` (codex job 11922665, GLM): codex FIX, GLM FIX.

| # | finding | check | outcome |
|---|---|---|---|
| c1 | in `nan_piz0` an untouched output could not be told from ICON's NaN (NaN pre-fill) | true: `run_oracle.py` skipped the check for `cg_sw` | pre-fill -999 in every case; `check_finite` demands NaN exactly where `tau_sw /= 0` and `piz_sw = 0` (368 places in the bank) |
| c2 | weights and copied state were not checked for finiteness | true | `check_finite` covers every floating-point array |
| c3 | a failing first coverage report was hidden by a succeeding second one | true (`{ a; b; } \|\| fail`) | `&&` chain; the report must hold 7 `RESULT coverage` lines |
| c4 | "the five routines still run" contradicts `shift_months_` never running | true (`banked/coverage.txt`: 0 of 22 lines) | text corrected |
| c5 | bitwise equality of the `chk` build cannot prove that no uninitialised value is read | true | text says what the control can and cannot show |
| c6 | the column description was false for `clim` column 9 | true | text corrected, tops measured on the bank |
| c7 | `clim`'s docstring claimed every arm of the kernel | true (stale-data abort, coupler arms) | docstring corrected |
| c8 | "banked for 250 calls" mixed records and executions | true | table note: 215 banked records, 252 executions |
| g1 | the `nan_*` exemption was wholesale | same as c1, c2 | fixed with them |
| g2 | no single zero longwave band: "its tau = 0 guard" untested | REFUTED: the longwave result is a product (:585-592), there is no guard and no division | no change (vote 4 Y2) |
| g3 | the coupler path ran once | no arm of that path depends on the date, the month slot or the band count; but a second date makes "weights ignored" a banked fact | second date added (vote 4 Y3) |
| g4 | only one column showed clamp-versus-zero above the table | measured: four columns in three cases, and none in `transient`, the only case with 400 m spacing | a flat-profile column in every case (vote 4 Y1) |

Round 2, commit `a91d516e44` (codex job 11922757): all eight round-1 findings FIXED; three new ones; FIX.
GLM: no answer (rate limit).

| # | finding | check | outcome |
|---|---|---|---|
| c9 | "columns 3-8 deviate" from the optical-depth invariant includes column 6, where both sides are 0 | true | text corrected |
| c10 | K2's guard should bound `z rdz_clim + 0.5`, not `z rdz_clim` | true | corrected |
| c11 | the coverage parser printed a RESULT line even for an empty gcov file, so the 7-line check could not fail | true | the parser aborts on a span without executable lines; shown on an empty file (exit 1) and on the real one (exit 0) |

Round 3, commit `89ffd6f485` (codex job 11922777; GLM on a description of the same state): codex "c9
FIXED, c10 FIXED, c11 FIXED ... Remaining defects: None found ... VERDICT: SHIP"; GLM "Remaining real
defects: none ... VERDICT: SHIP". codex noted that the logs it was given did not yet contain a rerun at
`89ffd6f485`; that rerun is job 11922776 (below).

Stage B, hard port at `e1317bad81` (codex job 11932048, answer `reviewB_codex_answer.txt`; GLM on the pasted
code): no arithmetic difference found by codex; codex FIX for the comparison and the tests, GLM FIX for two
defects that are not there.

| # | finding | check | outcome |
|---|---|---|---|
| B-c1 | `1/dz_clim` was never compared with ICON's `rdz_clim` | true | `compare_port.check_case` |
| B-c2 | a bad bank ended with status 1, not the documented 2 | true | `refuse` |
| B-c3 | an empty `jcs..jce` would have passed as BITWISE | true | refused |
| B-c4 | the place of ICON's NaN was trusted, not checked | true | must be exactly `tau /= 0` and `piz = 0` |
| B-c5 | the reversal test accepted a permutation of levels | true | replaced by a hand-computed column, exact |
| B-c6 | the coupler test accepted constant fields and weights that sum to 1 | true | compared with the file path; weights 0.3 and 0.9 |
| B-c7 | the 40-level check was tested for both tables at once | true | one test per table |
| B-c8 | wording: un-jitted run, NaN, sign of the longwave result | true | corrected |
| B-g1 | "the integral is a running sum, not the column total" | REFUTED: the source has four separate loops (:504-530); my listing for GLM had left the loop ends out; 9 of 9 cases are bitwise | none |
| B-g2 | "`take_along_axis` gets an index of the wrong rank" | REFUTED: the heights are `(ncol, klev)` | none |
| B-g3 | `jnp.take` relied on its default mode | true, harmless | `mode="fill"` written out |
| B-g4 | "the coupler path is never exercised" | REFUTED: case `coupler`, two dates | none |

Second look at `6ee19c92d0` (codex job 11932150): all ten points FIXED, case `ramps` is what it says; one new
point, a zero `set_nblks` or `dz_clim` in the bank ended with status 1: fixed in `246313ef04`. GLM, given the
verbatim loops: "Neither earlier BUG stands ... No other BUG. VERDICT: SHIP" (`reviewB_vote7_vote9_glm_answer.txt`).
That file also holds its votes 7 and 9, which came after ten calls refused with `429 Rate limit reached for
requests`; the items had been decided by the two equal votes of Claude and codex, and GLM agrees with all.

Found by the author while writing up stage C: the voted form of the profile-integral ramp carried the unit of
the profile table (vote 9 F1).

Stage D, round 1 at `f272441bd1` (codex job 11932991, answer `d1_codex_answer.txt`): "no hard-limit arithmetic mismatch";
FIX for the smooth default, its first review as code. Measured before anything changed, through the whole kernel
(`d1_findings.py`, job 11933065; the same script after the fix, job 11933099):

| # | finding | check | outcome |
|---|---|---|---|
| D-c1 | `abs(profile)` in the ramp's scale is a kink where a profile entry crosses 0 | true (slopes -1.4e-3 and +1.4e-3); the derivative at 0 was the one of the physical side, so only negative entries were affected | plain sum (vote 12 J1), test `test_no_kink_where_a_profile_entry_is_zero` |
| D-c2 | float32, forward mode: NaN at a profile integral of 2e-38 (0 times an overflowed quotient derivative) | true; reverse mode and float64 were finite | `_faded_quotient` (J2), test at that point |
| D-c3 | the same for an optical depth of 2e-38 in the albedo and the asymmetry factor | true | the same helper, tests with albedo 0 and 0.9 |
| D-c4 | the 368 places where ICON is NaN are counted, but a wrong finite value there would pass | true | `test_asymmetry_is_zero_where_icon_divides_zero_by_zero`, mutant `asymmetry_of_a_black_aerosol` |
| D-c5 | no float32 forward test at tiny divisors | true | the tests of D-c2 and D-c3 |
| D-c6 | "later commits change this file only" had become false | true | corrected |

Stage D, round 2 at `2a0309783d` (codex job 11933284, answer `d2_codex_answer.txt`): all six findings FIXED, three new; FIX.

| # | finding | check | outcome |
|---|---|---|---|
| D-c7 | float32: `t*t` of the cubic step underflows at `t` = 1e-24 before the division by `t`; the derivative of the asymmetry factor is 6e-18 instead of 3e-18 | true: mutant `step_divided_by_t` fails three of the four tests at tiny divisors | polynomials with the division carried out (vote 13 K1); the tests compare with float64 |
| D-c8 | a NaN in a profile entry no layer sees switches the ramp off silently | true: mutant `nan_scale_ignored` | NaN (K2), test |
| D-c9 | the independent numpy reference still used the absolute sum | true | corrected (now `port/independent_default.py`); same 8.9e-14 |

Stage D, round 3 at `332bcea8f0` (codex job 11933768, answer `d4_codex_answer.txt`): the three findings of round 2 FIXED,
two new, both in float32; FIX. Measured by `d5_findings.py` (job 11933800; after the fix 11933927).

| # | finding | check | outcome |
|---|---|---|---|
| D-c10 | float32: near the upper end of a lookup ramp the level index 39 + share rounds to 40 and the slope is 0 instead of -6.3e-6 per m | true, but REFUTED as a defect: over all 3073 float32 heights of that ramp the largest slope error is 2.4e-4 per m, 0.12 % of the peak slope; moving the height by half a float32 spacing (1 mm) changes the exact slope by up to 1.7e-4 per m. At the named height it moves the exact slope between -4.2e-6 and -8.8e-6 | none at first (vote 14 M2); gone with D-c13: now 1.45e-5 per m, and -6.3e-6 at the named height |
| D-c11 | float32: a profile of 1e36 seen by one 100 m layer gives no aerosol, because the integral over the table overflows | true. In a column of 20 km ICON's own integral overflows as well, from 2e34 on, in the hard form too | product reordered (M1), test, mutant `ramp_overflows_first` |
| D-c12 | the UNCOVERED list understated the float32 tests | true | corrected |

Stage D, round 4 at `c0121b14da` (codex job 11934152, answer `d6_codex_answer.txt`): the refutation of D-c10 accepted for the slope,
D-c11 and D-c12 FIXED, one new; FIX.

| # | finding | check | outcome |
|---|---|---|---|
| D-c13 | float32: at the start of a lookup ramp a share of 1.4e-6 added to the level number 39 is rounded away; the layer has optical depth 0, albedo 1 and asymmetry 0 instead of 1.4e-6, 0.9 and 0.7 | true: the mutant `share_added_to_the_level` fails the test at that point | the shares are formed apart from the level number (votes M2, N1); test at both ends of a ramp |

GLM's first review of stage D, on the code of `ec3702f956` (request `d2_glm_request.md`, answer `d2_glm_answer.txt`): "Port
arithmetic: I found no discrepancy"; FIX.

| # | finding | check | outcome |
|---|---|---|---|
| D-g1 | the gap test runs `smooth_gaps.py --write` on the committed table and so overwrites it | REFUTED: `icon_gaps.measure` appends the path of a temporary file to the arguments (`tests/atmosphere/conftest.py`, `_measure`); the committed table is only read. A changed ramp did fail four gap tests against the old table (job 11932309), and the job tree, which refuses to run when dirty, stayed clean | none |
| D-g2 | at a divisor of exactly 0 the derivative is 0, the ramp's slope is `3x/w**2` | true for optical depths of opposite sign that cancel; with non-negative tables `x` is 0 there | the ramp's own slope (vote 16 P1), test, mutant `no_slope_at_zero` |
| D-g3 | there the asymmetry factor differs from ICON's 0 and no text says so | true | docstring, table above, test (P2, P3) |

Stage D, round 5 at `9b3b0ce41f`: codex (job 11935367, answer `d9_codex_answer.txt`) "No new BUG, RISK or NIT ... VERDICT: SHIP"; GLM
(request `d9_glm_request_final.md`, answer `d9_glm_answer.txt`) "Term by term I found no fault", FIX for one point.

| # | finding | check | outcome |
|---|---|---|---|
| D-g4 | `jnp.abs` has derivative 0 at 0, so the slope at a divisor of 0 is still 0 and the new test cannot pass | REFUTED: the installed JAX 0.9.1 defines it as 1 there (`_abs_jvp_rule`: `select(ge(x, 0), g, neg(g))`; job 11936244 prints `slope of abs at 0: 1.0`), and the test passed (job 11935369). But the ramp should not rest on that convention | written out as `where(y < 0, -y, y)` |
| D-g5 | the slope there is one-sided, it jumps by `6x/w**2` | REFUTED: the sign of the divisor makes the ramp proportional to `y` on both sides | the test now checks both sides (vote 17 R2) |
| D-g6 | "a C2 step": the weight is only C1 where the integral is 0 | true | docstring, list above |
| D-g7 | `overlap_rel_width` has no upper bound; at 2 no column reaches ICON's normalisation | true | refused above 1 (vote 17 R1), test |

GLM also suggests a note on the float32 loss of small shares at the definition of `smooth_round` / `blend_integer_index`: that is
an existing file, see OPEN FOR COORDINATOR.

Stage D, round 6 at `425adf834a`: codex (job 11937341, answer `d12_codex_answer.txt`) "New findings: None ... VERDICT: SHIP", and it
confirms the refutations of D-g4 and D-g5; GLM (request `d12_glm_request_final.md`, answer `d12_glm_answer.txt`) FIX for one point.
Measured by `d14_finding.py` (job 11937554).

| # | finding | check | outcome |
|---|---|---|---|
| D-g8 | float32: the scale of the integral ramp still overflows before the integral where a column holds less than 5 m of air inside the profile; with an amplitude of 8.5e37 in level 1 and two layers of 2 m the weights are 0 instead of 0.47 each | true: 0.942 up to an amplitude of 6.8e37 and 0 above it; float64 gives 0.942 throughout. The comment in the code denied it. Aerosol extinction is nowhere near 1e37 in any unit; with layers of 100 m the hard form is NaN at 6.8e37 as well, and at 8.5e36 | comment corrected, limit in the docstring and under UNCOVERED; no guard that would never act (vote 18 S1, unanimous) |

Settled before round 7, from the coordinator's list of audit points: the numbers in the tests voted on (vote 18 S2), the difference from
ICON under XLA's ordinary flags measured, the independent check committed (S3), the merge with today's main tested.

Stage D, round 7 at `b67237a21c`: GLM (request `d16_glm_request.md`, answer `d16_glm_answer.txt`) "No BUG, no RISK found ... VERDICT: SHIP", two
NITs; codex (job 11937901, answer `d16_codex_answer.txt`) finds the code, the independent reference, the votes and the logs in order, and
FIX for texts, one of them in the draft of the pull request.

| # | finding | check | outcome |
|---|---|---|---|
| D-c14 | "a column loses optical depth only with a surface near the top of the aerosol layer" is false: 1000 m layers from sea level step over a 500 m level that holds 399 of 400 parts of the profile | true: column optical depth 0.1 instead of 0.2; with 500 m layers, or with 98 parts instead of 399, 0.2 (job 11938124) | both causes stated below and in the pull request (vote 19 T1) |
| D-c15 | "unless the column holds less than 5 m of air inside the profile" (float32 limit) has the same gap | true | UNCOVERED corrected |
| D-c16 | the absolute 5.6e-17 holds for the jitted runs, un-jitted it is 1.1e-16 | true | both given, job 11938124 |
| D-c17 | the draft named the optical depth where the asymmetry factor's ramp is in the scattering optical depth | true | corrected in the pull request |
| D-g9 | `test_every_width_field_has_a_gap_in_the_bank` accepts a table of explicit zeros | REFUTED: `smooth_gaps.py` stores non-zero gaps only, an unmoved quantity is an empty dict and fails the test; the gap test compares the table with measured values | none (vote 19 T2) |
| D-g10 | above 1e12 m gfortran's `INT` wraps and ICON reads level 1, the port gives 0; not in the docstring | true, recorded under rule K2 and UNCOVERED; not a height of an atmosphere | none (vote 19 T3) |

## HANDOFF

Stages A, B and C were finished on 2026-12-24. Stage D (review by codex and GLM, then the pull request) was done by an
agent that did not write the code. Next: stage E, the independent audit.

- Branch `feat/icon2-kinne_aerosol_optics`, pushed. Main commits: `07635986a6` harness, `a91d516e44` bank,
  `e1317bad81` hard port, `b5cdf58ee1` and `6ee19c92d0` stage-B review fixes and the case `ramps`, `246313ef04` smooth
  default, `c11dd90e2f` unit-free integral ramp, `406334c356` gap table and smooth mutants, `ec3702f956`,
  `5f18a35cfc`, `4e69b3ff57`, `ca48bd0d67`, `7dec291474`, `3f8b2f5903` and `3e5cce3da9` stage-D review fixes (the last one changes
  comments, the docstring and adds a script).
- The verdicts of codex and GLM on the final head are in `verdicts.txt` in the log directory and in the pull request, not here:
  writing them into this file would change the head they are about.
- Edit tree `/burg-archive/glab/users/pg2328/_icon2_kinne_aerosol_optics_edit`, job tree
  `/burg-archive/glab/users/pg2328/_icon2_kinne_aerosol_optics_job` (detached), build directory
  `/burg-archive/glab/users/pg2328/_icon2_build/kinne_aerosol_optics` (`ext/mtime`, `logs/`, `out/`), prompts,
  answers, logs and job ids in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/kinne_aerosol_optics/`
  (stage D: `d*`). The throwaway mutant tree is removed.
- Files outside the harness: `packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_kinne_aerosol.py`,
  `tests/atmosphere/test_icon_kinne_aerosol_oracle.py`, `tests/atmosphere/test_icon_kinne_aerosol_smooth.py`,
  `tests/atmosphere/icon_kinne_smooth_gaps.json`, `docs/icon_port/schemes/kinne_aerosol_optics.json`,
  `scripts/cluster/icon_physics/build_run_kinne_oracle.sbatch`, and ONE line in the only existing file that
  changes: `packages/ml/legoesm/training/param_collector.py`, directly after
  `"legoesm.ocean.physics.tidal_forcing"`.

Known limits of the default (all recorded, decided by vote):
- a mode whose column sees less than 1 % of its profile loses optical depth against ICON (half of it at 0.5 %). This happens where the
  surface lies near the top of the aerosol layer (high terrain, a profile confined to the lowest kilometres), and where model layers thicker
  than the climatology's spacing step over a thin maximum (D-c14); the synthetic bank cannot say how often in Kinne's data.
- the lookup has zero gradient in height over 99 % of each level: ICON's function is a staircase, the ramp is 1 % wide
  (vote 8 E4). `level_width = 1` interpolates between level centres.
- `tau_width` is an absolute optical depth, not 1 % of something (vote 8 E8 gives the reason).
- where the single-scattering albedo is 0 and the optical depth is not, ICON's asymmetry factor is NaN and the default's 0.
The rule check `test_no_canonical_formula_reimpl[exner_potential_temperature]` is red for two files under
`atmosphere/idealized/`, not for this branch; it is red on main as well (job 11937692 at `fce314a316`: `1 failed, 73 passed`, the same two files). The three failures of
`tests/unit/test_param_collector.py` come from the branch's old base and are gone with today's main.

Open votes: none. Open remarks: GLM's note on `core.smooth` (item 5 below). UNASKED: none; the two choices of stage A that had only been seen
by the reviewers were voted on in vote 11, the remaining numbers in the tests in vote 18.

OPEN FOR COORDINATOR:
1. DECIDED (coordinator, 2026-12-24): `calculate_time_interpolation_weights`
   (`src/shared/mo_bcs_time_interpolation.f90`) is not ported here; the kernel takes its two month positions and two
   weights as plain arguments. The bank would support a bitwise port (216 records, three calendars, both arms).
2. ICON's kernel has no guard for a single-scattering albedo of 0 with a non-zero optical depth: the
   asymmetry factor becomes NaN (:663-665, case `nan_piz0`). The hard limit reproduces it; the default gives 0
   there (vote 8 E9). This is a difference from ICON in exactly that situation.
3. The build needs ICON's pinned libmtime, which is absent from the ICON checkout (`externals/mtime` is
   empty). It was cloned (source code, no data) into this scheme's build directory; two other schemes
   cloned the same commit into theirs. A shared `ext/` would avoid the copies.
4. Kinne's real files are not on this machine and no reader is ported (coordinator's note). Band order
   and wavelength mapping, the reader, the choice between this per-band path and the repo's gray Kinne
   path (double counting), and any consumer are wiring questions outside this branch.
5. `core.smooth.smooth_round` with `blend_integer_index` (used by `gravity_wave_drag/e3sm_cam.py`) adds the share of a ramp to the level
   number: in float32 shares below about 2e-6 are lost at level 40, and the slope with them (D-c10, D-c13). This port no longer uses the pair.
   Whether that matters for its other user, or the helpers get a note, is a decision about existing code.
