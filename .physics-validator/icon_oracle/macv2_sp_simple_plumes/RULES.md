# ICON MACv2-SP simple plumes: compiled oracle and ForTress rules (CLAUDE.md RULE 6)

Status: **stages A to D done** (D: adversarial review by codex and GLM, pull request): compiled oracle and banked fixtures; the JAX port
`packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_macv2sp.py`, byte-identical to compiled ICON at the
hard limit (with glibc's math functions called back, two XLA flags, and subnormal numbers counted as zero; as shipped, with
XLA's own functions and no flags, the largest relative difference over the whole bank is 2.8e-13, job 11939566, and
6.4e-16 with the two flags, job 11939567; the test allows 1e-11); its smooth default with recorded gaps and gradient tests. Not wired into any model.
Read the section HANDOFF at the end first.

The scheme is ICON's analytic anthropogenic aerosol, "MACv2-SP" (Stevens et al. 2017, GMD 10, 433-452): nine
plumes, each two rotated Gaussians in longitude and latitude, a beta-function vertical profile below 15 km, a
52-step annual cycle times a yearly weight, Angstrom scaling in wavelength. It adds the plume optics to a
background aerosol and gives the ratio `dNovrN` used for the Twomey effect. ICON has two variants of the same
formulas: `src/atm_phy_bcs/mo_bc_aeropt_splumes.f90` (NWP physics) and
`src/atm_phy_bcs/mo_bc_aeropt_splumes_opt.f90` (AES physics). They differ in the order of some floating-point
operations and in the week they select for a date, so they are two oracles.

Oracle: ICON release-2026.10-public `7de853356c97db40d9f57105c58e72c3bf822cb0`, gfortran 10.2.0
`-O0 -ffp-contract=off`, glibc 2.28, working precision `wp` = radiation precision `rp` = 64 bit, no OpenACC, no MPI.
Harness: `prepare.py`, `shims.f90`, `oracle_wrapper.f90`, `fixtures.py`, `run_oracle.py`,
`scripts/cluster/icon_physics/build_run_macv2sp_oracle.sbatch`. Banked: `banked/` (2.2 MB).
Port scripts: `port/compare_port.py` (hard limit against the bank, mutants), `port/smooth_gaps.py` (gaps of the
default). Tests: `tests/atmosphere/test_icon_macv2sp_oracle.py`, `tests/atmosphere/test_icon_macv2sp_smooth.py`.
Routine table: `docs/icon_port/schemes/macv2_sp_simple_plumes.json`.

## Scope: the 17 routines of the two files (vote D9)

| file | line | routine | decision |
|---|---|---|---|
| NWP | 193 | `set_time_weight` | port |
| NWP | 235 | `sp_plume_profile_550` | port |
| NWP | 397 | `sp_aop_profile_wavelength` | port |
| NWP | 479 | `add_bc_aeropt_splumes` | port (interface: level reversal, degrees, band wavelength, mixing) |
| NWP | 650 | `cloud_num_scaling_factor` | port |
| AES | 200 | `set_time_weight` | port |
| AES | 239 | `sp_aop_profile` | port |
| AES | 439 | `precalc_sp_aop_profile` | port |
| AES | 519 | `add_bc_aeropt_splumes_opt` | port (interface) |
| NWP | 79 | `setup_bc_aeropt_splumes` | not applicable: NetCDF reader of the parameter table, no arithmetic |
| NWP | 782, 832, 890 | `read_1d_wrapper`, `read_2d_wrapper`, `read_3d_wrapper` | not applicable: reader with a dimension check |
| AES | 74 | `setup_bc_aeropt_splumes_opt` | not applicable: NetCDF reader |
| AES | 666, 716, 774 | `read_1d_wrapper`, `read_2d_wrapper`, `read_3d_wrapper` | not applicable: reader with a dimension check |

No routine of the two files is surface-model code. The parameter table enters the kernels as arrays.
`mo_bc_aeropt_splumes_memory.f90` (storage of the AES geometry factors in ICON's variable lists) is not part of
the scheme's file list; its three routines are framework.

**Search before building (RULE 4).** Searched `packages`, `src`, `tests`, `scripts`, `docs`, `.physics-validator`
for `nplumes|sig_lat|year_weight|ann_cycle|ftr_weight|dNovrN|aod_spmx|aod_fmbg|macv2|simple.?plume|splumes`, and
`packages`, `src` for `twomey|cdnc|cloud_num_fac|angstrom`. Found, of the same lineage:
`scripts/data/adapt_cmip6_aerosol.py`, a NumPy port of the REFERENCE routine `sp_aop_profile`
(`mo_simple_plumes_v1.f90`, input4MIPs) in column form (no vertical profile, no `dNovrN`), with its own oracle
`scripts/validate/macv2sp_oracle.F90` and test `tests/unit/test_adapt_cmip6_aerosol.py`. It is an offline script
that builds monthly forcing files; it is not a model kernel and it is not JAX. The scout file says
"no code of this lineage in the repo"; that is wrong. See OPEN FOR COORDINATOR item 1. No JAX plume kernel and no
Twomey ratio exists in `packages/`.

## Oracle build

| id | what | how | where |
|---|---|---|---|
| O1 | the two scheme modules | compiled WHOLE from the pinned files (sha256 checked). Their kernels are PRIVATE, so the blank line 32 of each file, directly after the module's own `PUBLIC` statement, is replaced by a second `PUBLIC` statement. Nothing else differs and line numbers are unchanged (the script checks that line 32 is the only difference). | `prepare.py`, `banked/manifest.txt` (`prepare:` lines) |
| O2 | NetCDF reader (`mo_read_interface`, `mo_read_netcdf_broadcast_2`) | in-memory stand-in. Python reads ICON's `data/MACv2.0-SP_v1.nc` (float32 widened to float64, exact) and hands each variable over with the dimensions the netCDF Fortran interface reports (file order reversed) and the file's data order, as `mo_read_netcdf_broadcast_2.f90:762-824` does. ICON's own `read_*_wrapper` dimension checks then run. The stand-in stops on another file name than `MACv2.0-SP_v1.nc`. | `shims.f90`, `run_oracle.py::put_table` |
| O3 | AES storage (`mo_bc_aeropt_splumes_memory`) | its type and its size PARAMETERs (`nplumes=9, nfeatures=2, ntimes=52, nyears=251`) are copied byte for byte (file lines 45-54 and 57-61, sha256 in the manifest) into an include file. The geometry factors start at ICON's initial value -99999 (memory file :151). | `prepare.py`, `shims.f90` |
| O4 | calendar (`mtime`) | libmtime is not in this checkout. A stand-in `datetime` carries the year and three numbers supplied by the caller: day of year, days in the year, seconds elapsed in the day. **The calendar is not part of the oracle; these numbers are inputs of the port.** Day of year 1 is 1 January: ICON's own callers subtract 1 to count from 0 (`mo_bc_greenhouse_gases.f90:144`, `mo_ensemble_pert_config.f90:1107`); this was read off ICON code, not off libmtime. | `shims.f90` |
| O5 | other framework modules | `finish` prints the message and stops with exit status 1; `p_patch` holds only the cell-centre longitude and latitude in radians; `assert_acc_device_only` does nothing; `mo_mpi` and `mo_atm_phy_nwp_config` are imported by the files but never used. | `shims.f90` |
| O6 | real ICON sources besides the two modules | `src/shared/mo_kind.f90`; libiconmath `a66ba16b` `mo_math_constants.f90` (`rad2deg`); fortran-support `f15d8eb5` `mo_iconlib_kind.F90`. | sbatch |
| O7 | wrapper | BIND(C) entries that pass arrays through: kernels (`oracle_nwp_time_weight`, `_plume`, `_wavelength`, `oracle_aes_time_weight`, `_precalc`, `_profile`) and public interfaces (`oracle_nwp_add`, `_cloud_num`, `oracle_aes_add`). No arithmetic of the scheme is repeated. | `oracle_wrapper.f90` |
| O8 | builds | `oracle` (`-O0 -ffp-contract=off`), `r8` (`+ -fdefault-real-8`, the control), `cov` (`+ --coverage`). | sbatch |

## Fixture design (votes D4-D7, F1-F4, S3)

Four parameter tables, one process per table:
- `real`: ICON's `data/MACv2.0-SP_v1.nc` (sha256 `57a68b18...`, 18960 bytes, licence CC-BY-4.0 per ICON's
  `REUSE.toml`). **Its `year_weight` is data for 167 years, 1850-2016, and the netCDF fill value 9.96921e36 for the
  84 years 2017-2100.** All dates of this table stay inside the years with data.
- `synthetic`: the real table with deterministic factors and offsets, so that index mix-ups show (the real file
  has `angstrom = 2` and `asy550 = 0.63` for all nine plumes). Asserted by the generator: the per-plume scalars
  differ between plumes, east and west widths differ for every feature, the year weights of a plume differ between
  all years, the annual cycle of a feature between all weeks. Plume positions are kept. `beta_a(2) = 2` exactly.
  The years 2017-2100 get a linear ramp, so the year index is exercised up to 2100.
- `clamp`: designed and unphysical (a plume of negative optical depth). It makes the guards of
  `cloud_num_scaling_factor` bind; only cloud-number outputs are banked from it.
- `switch` (added in stage C, vote S3): inputs inside the smoothing bands of the port, which the first three tables
  miss (their lowest level is 234 m above the surface). The synthetic table with no background plume depth, with
  `beta_b = 1.5` for plume 4 (infinite slope of its profile at 15 km) and with plume 1 turned into one feature of
  negative optical depth that is alone in 1850-1865: its yearly weights set `dNovrN` at its centre to 1, 1/3, 0.1 and
  1e-6, the last three at -1.5 %, -0.4 %, 0, +0.4 % and +1.5 %, so that `cloud_num_fac` lies next to 3, next to 0.1
  and next to the floor. The realised factors agree with the designed ones to 3e-9 relative (asserted to 1e-6).

Geometry of the tables `real`, `synthetic`, `clamp`: 36 columns, 16 levels, half levels `z_sfc + (30 km - z_sfc) (k/16)^1.5`
(the upper levels lie above 15 km), surfaces 0, 300, 1500, 5000 and -400 m.
- columns 0-8: the nine plume centres (longitude offset exactly 0 for the own plume);
- 9-12: offset from plume 1 exactly +260 and -260 degrees and the first longitude beyond each (plume 1 wraps at
  260 degrees, the others at 180);
- 13-16: the same at 180 degrees for plume 3; 17-18: one representable step east and west of plume 4, 4
  degrees north of it (vote Y22; until stage D at its centre latitude, where the widths do not matter);
- 19-20: the poles; 21-27 random in [-180, 180); 28-35 random in [0, 360).
- column 21: the three lowest levels lie below the orography argument; column 22: a level exactly at the
  orography; column 23: a level exactly at 15000 m; column 24: lowest level at `z = -0.0`, next at `+0.0`;
  the other -400 m columns (4, 9, 14, 19, 29, 34) have a lowest level with `z < 0`.
Every intended longitude offset is asserted on the realised floating-point values.

Geometry of the table `switch`: 16 columns, 16 levels, surface 0 m. Column 0: centre of plume 1. Column 1: on the
longitude of plume 4 (offset exactly 0) and 4 degrees north of it: the only kernel column that shows on which side a
zero offset falls (T10). Columns 2-15 lie near plume 4. Columns 2-6: lowest level at 2, 5, 20, 60, 120 m. Columns 7-10: a
level 2, 6, 60, 140 m below 15 km. Columns 11-14: lowest level 2, 5, 50, 140 m below the orography argument. Column
15: lowest level 1 mm above sea level.

Dates: 12 edge dates and every day of 2005 and of 2012 at 00:00 (743 banked dates for AES, 744 for NWP; one of
them, 2012-12-24 00:00, is both an edge date and a day of the sweep and is banked twice; the synthetic
table adds three dates in 2024 and 2100, and 2100-12-31 for NWP; the table `switch` has the 12 edge dates for AES and
one more for NWP). Edge dates include 1851-01-01, 2000-02-29,
2012-12-24 (AES week 52), 2012-12-31 23:59:59 (AES reads week 1 of 2013), 2016-12-30 23:59:59, and
2005-04-01 05:59:59 / 06:00:00 (the AES week index changes between them: (91 + 0.25) / 365 = 0.25 exactly).
Profiles at kernel level are banked for 2005-07-01 12:00, 1851-01-01 and 2012-12-24; interface optics for
2005-07-01 12:00.

Bands at the interfaces: the 14 shortwave bands of ICON's `data/rrtmgp-gas-sw-g112.nc`
(`bnd_limits_wavenumber`, 820-50000 cm-1) plus four zero-width bands at 1e7/550, 1e7/700, 1e7/300, 1e7/3470 cm-1.
Wavelengths at kernel level: 300, 550, 700 minus one step, 700, 700 plus one step, 3470 nm.
Background optics for the mixing: uniform random optical depth in [0, 0.3], single-scattering albedo in [0.7, 1],
asymmetry in [0.5, 0.8]; columns 0 and 1 are all zero.

Harness rules: the block is declared with 3 extra columns (`jcs = 2`). Unused input columns hold NaN. The unused
columns of every buffer ICON may write are prefilled (-777; the AES geometry factors with ICON's -99999), and each
call checks that they are untouched. Pure outputs (time weights of both variants, `aod_550`, `dNovrN`, wavelength
profiles, geometry factors, `cloud_num_fac`, `x_cdnc`) are prefilled inside `jcs:jce` too (the AES module time
weights through the wrapper), and no oracle OUTPUT is banked that is still at its prefill, non-finite, or of
fill-value size (>= 1e30). The banked parameter tables are the tables as ICON reads them: `par_year_weight` of
`real.npz` and `clamp.npz` holds the file's fill value for 2017-2100 (`in_valid_years` = 167). The optics arrays
of the two interfaces are `INTENT(INOUT)` and enter with the background: an assignment ICON skipped there would
not be detected by a prefill. Only the active columns are banked.

Stop cases (dates outside the table) run in their own process, because ICON stops the model:
`banked/abort_cases.txt`. Nine cases; each must stop with ICON's own message
(NWP `finish(... 'time index out of bounds')`, AES `STOP 'Time out of bounds in set_time_weight'`).
The NWP exit status 1 is the stand-in's; the AES `STOP` exits with status 0.

## Bank layout (vote D8)

`banked/{real,synthetic,clamp,switch}.npz`. Prefix `par_` = parameter table, `in_` = inputs, `out_` = what compiled
ICON returned. Shapes are ICON's Fortran index order: `par_*` per plume `(9,)`, per feature `(2, 9)`,
`par_year_weight (251, 9)` (year index 0 = 1850), `par_ann_cycle (2, 52, 9)`. The table lists the 36 columns of the
first three tables; `switch` has the same arrays with 16 columns, 13 NWP and 12 AES dates.

| array | shape | orientation / meaning |
|---|---|---|
| `in_lon`, `in_lat` | (36,) | degrees, kernel inputs |
| `in_z`, `in_dz` | (36, 16) | kernel inputs, **index 0 = lowest level** (ICON's `z_fl_vr`, `dz_vr`) |
| `in_oro` | (36,) | orography argument of the kernels = surface height argument of the interfaces |
| `in_lon_rad`, `in_lat_rad` | (36,) | radians, interface inputs (cell centres in [-pi, pi)) |
| `in_zf`, `in_dz_td` | (36, 16) | interface inputs, **index 0 = top level** (ICON's model order) |
| `in_bg_aod/ssa/asy`, `out_*_add_aod/ssa/asy` | (36, 16, 18) | optics at the interfaces, **index 0 = lowest level** (ICON's `_vr` arrays are mixed directly with the bottom-up plume profile, NWP :617-634, AES :631-647) |
| `in_wv1`, `in_wv2` | (18,) | band limits [cm-1] |
| `in_dates_nwp`, `in_dates_aes` | (744, 4) and (743, 4) real; (748, 4) and (746, 4) synthetic | year, day of year, days in year, seconds in the day |
| `in_aes_year_fr` | (743,) real, (746,) synthetic | fractional year given to the AES kernels |
| `out_nwp_time_weight`, `_bg`; `out_aes_time_weight`, `_bg` | (n, 2, 9) | per date, (feature, plume) |
| `out_nwp_aod_550` | (3, 36, 16, 9) | per kernel date; 550 nm optical depth per level (index 0 = lowest) and plume |
| `out_nwp_dnovrn`, `out_aes_dnovrn` | (3, 36) | per kernel date |
| `out_nwp_wl_*`, `out_aes_wl_*` | (6, 36, 16) | per wavelength of `in_lambdas`, date `in_full_date`, index 0 = lowest level |
| `out_aes_f1..f4` | (36, 9) | geometry factors from the kernel (degrees); `out_aes_add_f1..f4` from the interface (radians) |
| `out_aes_add_x_cdnc` | (36,) | `x_cdnc` of the AES interface |
| `in_cloud_num_pairs`, `out_cloud_num_fac` | (n, 2, 4), (n, 36) | (local date, reference date) and the NWP scaling factor |

Other banked files: `manifest.txt` (all source shas, compiler, flags, glibc, CPU, library sha256, input-file
sha256, harness sha256, the `prepare:` lines, sha256 of the banked `.npz`), `coverage.txt`, `abort_cases.txt`,
`libm_sites.txt`. Size: `real.npz` 845005, `synthetic.npz` 951155, `clamp.npz` 17122, `switch.npz` 390858 bytes;
2.2 MB in all.

## Results of the oracle

The bank in force: `real.npz`, `synthetic.npz` and `clamp.npz` were written by job 11939560 (commit 6f45502e74, `FIRST_BANK=1`)
after columns 17 and 18 had moved (vote Y22); they differ from the files before in these two columns only (array by array, 27, 27
and 4 arrays), and coverage, stop cases and libm call sites did not change. Proof: job 11939562 (commit 5722d6ecc2, log
`oracle_11939562.log`): `banked: RESULT compare BITWISE (239 arrays, 4 files)`, `RESULT aborts ALL STOPPED: 9 cases` three times,
`ORACLE_JOB_DONE`; `banked/manifest.txt` is the manifest of that job. The NOTE lines quoted below from older logs are the same in its log.

`switch.npz` was written by job 11932157 (commit 5e4daed5bd, `FIRST_BANK=1`), in which the other three files came out
byte-identical to the bank (`cmp`). Proof that a fresh build reproduces all four: job 11932200 (commit f473eabe7a, log
`oracle_11932200.log`): `banked: RESULT compare BITWISE (239 arrays, 4 files)`, the same line for the control build and
the coverage build, `RESULT aborts ALL STOPPED: 9 cases` three times, `ORACLE_JOB_DONE`; coverage, stop cases and libm
call sites unchanged. Job 11934866 repeated that proof after the harness checks added in stage D. The rest of this section is stage A's record of
the first three tables.

The first bank was written by job 11922773 (commit 27ea2803a0, log
`icon_port_jobs/scope2/macv2_sp_simple_plumes/oracle_11922773.log`); the lines below are quoted from that log.
`real.npz` and `clamp.npz` are byte-identical to the ones first written by job 11922682; `synthetic.npz` was
regenerated after the synthetic table changed (review 3). Every later job rebuilds everything and must reproduce
the bank; since stage D (job 11934866, commit 63d847e4e7) it also compares coverage and call sites with the bank.

- `RESULT compare BITWISE (170 arrays, 3 files)` for oracle against the `-fdefault-real-8` control. The two
  libraries are byte-identical (`built oracle: 2ebedc505bdc986e`, `built r8: 2ebedc505bdc986e`): the flag does not
  change the generated code (the one default-real literal found, `-1.` at opt :505-506, is exact in both kinds).
- `RESULT compare BITWISE (170 arrays, 3 files)` for oracle against the coverage build.
- `RESULT aborts ALL STOPPED: 9 cases` in each of the three builds.
- `RESULT fixtures real: 29 oracle arrays, 155088 values`, `synthetic: 29 oracle arrays, 155376 values`,
  `clamp: 2 oracle arrays, 252 values`.
- Real table: `cloud_num_fac min 0.728897 max 1.37194; values at the lower clamp 0.1: 0, at the upper clamp 3: 0,
  of 216`. Synthetic: `min 0.726784 max 1.37593`, no limit reached either (252 values). The limits do not bind
  with these two tables on these columns.
- Clamp table, centre of plume 1: `kernel dNovrN 2005 / 1850 / 1851 = 1.0112103400556998 /
  3.4278270713879606e-15 / 9.853747388460442e-07`; `cloud_num_fac` for (local, reference) = (2005, 1850) `3.0`,
  (1850, 2005) `0.1`, (1851, 1850) `0.9853747388460443` (the 1e-6 floor is the denominator and the result lies
  inside the limits, so the value of the floor is pinned), (1850, 1850) `0.1` (it would be 1 without the floor).
- `AES: the interface (its own year fraction) and the kernel (banked aes_year_fr) select bitwise equal time
  weights on 740 dates` (real; 743 synthetic).
- `AES f3 == f1 and f4 == f2 bitwise: True`.
- `NWP aod_550: 0 negative zeros and 0 negative values among 15552` (real), `3 negative zeros and 0 negative
  values among 15552` (synthetic: the level at `z = -0.0` with `beta_a(2) = 2`); kernel `dNovrN` between 1.0 and
  1.376787926348695 (real) and up to 1.3944031900683713 (synthetic).
- The two variants at kernel level on the one banked date where they select the same weights:
  `kernel date (1851, 1, 365, 0): NWP and AES have the same time weights; their dNovrN is bitwise equal in 36 of 36
  columns` (both tables of this bank). With the earlier synthetic table the same line read `35 of 36 columns,
  largest difference 2.220446049250313e-16` (job 11922758): the two variants are NOT the same floating-point
  expression (T12, T13), and equality on this bank's `dNovrN` does not show that one order serves both.
- Both interfaces return the background unchanged for a date in 1850; the AES interface does not write `x_cdnc`
  then. This also holds for the synthetic table, whose 1850 weights are not zero: the skip is the year test
  (`year > 1850`), not the weight.
- Coverage (`banked/coverage.txt`): every line of the nine ported routines is executed; all branches of the five
  NWP routines are taken; the AES routines have 12 never-taken branches, listed under UNCOVERED.

## Translation rules

Read off the Fortran and the disassembly (`banked/libm_sites.txt`; constants identified by reading `.rodata`) in stage
A and tested by the port in stage B. On its first run (job 11931968, commit 65040e9657) the port matched every banked
value except 20 subnormal ones (rule T23): no rule T1-T22 had to be revised. The audit record is in the next section.

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| T1 | `eta**(beta_a-1._wp)`, `(1._wp-eta)**(beta_b-1._wp)` | real exponent, real(8), -O0: two `pow` calls per level (`pow pow` in both profile routines) | glibc `pow` hook; form the exponent first |
| T2 | `(lon1)**2`, `sig**2` | integer exponent 2: no call in the routine | `x * x` |
| T3 | `lfactor**4` | integer exponent 4: one `__powidf2` call per occurrence, two per evaluation of `ssa` (NWP: once per plume; AES: inside the column loop, per column and plume) | `(x*x)*(x*x)`. libgcc's source was not read; the wavelength fixtures decide: this order is bitwise, `((x*x)*x)*x` is not (mutant `pow4`) |
| T4 | `EXP`, `LOG`, `SIN`, `COS`; `SQRT(lfactor)` | glibc calls; `sqrtsd` inline | glibc hooks for `exp`, `log`, `sin`, `cos` in the compare; `jnp.sqrt` |
| T5 | `MIN`/`MAX` (one `minsd`/`maxsd` per call; which operand wins a tie or a NaN is per site) | gfortran 10.2 -O0 | NWP :313 `eta = (0.0 > q) ? 0.0 : q`, then `(1.0 < eta) ? 1.0 : eta`, `q = z/15000`; AES :314 `m = (1.0 < q) ? 1.0 : q`, then `(0.0 > m) ? 0.0 : m`. Both give `-0.0` for `z = -0.0` (pinned by 3 negative zeros in the synthetic `out_nwp_aod_550`). NWP :433 and AES :376 `lfactor = (q < 1.0) ? q : 1.0`, `q = 700/lambda`. NWP :773 `(x_ref > 1e-6) ? x_ref : 1e-6`; :774 `v = (fac > 0.1) ? fac : 0.1`, then `(3.0 < v) ? 3.0 : v` |
| T6 | NWP week: `iyear = INT(year) - 1849`; `iweek = 1 + FLOOR(REAL(doy-1)/REAL(ndays)*ntimes)` | stop unless `1 <= iweek <= 52` and `1 <= iyear <= nyears`; `nyears` is the file's dimension | integer index from static inputs; out of range raises |
| T7 | AES week: `year_fr = REAL(year) + ((REAL(doy) + REAL(secs)/86400)/REAL(ndays))`; `iyear = FLOOR(year_fr) - 1849`; `iweek = FLOOR((year_fr - FLOOR(year_fr))*ntimes) + 1` | no `doy - 1`: one day later than NWP, and any time on 31 December gives week 1 of the NEXT year; `nyears = 251` is a PARAMETER | as T6. Real table: `NWP and AES select bitwise equal time weights on 635 of the 743 common dates` (synthetic: 637 of 746). One date is banked twice (2012-12-24 00:00, a date on which they differ): 107 of 742 distinct dates differ |
| T8 | time weights: `tw(f,p) = year_weight(iyear,p) * ann_cycle(f,iweek,p)`, `tw_bg(f,p) = ann_cycle(f,iweek,p)` | | gather; Fortran `(feature, plume)`, `(year, plume)`, `(feature, week, plume)`, 1-based |
| T9 | geometry: `dlat = lat - plume_lat`; `dlon = lon - plume_lon`; `dlon = dlon - SIGN(360, dlon)` if `ABS(dlon) > t`, `t = 260` for plume 1, else 180 | strict `>`; one wrap only; state independent | exact selection (`where`) |
| T10 | widths: `a = 0.5/(MERGE(sig_lon_E, sig_lon_W, dlon > 0)**2)`, `b` likewise with `sig_lat_E/W` | chosen on the WRAPPED `dlon`; `dlon = 0` takes W | exact selection; `0.5/(s*s)` |
| T11 | rotation: `lon1 = COS(th)*dlon + SIN(th)*dlat`; `lat1 = -SIN(th)*dlon + COS(th)*dlat` | `-SIN(th)*dlon` is `-(SIN(th)*dlon)` | same order |
| T12 | NWP `f1 = time_weight * ftr_weight * EXP(-(a*(lon1**2) + (b*(lat1**2))))` | left to right: `(tw*ftr)*exp` | NWP order |
| T13 | AES `f1 = ftr_weight * EXP(-1._wp*(a*(lon1**2) + (b*(lat1**2))))`, cached; later `f1s = time_weight * f1` | `tw*(ftr*exp)`: not the NWP order; `f3 = f1`, `f4 = f2` bitwise (measured) | AES order; the cache test `f1(jcs,1) < 0` is state independent |
| T14 | column weights `cw_an = f1*aod_spmx + f2*aod_spmx`; `cw_bg = f3*aod_fmbg + f4*aod_fmbg` | not factored. NWP: the `f1..f4` of T12. AES: the TIME-WEIGHTED `f1s..f4s` of T13 (opt :365-372), not the cached factors | same, one form per variant |
| T15 | profile: `prof(k) = (pow(eta, a-1) * pow(1-eta, b-1)) * dz(k)`; `beta_sum` summed from the lowest level up; NWP `prof = prof/beta_sum` if `z >= oro` else `0`; AES `prof = prof/beta_sum * z_beta`, `z_beta = MERGE(1, 0, z >= oro)` | the sum includes levels below `oro` | sequential sum over levels; one form per variant. Below the orography the forms differ for a non-finite quotient (AES keeps NaN, NWP writes 0) and in the sign of zero (a `-0.0` profile value stays `-0.0` in AES, becomes `+0.0` in NWP); neither case is in the bank (the AES per-plume value is a local) |
| T16 | `aod_550(k,p) = prof(k)*cw_an`; `caod_sp += aod_550`; `caod_bg = 0.02`, `+= prof(k)*cw_bg` | plume loop outside, level loop inside, lowest level first | sequential sums in that order |
| T17 | `dNovrN = LOG((1000*(caod_sp+caod_bg)) + 1)/LOG((1000*caod_bg) + 1)` | | same |
| T18 | wavelength: `lfactor = MIN(1, 700/lambda)`; `ssa = (ssa550*lfactor**4)/((ssa550*lfactor**4) + ((1-ssa550)*lfactor))`; `asy = asy550*SQRT(lfactor)`; `aod_lmd = aod_550*EXP(-angstrom*LOG(lambda/550))` | per plume | same |
| T19 | plume sums in plume order: `asy_prof += aod_lmd*ssa*asy`; `ssa_prof += aod_lmd*ssa`; `aod_prof += aod_lmd`; then `asy_prof = asy_prof/ssa_prof` if `ssa_prof > TINY` else `0`; `ssa_prof = ssa_prof/aod_prof` if `aod_prof > TINY` else `1` | `TINY(1._wp)` = 2.2250738585072014e-308; the asymmetry is divided by the not yet normalised `ssa_prof` | same order |
| T20 | interfaces: `z_vr(k) = zf(klev-k+1)`; `lon_sp = lon_rad*rad2deg`; `lambda = 1.e7/(0.5*(wv1 + wv2))` | `rad2deg = 180._wp/pi` folded at compile time; NWP band limits are `REAL(rp)` | same; `rad2deg = 180.0/pi` in float64 |
| T21 | mixing: `asy = asy*ssa*aod + sp_asy*sp_ssa*sp_aod`; `ssa = ssa*aod + sp_ssa*sp_aod`; `aod = aod + sp_aod`; `asy = asy/ssa` if `ssa > TINY`; `ssa = ssa/aod` if `aod > TINY` | else branches keep the un-normalised value; nothing happens for `year <= 1850` | same order |
| T22 | `cloud_num_fac = x_cdnc/MAX(1e-6, x_cdnc_ref)`; `= MIN(MAX(0.1, fac), 3)` | no year test in this routine | T5 forms |

## Audit record of the rules (stage B)

Evidence common to all rules: `port/compare_port.py`, rerun on every reviewed head (stage B: job 11932512, commit
0a308abb9b, log `cmp_11932512.log`; stage D: `D*cmp_*.log`), always with the same line:
`RESULT port-vs-oracle (hard, mutant=none): 92/92 arrays, 24 subnormal oracle values as zero, ALL BITWISE`. 89 of the 92
are compiled-ICON outputs; the other three compare the port's fractional year with the harness's `in_aes_year_fr`. ICON
does not return its own fractional year; for every banked date after 1850 its AES interface selects the same weights as
the kernel does with the harness's number. A mutant changes one operation in the source text of the port; each must end
`NOT ALL BITWISE` with exit status 4 (same log). Common assumptions: real(8), glibc 2.28 functions through host
callbacks, no fused multiply-add, columns independent.

| rule | source span (NWP; AES) | arrays that test it | mutant and number of arrays it breaks | known failure conditions |
|---|---|---|---|---|
| T1 | :314; :343 | `nwp_aod_550`, `aes_wl_*` | `pow` as `exp(y log x)`: 50 | `0**negative` (K3) |
| T2 | :342-345, :357-360; :488-491, :503-506 | `aes_f1..f4` | none | |
| T3 | :434; :377 | `*_wl_ssa`, `*_add_ssa` | `pow4`: 12 | |
| T4 | libm call sites | all | none | without the callbacks XLA's functions differ by about one unit in the last place |
| T5 | :313, :433, :773-774; :314, :376 | `nwp_aod_550` (signed zeros), `cloud_num_fac` | `eta_zero_tie`: 1 (the sign of three zeros) | NaN inputs: operand order kept, not banked |
| T6 | :209-212 | `nwp_time_weight*`, 1505 dates | none; the stop cases raise `ValueError` | the calendar numbers are the caller's |
| T7 | :218-219, :582-585 | `aes_time_weight*`, 1501 dates, `aes_add_*` | `aes_doy_minus_one`: 27 | 31 December 2100 (K6) |
| T8 | :220-223; :224-227 | as T6, T7 | none | fill values after 2016 (K1) |
| T9 | :337-340; :483-486 | `aes_f1..f4` | `wrap`: 51 | longitudes more than one turn away |
| T10 | :342-345; :488-491 | `aes_f1..f4` of `switch` | `width_ge`: 49 (24 in the table `switch`, the others through the interfaces, where the radians of a column one step beside plume 4 come back as its longitude) | zero widths (K4) |
| T11 | :349-352; :495-498 | `aes_f1..f4` | none | |
| T12 | :357-360 | `nwp_aod_550` | `f_order`: 24 | |
| T13 | :503-506; :365-368 | `aes_f1..f4`, `aes_wl_*` | none | the cache test is the caller's (vote H7) |
| T14 | :363-364; :371-372 | `nwp_aod_550`, `*_dnovrn` | none | |
| T15 | :315, :323-327; :344, :352 | `nwp_aod_550`, `aes_wl_*` | `sum_reverse`: 52 | no level between 0 and 15 km (K2) |
| T16 | :290-291, :371-373; :322-323, :389-392 | `*_dnovrn` | `caod_bg`: 14 | |
| T17 | :381; :429 | `*_dnovrn`, `cloud_num_fac` | none | |
| T18 | :433-435, :441; :376-378, :385, :390 | `*_wl_*` | none | |
| T19 | :442-466; :393-420 | `*_wl_*` | none | |
| T20 | :562-573, :602; :594-603, :623 | `*_add_*`, `aes_add_f1..f4` | none | |
| T21 | :620-635; :633-648 | `*_add_*` | none | |
| T22 | :773-774 | `cloud_num_fac` | none | |
| T23 (new) | subnormal results | `aes_f1..f4`, `aes_add_f1..f4` | - | below |

T23, subnormal numbers (vote S1): XLA on CPU flushes them to zero, compiled ICON keeps them. 24 geometry factors of the
bank are subnormal (16 in `real`, 4 in `synthetic`, 4 in `switch`; largest 2.3e-317). The comparison replaces exactly the
oracle values with `0 < |x| < 2.2250738585072014e-308` by a zero of their sign, counts them and has no tolerance; the test
pins the count. No downstream array differs.

**Search before building (stage B).** `packages`, `src`: `seqsum` (sequential sum) reused from
`radiation/ecrad_ifs/mcica_solvers.py`; `fmax_gf10`, `fmin_gf10`, `if_`, `as_weight` from
`microphysics/icon_switches.py`; `step_rel`, `max_rel`, `min_rel`, `stable_div`, `validate_smoothing_width` from
`legoesm/core/smooth.py`; `constants.RAD_TO_DEG`; the glibc callback of `aes_muphys/port/compare_port.py`; the fixture
`icon_gaps` of `tests/atmosphere/conftest.py`. No plume kernel exists in the packages (searches of stage A above).

## Smooth default (stage C, RULE 5)

`MACv2SPConfig` holds five widths; `ICON_MACV2SP_HARD_LIMIT` sets all to 0 = ICON. Gaps are measured by
`port/smooth_gaps.py` (job 11933282, commit 62102c682d) with one field at its default, relative to the largest value of
the output array, and stored per table, output array and column in `tests/atmosphere/icon_macv2sp_smooth_gaps.json`
(until stage D the maximum over a group of arrays was stored; the 514 old numbers are the maxima of the new ones).
"plume" below: optical depth per plume and the plume optics at the kernel wavelengths; "mixed": optics returned by the
interfaces; "scattering moments": ssa tau and g ssa tau of the mixed optics.

| site | ICON form | smooth form | field, default | largest recorded gap | invariant broken |
|---|---|---|---|---|---|
| `eta` at 0 (NWP :313-314, AES :314, :343) | `MAX(0, q)**(beta_a-1)`, `q = z/15000` | `q**(beta_a-1) * step(q)`; the C1 ramp is 0 for `q <= 0` and 1 for `q >= width` | `sea_level_rel_width` 5e-4 (7.5 m) | 2.6e-2 plume optical depth, 1.2e-2 mixed optical depth and scattering moments, 4.4e-2 mixed albedo (`switch` column 2, level at 2 m); 0 in `real`, `synthetic` | none: column optical depth kept to rounding |
| `eta` at 1 (same lines) | `(1 - MIN(q, 1))**(beta_b-1)` | `(1-q)**(beta_b-1) * step(1-q)` | `plume_top_rel_width` 5e-4 | 2.2e-2 plume optical depth, 1.1e-2 mixed optical depth, 5.5e-3 mixed asymmetry (`switch` column 7, 2 m below 15 km, `beta_b = 1.5`); 0 in `real`, `synthetic` | none: as above |
| `z >= oro` (NWP :323, AES :313) | 1 or 0 | 1 for `z >= oro`, C1 ramp to 0 below it | `orography_rel_width` 5e-4 | 1.9e-1 plume optical depth, 9.8e-1 plume asymmetry (of a level ICON leaves empty), 8.9e-2 mixed optical depth, 4.4e-3 `dNovrN` (`switch` column 11, 2 m below) | below the orography the column keeps part of the depth ICON drops |
| `ssa_prof > TINY`, `aod_prof > TINY` (NWP :456-466, AES :409-420), `ssa > TINY`, `aod > TINY` (NWP :625-635, AES :638-648) | ratio, or 0, 1, the un-normalised value | C1 blend of the two over `TINY < x < TINY + width` | `presence_width` 1e-9 (optical depth) | 1.0 plume, 9.3e-1 mixed (albedo of levels with optical depth, asymmetry of levels with scattering depth below 1e-9), 2.9e-10 scattering moments | none |
| `MAX(1e-6, ref)`, `MAX(0.1, fac)`, `MIN(.., 3)` (NWP :773-774) | hard | `max_rel`, `min_rel` | `limiter_rel_width` 0.01 | 2.5e-3 at the upper limit, 8.3e-4 at the floor, 8.3e-5 at the lower limit, relative to the largest factor 3 (0.25 % of the limit itself in each case) | none: the factor stays in [0.1, 3], for widths up to 1.87 (below) |

The limits of the droplet factor hold for `limiter_rel_width` up to 1.87 (measured on the port at 0.01, 0.1, 0.5, 1, 1.5, 1.8 and 1.87, ratios 0 and 1e-6 to 1e6, job 11942928;
tested at 0.01, 0.1, 0.5 and 1). Above 2.9/1.55 = 1.8710 the relative band of the upper limit, `|a - 3| < width (|a| + 3)/2` in the shared helper `min_rel`, reaches down to the lower limit 0.1, and the factor leaves it:
0.09998 at 1.88 (job 11943146), 0.0998 at 1.9,
-0.115 at 4 for a ratio of 1. The shared check `validate_smoothing_width` accepts such widths for every scheme (vote Y34, OPEN FOR COORDINATOR 7).

The normalisation `prof/beta_sum` (through `stable_div`, same value, derivative without `beta_sum**2`) uses the ramped values, so the first two rows move optical depth between levels only.
A level at or below 0 m has no plume aerosol in either form when `beta_a > 1`. For `beta_a = 1` ICON fills it (`0**0 = 1`)
and the smooth form leaves it empty; for `beta_a < 1` ICON's power is infinite there, so the sum over the column is infinite
too and the level gets `Inf/Inf` = NaN (K3), the others 0, while the smooth form stays finite (no such table exists). K2 is kept: a column without a level between 0
and 15 km is NaN in both forms where ICON divides 0 by 0 (vote W8); ICON's NWP variant writes 0 below the orography,
the default there only from 7.5 m below on. Single precision, measured on columns of ICON's table (job 11933243, commit
ab6569af3b): values agree with double precision to 8e-7 and gradients to 6e-5 relative for lowest levels up to 10 km;
at 12 and 13 km the values were right and the gradients NaN, which `stable_div` cures; from 14 km on the profile of the
plume with `beta_b = 35` underflows at every level and the result is NaN. No surface on Earth is above 9 km. The same
follows from the formula, for the default only, if the levels below 14 km all lie within a few centimetres of sea level
(`beta_a = 7`: `q**6` times the ramp is below 1.2e-38, `q**6` alone is not); such a column does not exist in a model.

Why the ramps exist: at `q = 0` the derivative of `q**(beta_a-1)` is infinite for `beta_a < 2` (six of the nine plumes of
`real` have `beta_a` below 2), and the same holds at 15 km for `beta_b < 2`. The test
`test_hard_height_clip_has_an_infinite_slope` shows it for both clips and both variants with plume 4 of the table `switch` (`beta_a` 1.42,
`beta_b` 1.5) and `beta` = 4 of the clip under test for the other eight: the reverse-mode derivative of the hard form is +infinity at the clip, finite at 0.3
of the band, and exactly 0 at the clip once plume 4 has `beta` = 4 too (votes Y47, Y48). Central differences across the clip, +-1e-6 of the
band, give 1579 at sea level and 504 at 15 km for both variants, and 5e-13 with `beta` = 4 (job 11945860). Two things hide this slope behind a NaN: in
forward mode every level above 15 km gives 0 times the infinite slope of `beta_b` = 1.5, so the hard derivative of these four probes is NaN inside
the band too (job 11945573); in reverse mode a plume that the output does not see gives its own infinite slope times 0 at the clip.

Hard operations that remain in the smooth form and why they do no harm: the clip of `q` to [0, 1] is still evaluated,
but the ramp and its slope are 0 where the clip acts; the masks `x <= 0` and `x > TINY` only protect the power and the
division, and the blend weight and its slope are 0 on their other side. `test_inventory_of_hard_operations` lists the calls of the
port that are neither its own functions nor known to be smooth or static (`where` 7, `fmax_gf10` 4, `fmin_gf10` 4, `floor` 3, `step_rel` 3,
`if_` 2, `max_rel` 2, `min_rel` 1, `abs` 1, `copysign` 1) and counts the comparisons (17); a new one has to be argued here first.

State independent, exact in both forms: longitude wrap and east/west widths (T9, T10), year and week index (T6, T7),
`MIN(1, 700/lambda)` per band, the `year > 1850` test, the AES cache test.

Mutants of the smooth form and of the other tests (throwaway tree, one change each; the tests named must fail):

| job | change in the port | tests that fail |
|---|---|---|
| 11932343 (commit 122b22ff48) | ramp of the height clips removed | gradient, continuity, infinite-slope and finite-gradient tests: 12 |
| | mask inside the power removed | finite gradients, `real` and `synthetic`, both precisions: 4 |
| | orography test hard | gradient and continuity `orography`: 2 |
| | orography ramp above instead of below | 4, among them the column optical depth |
| | TINY tests hard | gradient and continuity of both presence probes: 4 |
| | `stable_div` replaced by a plain division | finite gradients in single precision: 2 |
| | floor and limits hard | gradient of floor, lower and upper limit: 3 |
| | width check removed | illegal widths: 25 |
| | unchanged | none, 53 passed |
| 11932758 (commit 0a308abb9b) | sea-level width 6e-4 | recorded gaps `sea_level_rel_width`, `all_default` |
| | gradient to `year_weight` stopped | gradient to the plume table |
| | Python branch on an array | jit equals eager |
| | range check of the dates removed | the nine stop cases |
| | test `year > 1850` removed | no plumes up to 1850 |
| | supplied geometry factors ignored | cached geometry factors |
| | shipped `exp` wrong by 1e-9 | shipped math functions |
| | profile not normalised | column optical depth at a plume centre |

Stage D (jobs in the throwaway tree):

| job | change in the port | tests that fail |
|---|---|---|
| 11933240 (commit f9e215300e) | gradient through the AES height stopped | gradient of the three AES height switches, infinite slope of the two AES clips: 5 |
| | AES orography test hard | gradient and continuity `orography-aes`: 2 |
| | mask of the ramped power written as `not (x > 0)` | NaN height, default: 1 |
| | unchanged | none, 64 passed |
| 11933353 (commit 48351f6e4c) | gradient through the AES optical depth at 550 nm stopped | 8, among them `presence_plume-aes` |
| | gradient to the background optical depth stopped in the AES interface | gradient `presence_mixed-aes`: 1 |
| | plain division in the NWP, then in the AES normalisation | single-precision gradient of a high column: 1 each |
| 11933495 (commit afffa8d99c) | gradient to the orography stopped | gradient `surface-nwp`, `surface-aes`: 2 |
| | asymmetry ramp with a kink at its upper end only | continuity `presence_plume` of both variants, finite gradients in single precision: 4 |
| | f3, f4 taken for f1, f2 in the AES background | background factors: 1 |
| 11933949 (commit 4a072e3ba0) | gradient to the layer thickness stopped in the AES interface | gradient to the state, `aes`: 1 |
| | floor of the droplet factor with a kink at the upper end of its band only | continuity `floor`: 1 |
| 11934173 (commit 1d6a5c0311) | gradient to the surface stopped in the droplet-factor interface | gradient to the state, `droplet_factor`: 1 |
| | a year of 365 days in the AES, then in the NWP interface | week of the interfaces, `aes`, then `nwp`: 1 each |
| | width check of the NWP plume kernel removed | illegal widths: 25 |
| | Gaussian computed in float64 | output type in float32, three tables: 3 |
| 11935366 (commit 75fc313510) | profile not normalised in float32 | float32 values: 3 |
| | a recorded gap in the table raised from 0.026 to 0.036 | ceiling of the gaps: 1 |
| 11935535 (commit 201974a92c) | quintic instead of cubic ramp in the optical-depth switch | `presence_plume` inside the band, both variants: 2 |
| 11935890 (commit d12e159cb9) | reference date of the droplet factor read with the local year's length | week of the interfaces, `nwp`: 1 |
| | a recorded plume gap, then a mixed-albedo gap raised in the table | ceiling of the gaps: 1 each |
| 11936238 (commit 89a874fe68) | `year == 1850` for `year <= 1850`, NWP, then AES | no plumes before 1850: 2 each |
| | orography weight written as `1 - step(oro - z)` | NaN orography, default: 1 |
| | geometry factors returned without their gradient | gradient to the plume table; cached factors: 2 |
| 11937339 (commit 18b3ec1f29) | 251 years whatever the table | the table sets the number of years: 1 |
| 11937466 (commit 274712fb35) | returned f3, f4 without their gradient | gradient to the plume table: 1 |
| | `depth >= TINY` for `depth > TINY` | optical-depth threshold, both variants: 2 |
| | droplet ratio of the AES kernel without its gradient | gradient to the state, `aes`; gradient to the plume table: 2 |
| | unchanged | none, 101 passed |
| 11939061 (commit 62df257a23) | AES year gate on the year fraction instead of the year | no plumes up to 1850 (31 December 1850) |
| | the AES interface hands f1, f2 on for f3, f4 | background factors |
| | factors handed in are lost for a year up to 1850 | no plumes up to 1850 |
| | an infinite droplet ratio cut to the limit in the default | NaN inputs |
| | unchanged | none, 109 passed |
| 11940896 (commit e971fec2fc) | the NWP week counts the seconds of the day, as the AES week does | NWP week at the end of the day |
| | unchanged | none, 110 passed |
| 11941167 (commit 957ad710d3; oracle test file only) | a Gregorian year length instead of the caller's: NWP week, AES year fraction, NWP interface, droplet factor, AES interface | length of the year, `nwp` or `aes`: 1 each |
| | `.squeeze()` on the droplet ratio, the droplet factor (default, then hard), albedo and asymmetry, the geometry factors, the mixed optical depth | one column, one level, one band |
| | the fill value of the years without data set to 0 | years without data: 1 |
| | unchanged | none, 27 passed |
| 11941955, 11941956, 11941957 (commit 2f7e25f623; the edits codex and GLM listed, Y28) | at most 251 years | the table sets the number of years |
| | AES week plus 1e-10 | AES week at its boundary |
| | hard power with an exponent of at least 1e-6 | flat profile, `hard` |
| | a profile sum of 0 replaced by 1; NWP profile times the mask; AES profile selected by the mask | column without a level below 15 km, both widths |
| | TINY of double precision in float32 | optical-depth threshold in float32, float32 values and gradients: 9 |
| | the wavelength keeps its own type | type of the wavelength |
| | the NWP interface, then the droplet factor, counts the seconds of the day | NWP week at the end of the day |
| | the AES year fraction without the seconds | the comparison with the bank, `65/92 arrays` |
| | unchanged | none, 123 passed |
| 11941976 (commit e0544553cf) | every positive width replaced by its default | the field sets the width: 13 of the 15 probes (the two of the mixing read the width past the edited function) |
| | asymmetry divided at TINY itself | optical-depth threshold: 4 |
| | flat profile doubled | flat profile, both widths |
| 11942110, 11942111 (commit a654a062cb) | seconds of the AES day cut to whole hours | the comparison with the bank, `89/92 arrays` (the year fractions) |
| | plume optics divided at TINY itself, hard form | optical-depth threshold: 4 |
| | unchanged | none, 138 passed |
| 11942220 (commit 5a0168b593) | the AES interface, not the helper, cuts the seconds to whole hours | AES week at its boundary |
| | both interfaces replace the NaN of the plumes by 0 | column without a level below 15 km, both widths |
| | both interfaces leave out plumes of fill-value size | years without data |
| | unchanged | none, 138 passed |
| 11942421 (commit 5e82a2d7ac; smooth test file only, `threshold`, `linear`, `inventory`, `presence`, `limits`) | plume optical depth clipped at 0 in the wavelength kernel | optical depth linear through zero, both variants; inventory: 3 |
| | the same written as a mask `aod * (aod > 0)` | optical depth linear through zero, both variants: 2 (the inventory did not see it) |
| | plume column clipped at 0 in the droplet ratio | optical depth linear through zero, inventory, limits: 4 |
| | mixed optical depth clipped at 0 | optical-depth threshold, inventory: 5 |
| | mixed albedo cut to [0, 1] | optical-depth threshold, inventory: 5 |
| | layer thickness clipped at 0 | inventory: 1 |
| | unchanged | none, 26 passed |
| 11942517 (commit 38b2b56371) | reference year of the droplet factor clamped into the table | the nine stop cases (`nwp_cloud_num_local_1849`): 1 |
| 11942773 (commit 42d3acd824; `background_passes` and `inventory` only) | background albedo guarded at 0 with `if_`; asymmetry at 0 with a comparison as factor; asymmetry cut to [-1, 1] | background through a level without plumes (4), inventory: 5 each |
| | background albedo guarded at 1 with `fmin_gf10`; heights through a new smooth function; heights behind a conditional expression | inventory: 1 each |
| | unchanged | none, 5 passed |
| 11942928 (commit 500485329c; `keeps_its_limits` only) | band of the lower droplet limit four times as wide | limits of the droplet factor, width 1: 1 |
| 11943328 (commit c3d521e39f with the new assertion; `keeps_its_limits` only) | lower droplet limit raised by 5e-13; upper limit raised by 5e-12 | limits of the droplet factor, all four widths: 4 each (with the assertion of c3d521e39f the first passed) |
| | band of the lower droplet limit four times as wide | limits of the droplet factor, width 1: 1 |
| | unchanged | none, 4 passed |
| 11945871 (commit 58758e6cf7 with the final test of the infinite slope, Y46 and Y48; `gradient_through_the_switch` and `infinite_slope` only) | the ramps of the height clips end at a quarter of the band, so that the default is the hard form at the three probe points | gradient of the four height clips: 4 (with the tests of f834eeacfd: none, job 11945673) |
| | exponent at sea level `beta_a - 1` at least 3 | infinite slope of the two sea-level clips: 2 (with the tests of f834eeacfd: none, job 11945673); gradient of the two 15 km clips: 2, because the two slopes cross near the probe point 0.3 and there differ by 3e-4 relative (job 11945760) |
| | the same for plume 4 alone | the same four tests (the infinite-slope test of 58758e6cf7 passed at both sea-level clips) |
| | exponent at 15 km `beta_b - 1` at least 3; the same for plume 4 alone (two edits) | infinite slope of the two 15 km clips: 2 each |
| | hard power without its derivative; its derivative at the clip made finite (two edits) | infinite slope of all four clips: 4 each |
| | unchanged | none, 19 passed |

Systematic run (jobs 11938093 to 11938102, commit d1a9a01208): 563 automatic edits of the port, one site each: comparison
operators, `+ - * /`, signs, constants (times 1.0001, integers plus 1), neighbouring arguments or tuple elements swapped,
conditions negated or fixed, `config` dropped from a call, hard widths as a function's default, the gradient to one argument of
one function stopped. Each went through `compare_port.py` (hard form, bitwise) and, if it passed, through both test files. 383 were
caught by the comparison (or crashed in it), 138 by a test, 42 by neither:
- 22 change no value: arguments of a symmetric function (`max_rel`, `min_rel`, the sum of the two band limits, `scale` and `width` of
  `step_rel`, whose product counts), values behind a mask, an index 2 that JAX clamps to 1, `den + tiny` for `den - tiny` (1e-299).
  Two of them, the swapped arguments of ICON's MIN in the hard form, change which of the two one-sided derivatives is returned at an
  exact tie: of MIN(1, 700/lambda) at a band centre of exactly 700 nm, and of the upper limit at a ratio of exactly 3. No test pins
  these two; at a kink either value is a derivative from one side, and the default form of the limit has no kink.
- 18 stop the gradient to longitude, latitude or wavelength and 1 the gradient to the albedo of a level without aerosol. None of
  these had a check; `test_default_gradient_to_the_plume_table` and `test_optical_depth_threshold_is_exclusive` have it now, and all
  19 are caught (jobs 11939061 to 11939064, commit 62df257a23).
- 1 starts the east width at an offset of 0.001 degrees instead of 0. The bank could not show it: the two columns one step beside
  plume 4 lay at its centre latitude, where the widths do not matter. They now lie 4 degrees north (vote Y22), and the comparison
  catches it, `65/92 arrays` (job 11939565, commit 5722d6ecc2).

Second systematic run (jobs 11939792 to 11939803, commit 86595550c8): the gradient stopped at one use of one value, for every use in
every function (268 edits), and one element dropped from a returned tuple (33). 25 were caught by the comparison, 260 by a test, 16 by
neither:
- 8 were gaps. With a level below the orography the droplet ratio sees the heights also through the background plume (elsewhere the
  profile sums to 1 whatever they are); the finite differences ran on the table `switch`, which has such columns but no background
  plume (2 edits). And nothing checked the gradient of the background handed back for a year without plumes (6 edits). Both are
  checked now, and all 8 are caught (jobs 11940095, 11940096, commit 51d0e1e98d; job 11940154, commit 03db64fb3d).
- 4 have no effect: the sign of the longitude offset, the constant TINY, an array of ones, the droplet ratio that the NWP interface
  does not return.
- 4 touch only the derivative of the hard form (`_clipped_power` and `nwp_cloud_num_limits` at width 0). It is not tested: ICON's
  switches have none at the switch, no default uses it, and the port claims differentiability for the default (vote Y24).
The same 301 edits against the final tests (jobs 11940185 to 11940196 on commit 03db64fb3d; the last eight, whose job was stopped,
11940470 and 11940471 on 77f14ee546): these 4 and 4 survive, the other 293 are caught.

## Known failure conditions of ICON (not banked, votes D5 and F1)

K1 is measured on the file; K2-K6 are read off the code and were not run, except K5 and K6 (K5: asserted by the
fixture run; K6: stop case `aes_add_2100_12_31`).

- K1 years without data: ICON's file has the fill value 9.96921e36 for 2017-2100, the range check allows them, and
  ICON multiplies with it.
- K2 a column with no level strictly between 0 and 15 km: `beta_sum = 0` and `0/0` (NWP where `z >= oro`, AES in the
  whole column).
- K3 `beta_a < 1` with a level at or below sea level (`eta = 0`), or `beta_b < 1` with a level at or above 15 km
  (`eta = 1`): `0**negative` (NWP :314, AES :343). The real table has `beta_a` 1.2 to 7 and `beta_b` 8 to 35.
- K4 a zero width `sig_*`: division by zero.
  The tests `test_column_without_a_level_below_15_km` (K2), `test_flat_profile_at_the_clips` (`0**0 = 1`, the edge of K3) and
  `test_years_without_data_hand_on_the_fill_value` (K1) compare the port with what these ICON lines say, not with a compiled run.
- K5 AES: `x_cdnc` is `INTENT(OUT)` and not written for `year <= 1850`.
- K6 AES: on 31 December 2100 the year index leaves the table and the model stops.

## UNCOVERED (not reached by any fixture)

- AES kernels called without `opt_use_acc` (opt :214, :294, :471, branch "absent"): no ICON caller omits it. In
  this CPU build the flag is used only inside OpenACC directives (and passed on at :301), so the branch has no
  numerical effect.
- AES :219, the branch of `FLOOR` for a negative product: the product is never negative.
- AES :619 and :629, four branches each: compiler-generated handling of a packed temporary for each of the four
  pointer-array arguments (copy-back and free at :619, where the dummies are `INTENT(INOUT)`; free only at :629,
  where they are `INTENT(IN)`). The arrays are contiguous, so no temporary is made and these branches are not taken.
- In both `set_time_weight` the four range conditions are one branch at -O0. The stop cases make `iyear > nyears`,
  `iyear < 1`, NWP `iweek < 1` and `iweek > ntimes` true. AES `iweek > ntimes` is true only for a year fraction like
  -2**-55 (also `iyear < 1`); AES `iweek < 1` cannot be true.
- Builds: single-precision ecRad (`rp = sp`: the band limits are added in single precision at NWP :602),
  single and mixed precision, OpenACC, MPI.
- More than one block or domain; the lazy NWP setup is taken in the `real` and `clamp` processes only.
- libmtime itself (O4) and ICON's real NetCDF reader (O2); the reader's dimension-error branches (not ported).
- The wavelength kernels and the interfaces of the two variants on the SAME time weights: they are banked for
  2005-07-01 12:00, where the variants select different weeks. (`dNovrN` is banked for 1851-01-01, where both
  select week 1 of 1851.)
- The port on a GPU, and its bitwise equality in single precision (gradients are tested in both precisions).
- The port's hard form with XLA's own `exp`, `log`, `pow`, `sin`, `cos` is TESTED on the table `switch` only, to 1e-11
  relative (`test_hard_form_with_the_shipped_math_functions`); on all four tables it was measured (jobs 11939566, 11939567).
- Rules without a mutant of their own (table above, "none"): shown by the bitwise run and by the automatic edits of their lines in the
  systematic runs.

## Votes (author Claude, GLM, codex; majority)

Prompts and answers: `icon_port_jobs/scope2/macv2_sp_simple_plumes/voteA_prompt.md`, `voteA_codex.out`
(job 11922613), `voteB_prompt.md`, `voteB_codex.out` (job 11922656); GLM through the `ask_glm` tool.

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| D1 | build form: (a) whole files + one visibility line, (b) public entries only, (c) span extraction | a | a | a | a |
| D2 | calendar: (a) stand-in with caller-supplied numbers, (b) fetch libmtime, (c) retype a calendar | a | a | a | a |
| D3 | framework: (a) stand-ins, in-memory file, verbatim include for the AES sizes, (b) real netcdf-fortran | a | a | a | a |
| D4 | tables: (a) real + synthetic, (b) real only, (c) synthetic only | a | a | a | a |
| D5 | unguarded inputs: (a) bank no NaN/Inf, record them, (b) bank a NaN case | a | a | a | a |
| D6 | dates outside the table: (a) run in subprocesses and record, (b) leave uncovered | a | a | a | a |
| D7 | fixture design: (a) as proposed, (b) with changes | a | b | b | b: added offsets of one step around a centre, an AES week-52 date, wavelengths one step either side of 700 nm, clamp hit counts (GLM); `jcs:jce` with padding, optional arguments present and absent, a week-boundary pair, cloud-clamp stress, other coordinates on the cached AES repeat, asserted realised offsets, no `x_cdnc` for 1850 (codex). The numbers: "Fixture design" above, G1, Y19, Y43 to Y45 |
| D8 | bank layout: (a) as proposed, (b) other | a | a | b | a, with codex's correction adopted: the optics arrays of the interfaces are bottom-up, only `zf`/`dz` are top-down |
| D9 | routine table: 9 ported, 8 not applicable | a | a | a | a |
| D10 | builds and evidence (r8 control, coverage, libm call sites) | a | a | a | a (codex: also record kinds, preprocessor defines and inline instructions; done) |
| D11 | sbatch name: (a) `build_run_macv2sp_oracle.sbatch` | a | a | a | a |
| F1 | years of the real table: (a) stay in 1850-2016, ramp in the synthetic table, (b) also bank a fill year | a | a | a | a |
| F2 | clamp table: (a) keep, labelled unphysical, (b) drop | a | a | a | a |
| F3 | three stop cases with numbers no calendar returns: (a) add, (b) leave uncovered | a | a | a | a |
| F4 | padding (one unused column before and two after the active block, `jcs = 2`), prefill -777 (the AES factors: -99999, ICON's own initial value) and "active columns only": (a) accept | a | a | a | a |
| F5 | banked files: (a) accept | a | a | a | a |
| F6 | UNCOVERED list: (a) accept, (b) cover more | a | a | b | a; codex's stop case `year_fr = -2**-55` adopted (it corrected the claim that AES `iweek > ntimes` is unreachable) |

### Votes of stages B and C

H: `voteH_prompt.md`, `voteH_codex.out` (job 11922865). S and W: `voteW_prompt.md`, `voteW_codex.out` (job 11932141).
X (test tolerances, after the tests were written): `voteX_prompt.md`, `voteX_codex.out` (job 11932897),
`voteX_glm_prompt.md`. Y and Z (stage D): in the review prompts `reviewD1_*`, `reviewD2_*` (codex) and `glm_D1_T.md`; Y7 and
Y8: `voteY_prompt.md`, `voteY_codex.out` (job 11935371), `voteY_glm.answer`; Y9: `voteY9_*` (job 11936224); Y10 to Y20: `voteY10_*` (job 11937549); Y21, Y22: `voteY21_*` (job 11939066); Y23, Y24: `voteY23_*` (job 11940098); Y25 to Y27: `voteY25_*` (job 11941169); Y28: `voteY28_*` (job 11941958); Y29: `voteY29_*` (job 11941977); Y30: the end of `voteY29_codex.out` and `voteY30_glm.answer`; Y31: `voteY31_*` (job 11942221); Y32: `voteY32_*` (job 11942422); Y33: `voteY33_*` (job 11942774); Y34: `voteY34_*` (job 11942848); Y35 to Y40: `voteY35_*` (job 11943246); Y41 to Y43: `voteY41_*` (job 11943383); Y44: `voteY44_*` (job 11944025); Y45: `voteY45_*` (jobs 11944521, 11944535); Y46, Y47: `voteY46_*` (job 11945622); Y48: `reviewD25_codex.out` (job 11945820), `voteY48_glm.answer`. All in `icon_port_jobs/scope2/macv2_sp_simple_plumes/`.
GLM through the `ask_glm` tool on 2026-12-24, vote X through the shared queue (answer: `voteX_glm.answer`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| H1 | module: (a) `radiation/icon_macv2sp.py` | a | a | a | a |
| H2 | one function per ICON routine, prefix `nwp_` / `aes_` | a | a | a | a |
| H3 | parameter table: (a) NamedTuple `MACv2SPTable` in ICON's index order | a | a | a | a |
| H4 | dates: (a) four static Python integers, a date outside the table raises `ValueError` | a | a | a | a |
| H5 | AES kernel: (a) takes the time weights, not the fractional year | a | a | a | a |
| H6 | AES `x_cdnc` for `year <= 1850`: (a) `None` | a | a | a | a |
| H7 | AES geometry cache: (a) argument `f`, computed when `None`, returned | a | a | a | a |
| H8 | sequential sums: (a) repo `seqsum` with the Fortran start value prepended | a | a | a | a |
| H9 | libm: (a) hooks `_exp`, `_log`, `_pow`, `_sin`, `_cos` | a | a | a | a |
| H10 | MIN/MAX: (a) `fmax_gf10`, `fmin_gf10` in the operand order of T5 | a | a | a | a |
| H11 | constants: (a) `RAD_TO_DEG` from the repo, the rest module constants with the ICON line | a | a | a | a |
| H12 | bands: (a) wavelength as scalar or trailing axis, band-independent part once | a | a | a | a |
| H13 | mutants: seven proposed | a | b | b | b: `aes_doy_minus_one` and `eta_zero_tie` added |
| H14 | criterion: (a) byte equality, no tolerance | a | a | a | a |
| H15 | test file `tests/atmosphere/test_icon_macv2sp_oracle.py` | a | a | a | a |
| H16 | claims C1-C4 (same Gaussian argument in both files; band-independent part; same wavelength expression; order of `x**4`) | true | true | true | true; then confirmed by the bitwise run |
| S1 | subnormals: (a) oracle subnormals compare as zero, counted, no other tolerance | a | a | a | a |
| S2 | mutants by replacing one piece of source text instead of patching helpers | a | a | a | a |
| S3 | (a) fourth oracle table `switch`, (b) port-only points | a | a | a | a |
| W1 | widths: (a) three fields, (b) five, one per height switch | a, then b | b | b | b (Claude changed its vote on codex's reason: each switch is measured and set alone) |
| W2 | height clips: (a) power times C1 ramp | a | a | a | a |
| W3 | default height width: (a) 5e-4 = 7.5 m, (b) 0.01 = 150 m | a | a | a | a: at `z = 20 m` and `beta_a = 1.2` a 150 m ramp takes 95 % off the optical depth of the lowest level (computed from the formula, not a run) |
| W4 | `z >= oro`: (a) ramp below the orography, (b) above | a | a | a | a |
| W5 | `x > TINY`: (a) C1 blend over 1e-9 of optical depth | a | a | a | a. The codex prompt called the bound on the scattering depth measured when it was only derived; job 11932199 then measured 2.9e-10 |
| W6 | floor and limits: (a) `max_rel` / `min_rel`, 0.01 | a | a | a | a |
| W7 | gap records per field, table, group, column | a | b (absolute gap too, for zero columns) | a | a; GLM's case does not arise: the divisor is the largest value of the whole array, and an array that is zero everywhere is not normalised |
| W8 | column without a level in 0-15 km: (a) NaN as ICON, (b) guard | a | a | a | a |
| W9 | names | a | b (`_HARD_FORM` instead of `_HARD_LIMIT`) | a | a (`_HARD_LIMIT` is the name in all ICON ports) |
| W10 | widths excluded from training, the plume table is input data | a | a | a | a |
| X1 | hard form without the glibc callbacks: (a) 1e-11 relative, 1e-300 absolute, on the table `switch` | a | a | a | a |
| X2 | gradient tests: `check_grads` eps 1e-6, rtol 1e-6, atol 1e-8, at three points inside each band; the magnitude of the derivative exceeds 1e-3 in the scaled variable, and the derivative differs from the hard one by 1e-3 relative (a) in some output, (b) in every output (the hard one by reverse mode: Y46) | a, then b | b | b | b |
| X3 | outside the bands 1e-12 relative, 1e-15 absolute; at their ends value within 1e-4, slope within 1e-3, across +-1e-6 of the scaled variable | a | a | a | a |
| X4 | jit equals eager to 1e-11 relative, 1e-13 absolute | a | a | a | a |
| X5 | gap group `limits` keyed by date pair besides `number` | a | a | a | a |
| X6 | numbers of the table `switch` (`SWITCH_*`, `switch()`, `switch_geometry()` in `fixtures.py`); its designed ratios are met to 1e-6 relative | a | a | a | a |
| Y1 | (was U1) offsets of the synthetic table, `+ 1e-5` per year in `year_weight`, `+ 1e-4` per week in `ann_cycle`: (a) keep | a | a | a | a |
| Y2 | (was U2) hardening of the oracle job and the exact check `cloud_num_fac == dNovrN(1851)/1e-6` on the clamp table: (a) keep | a | a | a | a |
| Y3 | (was U3) file name `prepare.py`: (a) keep | a | a | a | a |
| Y4 | tolerances of tests not in vote X: column optical depth at a plume centre 1e-13 relative; column sum smooth = hard 1e-13 relative, 1e-18 absolute; each band column has a gap above 1e-5; cached-factor test more than 1e-3 of depth and a ratio above 1.01: (a) keep | a | a | a | a |
| Y5 | the AES kernel gets the same probes of the height switches as the NWP kernel, same tolerances (its probe of the optical-depth switch: Y38): (a) | a | a | a | a |
| Y6 | a NaN height stays NaN in the default, as in ICON: (a) | a | a | a | a |
| Z1 | gaps recorded per output array, not per group (changes W7): (a) | a | a | a | a |
| Z2 | single precision, lowest level above 14 km: (a) recorded as NaN, (b) rescaled normalisation | a | a | b in D1, a in D2 | a |
| Y7 | float32 against float64, all outputs of the interfaces at the default: 1e-5 absolute | a | a | a | a |
| Y8 | ceilings of the recorded gaps: 0.027, 0.023, 0.19, 1.0, 0.00251 for the five fields: (a) as listed, (b) also pin the ramp of the fourth inside its band | a | a | b | a, with codex's addition adopted: the ceiling 1.0 cannot show a changed ramp, so the continuity test compares it with the cubic at one inner point, to the 1e-12 of X3. Extended after codex D5 (author agreed): ceilings over all arrays 0.045, 0.023, 0.98, 1.0, 0.00251 and 3e-10 for the scattering moments under the ramp of 1e-9, all numbers of the switch table rounded up |
| Y9 | NaN orography at the default: (a) no plumes, as ICON, (b) NaN | a | a | a | a |
| Y10 | interfaces on nine edge dates against the kernels with ICON's weights: 1e-11 relative, 1e-15 absolute for the optical depth of a level: (a) keep | a | a | a | a |
| Y11 | background-factor test: closed formula to 1e-12 relative, plume column above 0.1: (a) keep | a | a | a | a |
| Y12 | gradient of the whole interfaces: output weights uniform in [1, 2] from seed 1, heights in units of 100 m, each input's gradient above 1e-6 somewhere: (a) keep | a | b (1e-5) | a | a: the bound only says that the input is connected; the derivative itself is compared with finite differences |
| Y13 | gradient through reused AES factors equals the direct one to 1e-12 relative; columns 24-35 only: (a) keep | a | a | a | a |
| Y14 | optical-depth threshold: exact equality at the smallest normal number and one unit above it: (a) keep | a | a | a | a |
| Y15 | float32 gradient of a high column (levels from 11.9 km up): finite and non-zero, no value compared: (a) keep | a | a | a | a |
| Y16 | rejected widths -0.01, NaN, infinity, True, 1e-30 at the four functions that take them: (a) keep | a | a | a | a |
| Y17 | the test file runs two of the nine mutants of `compare_port.py`, the comparison job all nine; time limit 1800 s: (a) keep | a | a | a | a |
| Y18 | years without plumes tried: 1850, 1849, 1700; a table of 50 years must stop at 1900: (a) keep | a | a | a | a |
| Y19 | oracle fixtures: random columns from seed 20261223, background optics from seed 1850 with the ranges stated under Fixture design: (a) keep | a | a | a | a |
| Y20 | ceilings over all arrays of a switch: 0.045, 0.023, 0.98, 1.0, 0.00251, and 3e-10 for the scattering moments: (a) keep | a | b (1.01 for the threshold) | a | a: the gap in the albedo cannot exceed 1, so this ceiling says nothing (as under Y8); the ramp is pinned by the continuity test |
| Y21 | checks added after the systematic run: gradient to longitude, latitude and band limits as relative changes, tolerances of X2, columns 24-35, the 14 bands of the host; derivative of the albedo at zero aerosol exactly 1; interface with f3 = f4 = 0 against the kernel to 1e-12 (as Y11); 31 December 1850; an infinite droplet ratio: (a) accept | a | a | a | a |
| Y22 | the 0.001-degree edit: (a) leave it, listed, (b) a fixture column that shows it | a | b (move the two columns one step beside plume 4 to 4 degrees north) | b (a column 0.0005 degrees east, 4 degrees north) | b, in GLM's form: no column is added and any shift of the threshold beyond one step shows |
| Y23 | checks added after the second run: gradient to the heights and layer thicknesses also in the test on the synthetic table, tolerances of X2; gradient exactly 1 to the background of a year without plumes; derivative of the asymmetry at zero aerosol exactly 0.5; column sum of the default for the AES kernel (as Y4): (a) accept | a | a | a | a. The first of them did not catch its two edits; the test of the gradient to the state now has a background plume depth and does (same tolerances) |
| Y24 | derivative of the hard form: (a) not tested, stated above, (b) pin it outside the bands | a | a | a | a |
| Y25 | year of 360 days: NWP day 181 and AES day 180 (first days of week 27) have exactly the banked weights of days 184 and 183 of 2005, not those of the day before, and every interface gives the same arrays on both dates: (a) accept | a | a | a | a |
| Y26 | shapes of every public function for one column, one level, one band, wavelength as scalar and as array, default and hard widths, through `jax.eval_shape`: (a) accept | a | a | a | a |
| Y27 | weights of 2050 on ICON's own table = the netCDF fill value times the annual cycle, exactly, both variants: (a) accept | a | a | a | a |
| Y28 | checks for the ten edits that codex listed: table of one year more (2101 = twice 2100, exact); AES week at 2005.25 and at the double before it; flat profile `beta_a = beta_b = 1` with levels at 0, 5, 10, 15 km and layer thicknesses of 1, 2, 3, 4 m (heights and thicknesses are separate inputs of the kernel; these are no real layers), column depth above 1e-3, 1e-13 relative; a column above 15 km, NaN or 0 as NWP :323 and AES :352 read; threshold and output type in float32; NWP interfaces at 06:00 of day 92 = 00:00: (a) accept | a | a | a | a |
| Y29 | each of the 15 switch probes changes by more than 1e-3 in the middle of its band when its width is doubled; the threshold test also for the asymmetry; the flat profile against the column depth of ICON's profile, 1e-13 relative: (a) accept | a | a | a | a |
| Y30 | 7 January 2005 is week 1 at 1661 s and week 2 at 1662 s; plume optics alone at an optical depth of exactly TINY: albedo 1, asymmetry 0: (a) accept | a | a | a (named both edits and the right results) | a |
| Y31 | through the interfaces too: AES on 7 January 2005 at 1661 s = 00:00 of that day, at 1662 s = 00:00 of 8 January, exactly; the fill value of 2050 reaches the mixed optical depth (above 1e30), both variants; a column above 15 km with a background optical depth of 0.5 gives NaN, below the orography 0.5 in NWP and NaN in AES, both widths: (a) accept | a | a | a | a |
| Y32 | both variants, plume weights times k: optical depth at k = -1 exactly minus that at 1, slope at 0 the depth at 1, slope of the droplet ratio `1000 c / (21 ln 21)`, 1e-12 relative, forward and reverse; the threshold test also for the mixed optical depth; the inventory of hard operations: (a) accept | a | a | a | a |
| Y33 | the inventory by exclusion (every call that is not the port's own function or on a short list of smooth or static ones; 17 comparisons); background optics through a level without plumes: values to 1e-14, derivative the unit matrix to 1e-12 at (depth, albedo, asymmetry) = (0.2, 0.9, 0), (0.2, 1, 1), (0.2, 0.9, -1), slope 0.1 of the un-normalised asymmetry at (0.2, 0, 0.5), both interfaces, both widths: (a) accept | a | a | a | a |
| Y34 | a `limiter_rel_width` of 1.88 or more (the question said 1.9, the first width then measured outside), which the shared check accepts, lets the droplet factor leave [0.1, 3]: (a) leave the port, record the range and test it at the widths 0.01, 0.1, 0.5, 1, report the missing upper bound of the shared helpers, (b) refuse widths above 1 in this port | a (the cause and its other callers are in shared code; one legal range for all ICON ports) | a | b (a validated configuration should never give a negative factor) | a |
| Y35 | smallest and largest droplet factor of the sweep equal 0.1 and 3 to 1e-12 relative; the sweep is the ratio 0 and 2001 ratios evenly spaced in the logarithm from 1e-6 to 1e6: (a) accept | a | a | a (and the assertion must not have an absolute part) | a, with codex's correction adopted |
| Y36 | the band of the asymmetry ends at x = 1/albedo; this third end must lie between 1.05 and 1.3, apart from x = 1 and inside x = 1.4, where smooth = hard is required: (a) accept | a | a | a | a |
| Y37 | points of the probes: x = 0.3, 0.45, 0.6 inside the band, -0.2 and 1.4 outside, 0.4 for the cubic ramp: (a) accept | a | a | a | a |
| Y38 | what the probes vary: AES presence, all plumes scaled at column 5, level 4 of `switch`; NWP presence, nine plume depths in the proportions 0.05 to 0.15; interfaces, a background of albedo 0.9 and asymmetry 0.6 in one band, 14000 to 15000 cm-1, above 15 km; orography, besides the moving level, the orography raised by 0 to 7.5 m over the lowest level of column 11 (`surface-nwp`, `surface-aes`); tolerances of X2 and X3: (a) accept | a | a | a | a |
| Y39 | bounds that keep a case from being empty: plume depth above 1e-3 in the test of linearity; gradients above 0 in the tests of finite gradients and of the plume table; depths above 0 and ratios above 1 at the plume centres; clamp table with `dNovrN`(1850) below 1e-6 and `dNovrN`(1851) between 1e-7 and 3e-6: (a) accept | a | a | a | a |
| Y40 | gradient to the state on columns 2-15 of `switch` with the background plume depth of `synthetic`; reference date 1 July 1900 for the droplet factor in the gradient, precision and jit tests; the NaN at column 2, level 3: (a) accept | a | a | a | a |
| Y41 | the hidden defaults of numpy (`atol` 1e-8 in the comparison with the hard derivative, `rtol` 1e-7 in the two continuity assertions) set to 0, so that the tests are what X2 and X3 say: (a) accept | a | a | a | a |
| Y42 | the inputs of the tests that no row above names. Second call with reused AES factors: 1 January 2006, 00:00. NWP week: every day of 2005 at 86399 s against the banked weights of its start, exactly. Shorter and longer table: day 182 of 365, AES year + 0.5; years without data: 2050, day 182, AES 2050.5. Years without plumes: 1 July 1850, 31 December 1850, 1 July 1849, 28 February 1700. Type of the wavelength: 550 and (440, 550) nm, depths 1; shapes: every array 1, wavelength 550 nm where it is a scalar, day 182 of 2005, AES 2005.5. Column without a level below 15 km: levels at 16 and 20 km, 1000 m thick, orography 0 and 30 km; this column and the flat profile at the centre of plume 1, time weights 1. Float32 gradient of a high column: 17 evenly spaced half levels from 11.9 to 30 km at the centre of plume 5. Height probes: optical depth of plume 4 (NWP) or of all plumes (AES) at columns 2 and 11, lowest level, and column 7, the level nearest 15 km, of `switch`; limiter probes: floor with the numerator 1e-6, lower limit times 10. Threshold, mixing and background tests: first column of `switch`, band 14000 to 15000 cm-1, day 182 of 2005; interfaces against kernels: one band at 550 nm. Tables: finite gradients and float32 values on `real`, `synthetic`, `switch`; jit equals eager on `real`, `switch`. Default on `switch`: droplet factor with the minimum 0.1 and the maximum 3 exactly, mixed albedo in [0, 1]: (a) accept | a | a | a | a |
| Y43 | the inputs of the fixture run that no row names in numbers. Latitudes of the columns 9 to 16, whose longitudes are a threshold of the wrap and the first number beyond it ("Fixture design"): 9 and 10, east of plume 1, 3 degrees north of it; 11 and 12, west of it, 3 degrees south; 13 and 14, east of plume 3, 2 degrees north of it; 15 and 16, west of it, 2 degrees south; half levels stretched with the exponent 1.5 to 30 km; orography of column 21 10 m above its third level. Wavelengths 300, 550, 700 nm and its two neighbours, 3470 nm. The dates `EDGE_DATES`, `NWP_ONLY_DATES`, `SYNTHETIC_DATES`, `SYNTHETIC_NWP_ONLY_DATES`, every day of 2005 and 2012 (not for `switch`: GLM's correction), and the pairs `CLOUD_NUM_PAIRS` of `fixtures.py` (those of `real`, `synthetic` and `clamp` one by one in the vote; those of `switch`: Y44). Stop cases: one zero-width band at 14285 cm-1. AES cache check: a second call with all longitudes moved by 1 degree leaves the filled factors unchanged, exactly: (a) accept | a | a | a | a |
| Y44 | the lists that votes named only by their count. Date pairs (local, reference) of `switch`, 1 July of each year: 1850 against 1851 to 1855 (upper limit), 1856 to 1860 against 1850 (lower limit), 1864 against 1861 to 1865 (floor). Columns that must have a recorded gap above 1e-5: 2, 3 (sea level), 7, 8 (15 km), 11, 12 (orography) of `switch`, 0, 1 of `real` (optical-depth threshold); for the limits the pairs 1, 2, 3, 6, 7, 8, 11, 12, 13, counted from 0. Kernel outputs: 1 July 2005 12:00, 1 January 1851, 24 December 2012; `clamp`: 1 July 2005 12:00, 1 July 1850, 1 July 1851. Stop cases: NWP weights on 1 January 2101, day 0 of 2005, day 366 of 365; NWP interface on 1 January 2101; droplet factor with the local date 1 July 1849; AES interface on 31 December 2100; AES weights at 1849.5, -0.5, -2**-55: (a) accept | a | a | a | a |
| Y45 | what the prompt of D7 did not state, and the last checks codex named. Tables `real`, `synthetic`, `clamp`: heights -0.0 and +0.0 at the two lowest levels of column 24, thicknesses unchanged; the five surfaces repeat with the column number; column 22 has the orography at its lowest level, column 23 the level nearest 15 km moved to 15000 m; poles: column 19 at longitude 0, column 20 at 180; random longitudes of 21-27 in [-180, 180), of 28-35 in [0, 360), latitudes in [-90, 90). Scripts: `compare_port.py` ends with status 0, 4 (a difference) or 1 (a crash); `smooth_gaps.py` stores non-zero gaps only and stops on a non-finite output. Fixture run: the weights of the AES interface are checked with the first host band only; the eastward longitude widths of plume 1 in ICON's file must be 13 and 80 degrees. Tests: zero background optics in the test of the interfaces on the edge dates; exactly 8 arrays of scattering moments in the gap table and 12 columns of `switch` with the lowest level at or above the orography: (a) accept | a | b (every setting listed is right; the orography of column 21 and the seed should be named too: they are in Y43 and Y19) | a | a |
| Y46 | the hard derivative that the gradient test compares with (X2): (a) in reverse mode, and it must be finite; tolerance unchanged | a | a | a | a |
| Y47 | the test of the infinite slope: (a) reverse mode; not finite at the clip, finite at 0.3 of the band, exactly 0 at the clip once `beta` of this clip is 4 for all nine plumes, the default finite in both modes; (b) the auditor's repair, forward mode with `beta_b(4)` = 12 for the two sea-level cases | a | a | a | a, then Y48 |
| Y48 | the same test, first control: (a) `beta` of this clip is 4 for the eight plumes other than plume 4, whose slope must be +infinity at the clip, not only "not finite"; the rest as in Y47 | a | a | a (its finding D25 1) | a |

## Review findings and what was measured

| who | finding | outcome |
|---|---|---|
| codex (D8) | the interface optics arrays are bottom-up, not top-down | confirmed in the source (NWP :617-634); bank description corrected |
| own assert | the next representable longitude beyond the -260 and -180 thresholds rounds back onto the threshold | columns are stepped until the offset really differs (`fixtures.beyond`) |
| own check | the real file has fill values in `year_weight` | measured: 167 years of data; dates restricted (F1) |
| GLM, codex (F2) | the 1e-6 floor was not shown to bind: the upper limit masks it | confirmed; the 1851 column and the (1850, 1850) pair added; the run fails unless the designed values occur |
| codex | the AES geometry factors bypassed the padding and written checks | confirmed; `Case.f_active` now checks both |
| codex | any `STOP` passed as a stop case | confirmed; ICON's own message and exit status are required |
| codex | two checks on omitted optional arguments could not fail | confirmed; removed |
| GLM | `f3 == f1` would hide a mix-up of this and next year's weights | refuted: f1..f4 are geometry factors without time; the time weights are banked for 743 dates |
| GLM | "background unchanged in 1850" holds only where `year_weight(1850) = 0` | refuted by the synthetic table (non-zero 1850 weights, background still unchanged): the skip is the year test |
| codex review 1 (job 11922712, commit 1e18c9d557, `reviewA1_codex.out`: FIX) | the build check looked at `wp` only | confirmed; `run_oracle.load` requires `wp` = `rp` = 64 bit, and the AES size PARAMETER `nyears` must equal the file's dimension |
| codex review 1 | the floor-sensitive ratio was only required to lie inside the limits | confirmed; it must now equal kernel `dNovrN(1851) / 1e-6` exactly (it does: 0.9853747388460443) |
| codex review 1 | a Fortran `STOP` exits with status 0, so on a first run a table could be missing in all three builds unnoticed | confirmed as possible; the job requires each `.npz`, its result line and a fresh output directory |
| codex review 1 | the prefill does not protect `INTENT(INOUT)` optics, and the AES time weights came from module storage | confirmed; the wrapper seeds the module weights with the caller's prefill; the limit for the optics is stated under "Harness rules" |
| codex review 1 | bank table: synthetic has 746 AES dates; the banked manifest had no `.npz` hashes | confirmed; corrected, manifest taken from the proof job |
| codex review 1 | T15: the two profile forms also differ in the sign of zero below the orography | confirmed by reading; reworded |
| codex review 1 | AES :629 branches are not a copy-back (the dummies are `INTENT(IN)`) | confirmed; reworded |
| codex review 2 (job 11922743, commit 9dde46df41, `reviewA2_codex.out`: FIX) | the job passed if the banked files were deleted | confirmed; the bank is required unless `FIRST_BANK=1` |
| codex review 2 | an untracked include file next to `shims.f90` would shadow the generated one | confirmed as possible; the preflight refuses untracked files next to the harness |
| codex review 2 | not every buffer was checked: the clamp `aod_550` was discarded unchecked, the AES geometry padding uses -99999 | confirmed; every call checks the unused columns of its buffers, the clamp `aod_550` is checked, the text states the two prefill values |
| codex review 2 | the "negative zeros" note counted the sign bit, so a negative value would count too | confirmed; the note counts negative zeros and negative values separately |
| codex review 2 | "the two variants are never banked on the same time weights" is wrong for 1851-01-01 | confirmed; the UNCOVERED entry is narrowed and the run reports the `dNovrN` comparison on that date |
| codex review 2 | routine table: the AES cache test is on `f1(jcs, 1)`, not on the first element | confirmed; note corrected |
| codex review 3 (job 11922759, commit aa42d1b099, `reviewA3_codex.out`: FIX) | any non-empty `FIRST_BANK` skipped the bank comparison | confirmed; only `FIRST_BANK=1` does |
| codex review 3 | an ignored include file would pass the untracked-file check | confirmed as possible; the job refuses `splumes_memory_decl.inc` next to `shims.f90` explicitly |
| codex review 3 | the synthetic year weights were not all distinct (plume 3: 1850 = 1851) | confirmed; offsets per year and per week added, what the table promises is asserted, `synthetic.npz` regenerated (changes the numbers voted in G6: codex's finding, the author agreed; GLM not reachable, HTTP 429) |
| codex review 3 | the `dNovrN` comparison note called `a - b == 0` bitwise | confirmed; it compares bytes |
| codex review 3 | "the flag would be read uninitialised" overstated for the CPU build | confirmed; reworded |
| codex review 3 | the negative-zero count was quoted from a job older than the corrected counter | confirmed; quoted from job 11922773 |
| GLM review of the wrapper (commit 02293aac30) | first answer FIX with four points (shared `dz` orientation, reused optics buffers, the time-weight prefill, one datetime for two uses) on a condensed listing that had dropped the per-entry dummy arguments | all four refuted against the code (each call has its own entry and fresh buffers; kernels get `z`/`dz` bottom-up, interfaces `zf`/`dz_td` top-down; the interface cloud-number factor equals kernel `dNovrN/1e-6` bit for bit on the designed column); second answer on the full description: `VERDICT: SHIP` |
| codex review 4 (job 11922783, commit 02293aac30, `reviewA4_codex.out`: FIX) | the committed manifest had no hashes of the banked files (it came from the `FIRST_BANK=1` job) | confirmed; replaced by the manifest of proof job 11922782 |
| codex review 4 | `PYTHONOPTIMIZE` inherited by the job would remove the generator's assertions | confirmed as possible; the job unsets it |
| codex review 4 | T14 read as if AES used the cached factors without the time weight | confirmed (wording); T14 names the factors per variant |
| codex review 4 | T3: AES evaluates the two integer powers inside the column loop | confirmed; reworded |
| codex review 4 | routine table: the NWP year index comes from the calendar year, not from the day of year | confirmed; note corrected |
| codex review 5 (job 11922807, commit 798b2fdbad, `reviewA5_codex.out`: FIX) | 2012-12-24 00:00 is banked twice, so "108 of 743 dates differ" counts it twice | confirmed; stated as 107 of 742 distinct dates (the bank is unchanged) |
| codex review 5 | a failing `git status` counted as a clean tree; the two ICON data files were hashed but not checked | confirmed as possible; the job fails if `git status` fails and requires the pinned sha256 of both files |
| codex review 5 | column 24 (-400 m surface) has no level with `z < 0` (its two lowest are the signed zeros) | confirmed; the text names the six columns that have one |
| codex review 6 (job 11922822, commit 51d1e0a11b, `reviewA6_codex.out`: FIX) | "nothing of fill-value size is banked" is true for the outputs only: `par_year_weight` holds the file's fill values | confirmed; the claim is restricted to oracle outputs |
| codex review 6 | K3: `0**negative` needs the matching end (`beta_a < 1` at `eta = 0`, `beta_b < 1` at `eta = 1`) | confirmed; reworded |
| codex review 6 | the handoff counted four codex rounds | confirmed; corrected |

| codex check of the hard port (job 11932141, commit cb0cfa017d, `voteW_codex.out`: `VERDICT: SHIP` for the hard form) | `width_ge` (T10) undetected by the bank | confirmed (job 11931987: 62/62 arrays bitwise with the mutant); the table `switch` has a zero-offset column and detects it (job 11932512) |
| codex check | the comparison replaces the production math functions, a broken default binding could pass | confirmed as possible; `test_hard_form_with_the_shipped_math_functions` compares the table `switch` without the callbacks to 1e-11 relative |
| codex check | removing the 1850 skip or ignoring supplied cached factors could pass the comparison | true of the comparison, not of the test file: `test_no_plumes_up_to_1850` and `test_cached_geometry_factors_are_used_as_given` cover both (mutants above) |
| codex check | the arrays counted include Python-generated year fractions | confirmed; stated in the audit record |
| GLM check of the hard port (2026-12-24, formulas pasted from commit 0a308abb9b): SHIP for NaN-free inputs, otherwise FIX | it assumed that `MIN(1, q)` and `MAX(1e-6, ref)` compare their first argument first, so a NaN wavelength or reference would differ | refuted by the object code of job 11932200 (`objdump.txt`): `movsd ref,%xmm1; maxsd %xmm0,%xmm1` is `(ref > 1e-6) ? ref : 1e-6`, and `minsd %xmm1,%xmm0` with `xmm0 = 700/lambda` is `(q < 1) ? q : 1`, as rule T5 and the port have it. Shown the object code, GLM withdrew the point: `VERDICT: SHIP` (answer in `glm_hard_check.txt` of the log directory) |

### Stage D (adversarial review of the whole branch by codex and GLM)

Prompts and answers: `reviewD<round>_*` and `glm_D<round>_*` in the log directory.

| who | finding | outcome |
|---|---|---|
| author of stage D, before the first round | the check_grads probes of the height switches ran on the NWP kernel only; the AES kernel clips and masks at its own lines | confirmed; AES probes added, with mutants |
| author of stage D | a NaN height was turned into an empty level by the default, where ICON's column becomes NaN | confirmed by reading and by the mutant above; the NaN now stays (vote Y6), test added |
| codex D1 (job 11933191, commit ab6569af3b: FIX) 1 | float32: a column whose levels lie just below 15 km gives 0/0, and at 12 km the derivative of the plain division overflows | measured (job 11933243): true from 14 km (value) and 12 km (gradient) on, not below 10 km. The division goes through `stable_div`; the underflow is recorded in the docstring, not rescaled (vote Z2), because no surface on Earth is above 9 km |
| codex D1 2 | the two probes of the optical-depth switches ran on the NWP routines only | confirmed; AES probes added, with mutants |
| codex D1 3 | the recorded gap is the maximum over a group of arrays of both variants, so a change in one array can hide | confirmed: the group maximum 9.8e-1 (asymmetry) hid the 1.9e-1 of the plume optical depth below the orography; gaps are now stored per array (vote Z1) |
| codex D1 4 | compare_port.py trusts the banked files: a swapped file agrees with itself | confirmed as possible; the files must match the sha256 in `banked/manifest.txt`, test added |
| codex D1 5 | the oracle job does not check the coverage it reports; an emptied routine table would pass | confirmed as possible; the job compares `coverage.txt` and `libm_sites.txt` with the bank |
| codex D1 6 | an assignment to the INTENT(INOUT) optics that ICON skipped would not be seen by a prefill | true and stated under "Harness rules"; no change: the coverage list shows every line of both interfaces executed, and it is compared now |
| codex D1 7 | two sentences of this file claimed too much (fractional year; last commit that changed the port) | confirmed; reworded |
| codex D2 (job 11933360, commit 48351f6e4c: FIX) 1 | compare_port.py imports the installed port but prints the commit of its own checkout | confirmed as possible (the Slurm jobs set PYTHONPATH to the checkout); the script now refuses a port from another checkout |
| codex D2 2 | the orography probes move the level, not the orography: a stopped gradient to the orography would pass | confirmed; probes `surface-nwp`, `surface-aes` added, with a mutant |
| codex D2 3 | the ramp of the asymmetry ends where the SCATTERING depth is 1e-9, which the continuity test did not visit | confirmed; that end added, with a mutant that has a kink only there |
| codex D2 4 | f3, f4 taken for f1, f2 would pass: ICON's factors are equal in every fixture | confirmed; test with zero background factors added, with a mutant |
| codex D2 5, 6 | the docstring says a column without a level in 0-15 km is NaN, true in NWP only at or above the orography; HANDOFF named an old commit | confirmed; reworded |
| codex D3 (job 11933903, commit 6dccc33839: FIX) 1, 2 | the default is NaN in float32 for a column with one level 1.5 cm above the sea and the next at 16 km, and in any precision for a column whose only level below 15 km is at 0 m, 2 m below the orography, where ICON's NWP variant writes 0 | true by the formulas; both are columns without a level inside the scheme (K2, votes W8, Z2), so the behaviour stays and the docstring names the cases |
| codex D3 3 | a stopped gradient to the layer thickness in the AES interface would pass | confirmed; `test_default_gradient_to_the_state` compares each interface with finite differences in every input, with a mutant |
| codex D3 4 | the limiter probes put the ends of the bands 0.0025 beside the visited points | confirmed; the probes are written in the operand ratio, so the ends are at 0 and 1 exactly, with a mutant that has a kink only at the upper end |
| codex D3 5 | the checkout check of compare_port.py accepted a nested checkout and was not used by smooth_gaps.py | confirmed; the exact file is required, at import |
| codex D3 6 | the oracle job did not check the committed manifest against the committed files | confirmed as possible; it does now |
| codex D3 7 | a job number out of date; `verdicts.txt` not there yet | reworded; the file is written when both reviewers have answered on one head |
| codex D4 (job 11934136, commit e67881da8f: FIX) 1 | the test against finite differences left out the droplet-factor interface | confirmed; added, with a mutant |
| codex D4 2 | the interfaces are compared with ICON on one date of an ordinary year, so a wrong year length in the interface alone would pass | confirmed; `test_interfaces_select_the_week_icon_selects` runs the nine edge dates after 1850, with mutants |
| codex D4 3 | the manifest check counted lines, so one file named twice would pass | confirmed as possible; each file must have its own line |
| codex D4 4, 5 | "byte-identical" in the summary and the routine table without its conditions; the centimetre case of the float32 underflow holds for the default only | confirmed; reworded |
| GLM D1, Fortran side of the oracle (`reviewD1H1_glm.answer`, commit e67881da8f: FIX) 1 | nothing ties the order of the wrapper's arguments to ICON's dummies; a swap would compile | refuted by the comparison: ICON's own interfaces call the kernels themselves, and one port matches the bytes of the interfaces AND of the kernels called through the wrapper, so no argument is swapped, except possibly f1 with f3 and f2 with f4, whose values ICON makes equal; those were read by eye |
| GLM D1 2, 3 | the in-memory file accepts dimensions that do not match the values, and a name longer than its buffer | cannot happen with the driver (one array gives both), but cheap to refuse; two checks added |
| GLM D1 4, 5, 6 | the bank comparison was gated on its text, not its exit status; the stop cases of the coverage build were not compared; a FIRST_BANK=1 job checks less | the first two changed; the third is the purpose of FIRST_BANK, and a bank counts only after a job without it |
| GLM D1, fixtures and driver (`reviewD1H2_glm.answer`, commit e67881da8f: FIX) 1 | the optical depth and the factors f1..f4 are reused between calls without a check that they are unchanged | refuted: they are `INTENT(IN)` in ICON's kernels and in the wrapper, and the port, which recomputes them, matches every wavelength bit for bit |
| GLM D1 2 | the comment on the stop case `-2**-55` reads as if week 53 were tested alone | reworded: `iyear < 1` holds too, in the same IF (stated under UNCOVERED) |
| GLM D1 3, 6 | `compare` passes on equal subsets of the files; `same` ignores surplus arrays | the job requires each file anyway; both made strict |
| GLM D1 4 | plume 1 of the table `switch` is active after 1865 | refuted: `year_weight[:, 0] = 0.0` clears all years before 1850-1865 are set |
| GLM D1, port (`reviewD1P_glm.answer`, commit 1d6a5c0311: FIX) 1 | byte identity holds only with glibc's functions swapped in | true and stated in the docstring and at the top of this file; with XLA's functions the port meets ICON to 1e-11 (tested) |
| GLM D1 2 | the docstring lists the gaps of the optical depth but not those of albedo and asymmetry | confirmed; added |
| GLM D1 3 | the wrap and the east/west widths jump in longitude, so they are not "state independent" | the longitude is a coordinate of the grid, not model state (RULE 5, out of scope); the docstring now says that they are discontinuous in it |
| GLM D1 4, 5 | the default returns NaN for a NaN or infinite droplet ratio, ICON a limit | true; `dNovrN` is finite for finite inputs, and a NaN is better seen than hidden; stated in the docstring and tested |
| GLM D1, tests and scripts (`reviewD1T_glm.answer`, commit f0ad596117: SHIP) 1 | nothing bounds a recorded gap from above: a ramp with a bump and a regenerated table would pass | confirmed; the largest gap of each switch in the optical depth, the droplet ratio and, for the ramp of 1e-9, the albedo and asymmetry is bounded by the number in the docstring (vote Y8) |
| GLM D1 2 | no test compares float32 values | confirmed; test added, 1e-5 absolute (vote Y7); largest difference measured 2.3e-6 (job 11935164) |
| GLM D1 3, 4, 5 | a bank stripped of arrays, with a new manifest, would compare as all bitwise; port values below 1e-308 are not counted; gaps are relative to the largest value of the array, not of the column | known limits, no change: the test requires "92/92 arrays"; XLA flushes such values; the normalisation is stated with the table |
| codex D5 (job 11935818, commit 201974a92c: FIX) 1 | the edge dates were tried as the local date of the droplet factor, not as its reference date | confirmed; both roles tested, with a mutant |
| codex D5 2 | the ceilings left out `nwp_wl_aod`, the array with the largest gaps | confirmed; added, with a ceiling over all arrays of a switch and one for the scattering moments |
| codex D5 3, 4 | the answer on the wrapper's argument order claimed too much for the equal factors; the number of the last rebuild was old | confirmed; reworded |
| codex D6 (job 11936196, commit d12e159cb9: FIX) 1 | the test of the years without plumes tried 1850 only; `== 1850` for `<= 1850` would pass | confirmed; 1849 and 1700 added, with mutants |
| codex D6 2 | with a NaN orography the default gave the whole column plumes, ICON and the hard limit none | confirmed; the ramp is written as a step above the lower end of its band, which is 0 for NaN and the same function otherwise (vote Y9), test added, with a mutant |
| codex D6 3 | geometry factors returned without their gradient would pass | confirmed; the gradient through a second call with the returned factors is compared with the direct one, with a mutant |
| GLM D2, harness and tests (`reviewD2F_glm.answer`, commit d12e159cb9: SHIP) 1 | the float32 test drops the droplet ratio of the AES interface | refuted: `[:4]` keeps optical depth, albedo, asymmetry AND the ratio; the geometry factors are dropped |
| GLM D2 2 | no run shows the oracle job failing on a moved bank | done: job 11937106, on a throwaway commit with one banked value moved by one unit in the last place (its manifest line refreshed), ends `GATE FAILED: banked fixtures moved`, `ORACLE_JOB_FAILED`, exit status 1 |
| GLM D2, port (`reviewD2P_glm.answer`, commit d12e159cb9: SHIP) 1, 2 | for `beta_a = 1` ICON's power is 1 at the clip, the default 0; `max_rel` lies up to `width/4` above the larger operand | the first is now in the docstring; the second is the repo helper's documented formula and moves the factor inside its limits (for widths up to 1.87, see codex D15) |
| codex D7 (job 11937410, commit 18b3ec1f29: FIX) 1 | the test of the reused factors looks at the optical depth, which f3 and f4 do not enter | confirmed; the droplet ratio added, there and (author) in the finite-difference test of the AES interface, with mutants |
| codex D7 2 | `depth >= TINY` for `depth > TINY` would pass | confirmed; test at the smallest normal number and one unit above it, with a mutant |
| codex D7 3 | the asymmetry is ramped on the scattering depth, the docstring said optical depth | confirmed; reworded |
| codex D7 4 | the rule checks of that commit were still running when the log was read | finished since: job 11937337, `1 failed, 15526 passed, 4 skipped`, the failure of `origin/main` |
| GLM D3 (`reviewD3G_glm.answer`, commit 18b3ec1f29: SHIP) 1, 2 | an infinite height at an infinite orography; the background weight not compared in the test of the short table | neither state nor defect plausible, as GLM says; no change |
| GLM D4 (`reviewD4G_glm.answer`, commit 274712fb35: SHIP) | no findings | - |
| codex D8 (job 11937765, commit dd8acd5636: FIX) 1 | hard widths as the default argument of one kernel alone would pass: the tests always hand the widths over | confirmed; test of the default of every public function, with mutants |
| codex D8 2 | the AES year gate written with the year fraction would pass: 31 December 1850 has the fraction 1851 | confirmed; date added, with a mutant |
| codex D8 3 | the AES interface handing f1, f2 on for f3, f4 would pass | confirmed; checked through the interface, with a mutant |
| codex D8 4 | `smooth_gaps.py` calls its hard side bitwise ICON, but it runs with XLA's math functions | confirmed; reworded (6.4e-16 from ICON) |
| author of stage D, after D8 | rounds 4 to 8 had each found an edit of the port that no test sees | the systematic run above: 20 more found and closed |
| GLM D5, harness, Fortran side (`reviewD5H1_glm.answer`, commit dd8acd5636: SHIP) 1, 2 | `oracle_setup` ignores a number other than 1 and 2; the stand-in `netcdf_dimlen` does not check that the file is open | true; the driver calls only 1 and 2, and the number of years returned is the caller's own; no change |
| GLM D5, fixtures and driver (`reviewD5H2_glm.answer`, same commit: SHIP) 1 | "a few metres above sea level" for columns 2-6, one of which is at 120 m | confirmed; reworded with the rebuild of the bank |
| GLM D5 2, 3 | no interface column lies exactly on a longitude threshold; the unused `dNovrN` buffer is not checked in one control call | the wrap is one function for kernels and interfaces, and the kernels have such columns; the control claims the optical depth only |
| GLM D5, port (`reviewD5P_glm.answer`, same commit: SHIP) 1 | an infinite droplet ratio also becomes NaN in the default | confirmed; stated in the docstring, tested, with a mutant |
| GLM D5, tests of the smooth form (`reviewD5T1_glm.answer`, same commit: FIX) 1 | the droplet ratio of both interfaces is outside the finite-difference checks ("4th output" of the NWP interface, `out[4]` of the AES one) | refuted by the code: `nwp_add_bc_aeropt_splumes` returns three arrays and no ratio; the AES interface returns `(aod, ssa, asy, x_cdnc, f)`, so the ratio is `out[3]`, which the state test adds and `[:4]` keeps; `out[4]` holds the geometry factors. Mutant "droplet ratio of the AES kernel without its gradient" fails two tests (job 11937466) |
| GLM D5 T1 2 | the `floor` probe is of order 1e-6, so its tolerances cannot fail | refuted: it is 1e-6 / MAX(1e-6, 1e-6 times the ratio), of order 1; a kink at one end of that band fails it (job 11933949) |
| GLM D5 T1 3 | the finite-gradient test differentiates the band limits, not albedo and asymmetry | refuted: `wv1, wv2` are taken out before `*optics`, so the six arguments are zf, dz, z_sfc, aod, ssa, asy |
| GLM D5, oracle tests and compare_port.py (`reviewD5T2_glm.answer`, same commit: SHIP) 1, 2, 3 | a fifth table named in the manifest is not opened; the test file runs two of nine mutants; the year fractions compared are the driver's | the oracle job refuses a bank that is not the four tables; vote Y17; the oracle job checks on 740 dates that ICON's own year fraction selects the same weights, and this file says whose numbers they are |
| codex D9 (job 11939682, commit 6820782c67: FIX) 1 | two of the 22 edits said to change nothing change a derivative at an exact tie of the hard MIN | confirmed; stated above |
| codex D9 2 | the gradient through the un-normalised asymmetry of an aerosol-free level could be stopped at that one use | confirmed; the derivative at zero aerosol is checked for the asymmetry too (0.5), and the second systematic run looks at every use of every value |
| codex D9 3 | the test without plumes compares with a `zip` that ignores a missing array | confirmed; the number of arrays is checked, `strict=True` elsewhere, and the second run drops each returned element |
| GLM D6, port (`reviewD6P_glm.answer`, commit 6820782c67: FIX) 1 | `max_rel` is `b + 0.5 u smoothstep(u/w)`, so the droplet limits have slope 0.5025 at a join | refuted by the code: `_unit_ramp` is the linear `clip(u/w, 0, 1)` (its docstring says so), so the bridge is `b + u**2/(2w)` with slope 1 at the join. `test_switch_is_continuous_and_exact_outside_its_band` compares the slopes on both sides of both joins for `floor`, `lower_limit` and `upper_limit` to 1e-3 |
| GLM D6, harness, Fortran side (`reviewD6H1_glm.answer`, same commit: SHIP) 1, 2 | the job echoes the compiler version and does not refuse another one; `oracle_setup` as in D5 | the path names gcc-10.2.0, and the manifest records the version printed; no change |
| GLM D6, fixtures and driver (`reviewD6H2_glm.answer`, same commit: SHIP) | no findings | - |
| GLM D6, tests of the smooth form (`reviewD6T1_glm.answer`, same commit: SHIP) 1 | the droplet limits have no probe in the AES variant | ICON's AES variant has no limits; its interface returns the ratio as it is |
| GLM D6 T1 2 | the column sum of the default is checked for the NWP kernel only | confirmed; added for the AES kernel |
| GLM D6, oracle tests and compare_port.py (`reviewD6T2_glm.answer`, same commit: FIX) 1 | a year test copied into the droplet factor would pass unless the bank has a pair with a date up to 1850 ("if the bank contains such a pair, this finding is void") | void: `CLOUD_NUM_PAIRS` has 1850-07-01 as local and as reference date in `real`, `synthetic` and `clamp`, and `switch` has 1850-07-01 in ten pairs |
| GLM D6 T2 2, 3 | compare_port.py does not say that three of the 92 arrays are the harness's year fractions, and says that each routine is jitted | confirmed; both reworded |
| codex D10 (job 11940467, commit 77f14ee546: FIX) 1 | the NWP week written with the seconds of the day, as in the AES variant, would pass: both swept years are banked at midnight and no other date crosses an NWP week within a day | confirmed; each day of 2005, one second before its end, is compared with ICON's weights for its start, with a mutant |
| codex D10 2 | compare_port.py prints the commit of a checkout whose files have uncommitted changes | confirmed; the commit is then marked `-dirty` (shown in job 11940897). The Slurm jobs refuse such a checkout |
| GLM D7 (`reviewD7*_glm.answer`, five parts, commit 77f14ee546: SHIP five times) | harness: `oracle_setup` and `shim_put_var` accept numbers the driver never passes; `same()` compares bytes, not shapes; the generator's checks are assertions | no change: a wrong value would move the bank comparison; the shapes compared are equal; the job unsets PYTHONOPTIMIZE |
| GLM D7, port 1, 2, 3 | with no level between 0 and 15 km and all levels 7.5 m or more below the orography the gradient to `dz` is NaN while the values are right; the hard-limit dict needs `MACv2SPConfig(**...)`; the argument order of `aes_sp_aop_profile` is not that of the NWP kernel | true; such a column is outside the scheme (K2, vote W8); the name is the one of all ICON ports; the order is ICON's |
| GLM D7, tests 1 (T1), 1 (T2) | an edit of a ramp below the tolerance of the recorded gaps (5e-8), or an error of XLA's `log` of 1e-9 only at arguments of the table `real`, would pass | below the stated tolerances (gaps 1e-6 relative; as shipped 1e-11 on `switch`, measured 2.8e-13 on all tables); no change |
| GLM D8, oracle tests and compare_port.py (`reviewD8T2_glm.answer`, commit a549e92c0f: SHIP) 1, 2 | the shipped math functions are compared on the table `switch` only, to 1e-11; the known limits of compare_port.py | as under UNCOVERED; no change |
| codex D11 (job 11941102, commit a549e92c0f: FIX) 1 | a Gregorian year length instead of the caller's would pass: every banked date is Gregorian | confirmed; a year of 360 days is tested in both variants and all interfaces, with mutants |
| codex D11 2 | a `.squeeze()` that drops the axis of a single column would pass | confirmed; the shapes of every public function for one column, level and band are tested, with mutants |
| author of stage D, after D11 | rounds 8 to 11 had each named one or two edits more; the claim that the port hands on the fill value had no test | test added (Y27); codex asked for ALL remaining edits at once, three times |
| codex, list Y28 (`voteY25_codex.out`, job 11941169, commit 957ad710d3) | ten edits expected to pass (votes table) | nine confirmed; one (TINY of double precision in float32) was caught already by the float32 tests. All ten caught now |
| GLM, answer to Y28 (`voteY25_glm.answer`) | the AES year fraction without the seconds would pass | refuted: the bank's main date is day 182 at 12:00, week 27 with and 26 without them; `65/92 arrays` (job 11941957) |
| codex, lists Y29 and Y30 (`voteY28_codex.out`, job 11941958; `voteY29_codex.out`, job 11941977) | five more edits: ignored width fields, the asymmetry divided at TINY, a flat profile of twice the depth, AES seconds cut to hours, the plume optics divided at TINY | four confirmed; the hours are caught by the bank already (`89/92 arrays`, job 11942110): the year fractions of 05:59:59 and 23:59:59 are compared. Checks added for all five, with mutants |
| codex D12 (job 11942151, commit fe32b915e4: FIX) 1 | the seconds cut to whole hours in the AES interface alone, not in the helper, would pass | confirmed; the interface is tested on both sides of the week boundary, with a mutant. The checks of the fill value and of the column above 15 km, so far on helpers and kernels, go through the interfaces too (author, vote Y31), with mutants |
| codex D13 (job 11942293, commit 23bfb48840: FIX) 1 | the plume optical depth clipped at 0 in the wavelength kernel would pass and halve the slope at zero depth | confirmed; linearity through zero tested for both variants, and an inventory of hard operations for any further one, with mutants |
| codex D13 2 | for `beta_a < 1` ICON gives NaN at the level, not an infinite aerosol | confirmed; reworded under "Smooth default" |
| GLM D9 (`reviewD9T1_glm.answer`, `reviewD9T2_glm.answer`, both test files, commit 23bfb48840: SHIP twice) | the droplet factor is never called with a REFERENCE date outside the table; a ramp set to 0 for optical depths below 1e-30 would pass | the first added, with a mutant; the second is no number a column carries, no change |
| codex D14 (job 11942745, commit c2fb58e25c: FIX) 1 | a guard on the background albedo written with the port's own switch helper `if_` would pass, and the inventory did not count `if_` | confirmed; the inventory now lists every call it does not know as smooth, and counts comparisons; the background optics are followed through a level without plumes, with mutants |
| codex D14 2 | results of six edits missing in the table of mutants | confirmed (the author's slip); filled in |
| codex D15 (job 11942817, commit 4a8294bb31: FIX) 1 | `limiter_rel_width = 4`, which the check accepts, gives a droplet factor of -0.115 | confirmed (job 11942928); the default and the hard form are not affected, and the limits hold up to a width of 1.87. By vote Y34 (two to one, codex for a check in the port) the port stays, the range is recorded above and tested up to 1, and the missing upper bound of the shared helpers is reported |
| codex D16 (job 11942930, commit c3d521e39f: SHIP) 1 | "contains zero and both signs from a width of 2 on" (OPEN FOR COORDINATOR 7): at 2 exactly they lie on the edge of the band | confirmed; reworded |
| GLM D10, tests of the smooth form (`reviewD10T1_glm.answer`, same commit: SHIP) 1 | an edit of the default that acts only on depths between one and two times TINY (2.2e-308 to 4.5e-308) would pass | true; no number a column carries, no change (as in D9) |
| GLM D10, oracle tests and compare_port.py (`reviewD10T2_glm.answer`, same commit: SHIP) 1 | no test has more than one band, so a wavelength axis put first would pass | refuted: the banked optics of both interfaces have 18 bands (`out_nwp_add_aod` is 36 x 16 x 18), the interfaces hand all of them to the wavelength kernel at once, and they are compared bitwise (job 11942931) |
| independent audit, stage E (commit c3d521e39f; port, oracle, bank, default and tests passed) 1 | settings of the tests that no vote had named: the tolerance of the droplet limits, the bounds on the third band end, the AES probe of the optical-depth switch, the probes that move the orography | confirmed; votes Y35, Y36, Y38. The author searched both test files and the fixture run once more and put what else had only been voted on as "in the code" to the same vote (Y37, Y39, Y40) |
| audit 2 | the droplet factor leaves its limits at a width of 1.88 already, not first at 1.9 | confirmed (job 11943146: 0.1 at 1.87, 0.09998 at 1.88); reworded here and in the docstring of the test |
| codex, answer to Y35 (`voteY35_codex.out`, job 11943246) | `pytest.approx(0.1, rel=1e-12)` also allows 1e-12 absolute, its default, so the limit 0.1 was tested to 1e-11 relative | confirmed in pytest's source; the test has no absolute part now, and a lower limit raised by 5e-13, which passed before, fails (job 11943328) |
| codex D17 (job 11943342, commit babf419e35, the difference since c3d521e39f only: FIX) 1, 2 | numpy's own default tolerances stood beside the voted ones in three assertions | confirmed (1e-8 beside 1e-3, 1e-7 beside 1e-4 and 1e-3, on numbers of order one); set to 0, vote Y41 |
| codex D17 3 | two inputs without a vote: 1 January 2006 in the test of the reused factors, the longitude moved by 1 degree in the cache check of the fixture run | confirmed; the author then went through every number of the two test files, `fixtures.py` and `run_oracle.py`; the rest is in votes Y42 and Y43. Codex named one more there, the band of the stop cases (in Y43), and settings that had been voted on but were missing in the rows X1, X2, X3, X6 and Y28 of this file (completed). Of what GLM named there, the seeds are in Y19 and the poles, surfaces and columns 22 and 23 in D7; the signed zeros of column 24 had no vote until Y45 |
| codex D18 (job 11943755, commit b5a2c0226f, the difference since c3d521e39f only: SHIP) 1, 2, 3 | wording of this file: X2 bounds the magnitude of the derivative; the pairs of `switch` were not listed in the vote Y43; the handoff did not name the corrected docstring | confirmed; reworded |
| codex D19 (job 11943781, commit a3bd0a36aa, the same difference: SHIP) 1 | Y42 said "all inputs 1" for the shape test, whose scalar wavelength is 550 nm | confirmed; reworded |
| codex D20 (job 11943844, commit 4019a60249, the same difference: SHIP) | no findings | - |
| GLM D11 (`reviewD11d_glm.answer`, commit 4019a60249, the same difference: FIX) 1 | the date pairs of the table `switch` were in no vote | confirmed; vote Y44, together with the other lists that votes had named only by their count |
| GLM D11 2 | row Y28: levels 5 km apart cannot have the thicknesses 1, 2, 3, 4 | the numbers are right: height and thickness are separate inputs of both kernels, and the test sets them apart on purpose so that each level's share shows its own thickness; the row says so now |
| GLM D11 3 | no job named that runs the tests with the tolerances of Y41 | it had run: job 11943847 on 4019a60249, all of `test_icon_macv2sp_smooth.py`, `116 passed` |
| codex, answer to Y44 (`voteY44_codex.out`) | numbers of `fixtures.py` and two of the smooth test file that no vote row states | voted on in their prompts (D7, F4, G1, G6, Y1, Y19, Y33, Y34), except the signed zeros of column 24 (Y45); the rows D7, F4, G6, Y33 and Y34 state or name them now |
| codex D21 (job 11944491, commit c73f230255, `RULES.md` only: FIX) 1, 2 | the signed-zero heights of column 24 are in no vote prompt; the offsets of `synthetic()` are later than G6 | both confirmed; vote Y45, with everything else the prompt of D7 did not state and five settings that codex named when asked for all that is left; row G6 names Y1 |
| codex D22 (job 11944592, commit a4ea36dbb5, `RULES.md` only: SHIP) | no findings | - |
| GLM D12 (`reviewD12b_glm.answer`, commit a4ea36dbb5, the difference since c3d521e39f: FIX) 1 | row Y43: "3 degrees north (+260)" and "2 degrees north (+180)" cannot both be exact, the numbers in brackets being no latitudes | they are longitude offsets in degrees from the plume, as under "Fixture design"; the numbers are those of `fixtures.py`; the row says it in words now |
| GLM D12 2 | the droplet limits end at a width of 2.9/1.55 = 1.8710, by the formula of the band, not somewhere between the measured 1.87 and 1.88 | confirmed (at 0.1 the band of the limit 3 begins where 2.9 < 1.55 width); stated above |
| codex D23 (job 11945012, commit 73ee097f87, `RULES.md` only: FIX) 1 | the new wording of row Y43 gave both columns of a pair the same longitude offset; the second lies one step beyond the threshold | confirmed; reworded |
| codex D24 (job 11945096, commit f834eeacfd, `RULES.md` only: SHIP), GLM D13 (`reviewD13b_glm.answer`, same commit: SHIP) | no findings | - |
| second audit, stage E (commit f834eeacfd; port, oracle, bank, default, votes and pull request text passed) 1 | the check "not the hard derivative" of `test_gradient_through_the_switch` could not fail for five of its 15 probes (the four height clips and `orography-aes`): the hard derivative in forward mode is NaN there, and a NaN is close to nothing | confirmed; reverse mode, which must be finite (vote Y46). The auditor's edit, height ramps that end at a quarter of the band, passed this test before (the recorded gaps and the test of the width caught it, job 11945373) and fails it now (jobs 11945673, 11945871). The smallest distance of the two derivatives over the 15 probes is 2.1 % (15 km, x = 0.3: 0.893 against 0.912; job 11945760), the bound 0.1 % |
| second audit 2 | `test_hard_height_clip_has_an_infinite_slope[sea_level-nwp]` passed with `beta_a(4)` = 4 too, where the slope at sea level is 0 | confirmed; with `beta_a` of at least 4 for every plume both sea-level cases passed (job 11945673). In all four cases the forward derivative is NaN inside the band as at the clip (job 11945573). Reverse mode now, with a control inside the band and one for the exponent (vote Y47, then Y48) |
| author, after the second audit | is there another comparison in the two test files that a NaN decides? | no: of the 1536 calls of numpy's `assert_allclose`, `assert_array_equal`, `array_equal`, `isclose` and `allclose` in both files, those inside `check_grads` included, nine see a NaN, all in the two tests that expect one (`test_column_without_a_level_below_15_km`, `test_nan_inputs`; job 11945574, `152 passed`) |
| codex D25 (job 11945820, commit 58758e6cf7, the difference since f834eeacfd: FIX) 1 | the first repair asked for "not finite" with the exponents of the table: with plume 4 alone regular the sea-level derivative in reverse mode is a NaN as well, from the other plumes | confirmed (job 11945860). The other eight plumes are regular in the test now, and the derivative must be +infinity, which no NaN is (vote Y48) |
| codex D25 2 | the row "second audit 2" took an edit of every plume's exponent as proof for plume 4 alone, which in AES is one plume of a sum | confirmed; reworded |
| codex D25 3 | row Y47 called `beta` = 4 the exponent, which is 3 | confirmed; reworded |
| author of stage D, before the final round | settings of the tests added since round 1 (tolerances, bounds, seeds, probe points) had no vote of all three; "bitwise" stood without its conditions in three docstrings; `tests/unit/test_param_collector.py` had not been run | votes Y10 to Y20; docstrings completed and the difference as shipped measured (2.8e-13); the collector test is under HANDOFF |
| author of stage D | illegal widths were tested at one of the four functions that check them; the output type in float32 was not tested; nor a table with fewer years, where JAX would clamp the index | all added |

## OPEN FOR COORDINATOR

1. **Existing code of the same lineage.** `scripts/data/adapt_cmip6_aerosol.py` (NumPy, column form, offline) and
   its oracle `scripts/validate/macv2sp_oracle.F90` already port the reference MACv2-SP routine. The port is a new JAX
   kernel in `packages/`; the script is unchanged. Making the script call the kernel would be a change of its own.
2. **Years 2017-2100.** ICON's file has no data there and ICON would multiply with the fill value (K1). A port
   that is equal to ICON in its hard form does the same; refusing those years (what the repo script does) makes
   the port differ from ICON. Scenario weights after 2016 would be a new data source.
3. **Where the port reads the parameter table at run time.** Stage A banks the table inside the fixtures only.
   ICON's file (18960 bytes, CC-BY-4.0) differs from the 20080-byte `MACv2.0-SP_v1.nc` staged under
   `data/cmip6_forcing/aerosol/raw_macv2sp` of the main checkout (not compared).
4. **Which variant the repo uses when it is wired** (NWP or AES: they select different weights on 107 of the 742
   distinct dates of the real table, and AES reads the next year on 31 December). Not blocking: both are oracles and both can be ported.
5. **The interfaces compile again for every new date.** The date is four static integers (vote H4), so `jax.jit` of an
   interface needs `static_argnums` for it, and the AES date holds the seconds of the day. A caller that steps in time
   should compute the time weights outside and pass them as arrays, as the kernels already allow; how is a wiring question.
6. **Inputs that only wiring can supply**: the host's shortwave band limits, the calendar numbers (O4), and for
   the droplet factor an external droplet-number climatology (ICON multiplies `ext_data%atm%cdnc`).
7. **Upper bound of relative smoothing widths (shared code).** `validate_smoothing_width` accepts widths up to 9e18, but the band of `max_rel`
   and `min_rel`, `|a - b| < width (|a| + |b|)/2`, contains zero and both signs above a width of 2 (at 2 exactly they lie on its edge), for every caller. A droplet factor of
   this port leaves [0.1, 3] above 1.8710 (measured: 0.09998 at 1.88). Codex would refuse widths above 1 in this port; Claude and GLM leave it to a change of the shared
   helpers (vote Y34), which is outside this branch.

## Choices

Stages B, C and D: every choice is in the vote tables H, S, W, X, Y (Y1 to Y48) and Z; UNASKED: none. (After the first audit every number of the two
test files, `fixtures.py` and `run_oracle.py` was compared with the tables: Y35 to Y45.) Stage A:

Every choice below was made while implementing the voted design and then put to the vote
(`voteG_prompt.md`, `voteG_codex.out`, job 11922697). VOTED: D1-D11, F1-F6, G1-G7.

UNASKED: none. Three choices that stage A had made without a vote of all three (the offsets of the synthetic table, the
hardening of the oracle job, the file name `prepare.py`) were put to the vote in stage D: Y1-Y3.

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| G1 | geometry 36 columns x 16 levels instead of the 40 x 24 named in D7 (bank 1.8 MB) | a accept | a | a | a |
| G2 | the visibility line REPLACES the blank line 32 (ICON line numbers kept) instead of being inserted | a accept | a | a | a |
| G3 | "no data" = |value| >= 1e30 in `year_weight`; outputs of that size are not banked: (a) accept, (b) compare with `_FillValue` exactly | a | a | b | a; codex's point measured instead: `read_table` asserts that every such value equals the variable's `_FillValue` |
| G4 | interface longitude/latitude = `deg2rad` of the kernel degrees, longitude mapped to [-180, 180) | a accept | a | a | a |
| G5 | what is banked at which dates (interface optics and wavelength profiles for one date): (a) accept, (b) more | a | a | b (also 2012-12-24 at the interfaces) | a |
| G6 | all numbers in `synthetic()` and `clamp()` of `fixtures.py` (the offsets per year and per week came later: Y1) | a accept | a | a | a |
| G7 | NWP stop cases exit with status 1 from the stand-in `finish`, recorded as the stand-in's | a accept | a | a | a |

## HANDOFF

- Branch `feat/icon2-macv2_sp_simple_plumes`; trees `_icon2_macv2_sp_simple_plumes_edit` (edit) and
  `_icon2_macv2_sp_simple_plumes_job` (jobs); logs `icon_port_jobs/scope2/macv2_sp_simple_plumes/` (`jobids.txt`;
  `sync.sh` pushes and moves the job tree, `go.sh <tag> "<command>"` submits); build output
  `_icon2_build/macv2_sp_simple_plumes/out_<job>`.
- Stages A, B and C done; their record is above. Oracle, bank and rules: stage A; hard port, comparison and oracle tests:
  B; smooth default, gap table and smooth tests: C.
- Stage D: review rounds in the table "Stage D". `verdicts.txt` in the log directory names the reviewed head, the codex
  job, the answers of both reviewers and the proof jobs of that head (port against the oracle with nine mutants, oracle
  rebuild, both test files, rule checks). The two systematic runs: `mutation/` in the same directory (`run_mutants.py`, lists of the edits). GLM only through the shared queue (brief section 10).
- `tests/test_no_formula_reimpl.py::test_no_canonical_formula_reimpl[exner_potential_temperature]` is the one red rule check. It fails on `origin/main` alike: job
  11933070 on main at 8860508de7, `1 failed, 28 passed`, naming `dcmip2008/inertio_gravity_3_2.py` and
  `dcmip2012/gravity_wave_3_1.py`, which this branch does not touch.
- Three tests of `tests/unit/test_param_collector.py` (`test_spec_modules_matches_gate_annotated_set`, `test_seeded_values_recover_defaults`,
  `test_as_dict_respects_declared_finite_bounds`) fail on this branch (job 11937552, `3 failed, 33 passed`). They come from the branch's old base
  5aee8e3658 and are green once the branch is merged with main (throwaway merge of 23bfb48840 with main 20e33182ee, job 11942300: these, both test files of the
  scheme and four rule checks, `527 passed`). `pytest --collect-only tests/atmosphere` ends without an error (job 11942518).
- The last review round is on the last commit, so its result cannot stand in this file: `verdicts.txt` and the pull request have it.
- Stage E, first audit (on c3d521e39f): the port, the oracle, the bank, the default and the tests passed; votes were missing and two sentences were wrong. The rows "audit" of the
  table "Stage D" say what was done. Only this file and, in
  `test_icon_macv2sp_smooth.py`, the tolerances of three tests (Y35, Y41) and one docstring (1.88 for 1.9) changed after that head.
- Stage E, second audit (on f834eeacfd): no defect in the port, the oracle, the bank or the default; two test checks could not fail. The rows "second audit" of the
  table "Stage D" say what was done; only this file and two tests of `test_icon_macv2sp_smooth.py` changed after that head.
- Next: the auditor's look at that difference; then the coordinator merges. OPEN FOR COORDINATOR: items 1-7 above.
