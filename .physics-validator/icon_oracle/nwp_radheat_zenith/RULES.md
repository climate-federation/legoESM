# ICON NWP radheat + solar zenith angle (mo_radiation.f90) — ForTress rules (CLAUDE.md RULE 6)

State: STAGE A DONE (compiled oracle, banked fixtures, controls, coverage; codex and GLM both SHIP on
1b38c11a8b). No JAX code exists yet.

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
| 106 | `pre_radiation_nwp_steps` | to port — cos(zenith) over the radiation interval (izenith 0-6), solar constant |
| 461 | `pre_radiation_nwp` | to port — cos(zenith) at the heating step, slope cosine, horizon shading mask |
| 777 | `radiation_nwp` | not applicable — legacy RRTM driver (scope vote V2i: RRTMG never) |
| 1078 | `gas_profile` | not applicable — gas profiles of that driver only |
| 1170 | `rrtm_interface` | not applicable — cloud optics, aerosol and the lrtm / srtm calls |
| 1726 | `radheat` | to port — every-step SW/LW fluxes and constant-volume heating rates |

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

Stage A established the O rows; the T rows are read off the source and the object file and still have to be
confirmed bitwise by stage B (a mismatch revises the rule).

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
9. `MERGE` ties other than tqv = 15: a horizon angle exactly equal to the solar elevation (:715).
10. gcov reports further never-taken branches that are compiler-generated (allocation failure, array
    descriptors of optional arguments, routine exit); they are listed in `banked/coverage.txt`.

## Hazards of the source (recorded, not repaired)

- H1 `opt_nh_corr` absent or `.FALSE.`: `zflxlw` is never assigned (the copy at :1989-1991 is commented out), so
  `pdtdtradlw`, `pflxsfclw`, `pflxtoalw` are uninitialised memory. Both ICON call sites pass `.TRUE.`. The two
  fixtures of this path bank only what ICON defines (shortwave heating, net shortwave fluxes, `swflxall`).
- H2 `pre_radiation_nwp_steps` assigns the SAVE variable `zsct_save` only when `zsct` is present; a call without
  `zsct` followed by a call with `zsct` on the same day returns a never-assigned value. ICON's only call site
  always passes `zsct`. Not built (vote D15).
- H3 `islope_rad = 2` ("option was removed", mo_radiation_config.f90:61, not rejected by the namelist): 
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

## Choices made in stage A

Every decision above is VOTED (table); the details chosen while building the harness (input ranges, file
layout, census, library build flags and locations) were put to the vote at the end (U1-U5, all 3:0 for keeping
them). UNASKED: none.
Not decisions (dictated by ICON or by the brief): compiler and flags, ICON pin, library pins = ICON's own
submodule pins, file locations following the existing oracles.

## OPEN FOR COORDINATOR (big picture, not voted)

1. Zenith routines vs the repo's single shared orbit. `driver/orbit.py` states that every solar-geometry
   consumer reads one orbit (`radiation/solar.py`, Berger 1978 / Kepler). ICON's routines use a Fourier series
   in the day of year (declination, equation of time, Earth-Sun distance) and are not that formulation.
   Either they become ICON-exact standalone kernels (a second solar geometry in the repository), or they are
   marked "not ported - replaced by repo solar geometry" and stage B measures the difference against the banked
   fixtures. The oracle serves both.
2. radheat's per-tile outputs (`pflxsfcsw_t`, `pflxsfclw_t`). They are computed inside the atmospheric routine
   from tile albedo, tile surface temperature and tile index lists. The user decision "no land model, only the
   atmosphere" excludes surface-model code; whether these two outputs are ported (tile fields as plain inputs)
   or left out ("surface comes from repo code") is not mine to decide. Fixtures cover them either way.
3. The three RRTM driver routines are marked not applicable on the strength of scope vote V2i (RRTMG: never);
   please confirm that reading.
4. radheat consumes transmissivities normalised by the insolation (`trsolall` etc.); the routines that produce
   them belong to other schemes (`nwp_ecrad_interface_kernels`; `radiation_nwp` :1051-1061 for RRTM). Nothing
   in this scheme produces radheat's inputs from a repo radiation solver.
5. The glue between the zenith routine and radheat at the call site (clipping `cosmu0` at zero and
   `flxdwswtoa = cosmu0 * zsct`, mo_nh_interface_nwp.f90:1839-1843) is in the interface file, not in this scheme.

## HANDOFF

- Branch `feat/icon2-nwp_radheat_zenith`. Stage A commits: daf74c3e37 (harness), 6f2756bbf0 (routine table),
  b400a21576 (first bank, RULES.md), a12655336b (review round 1 fixes), b338db1eab (re-bank), then commits
  that only edit this file (job ids, review record): `git diff --stat b338db1eab HEAD` shows RULES.md alone.
  Reviews: codex and GLM SHIP on 1b38c11a8b (round 4).
- Done, with proof (logs in `icon_port_jobs/scope2/nwp_radheat_zenith/`):
  - fixtures written and controls: job 11922698 at a12655336b — `RESULT fixtures 32 cases written` (four builds),
    `RESULT compare BITWISE: 1792 arrays of 32 cases equal, 0 unexpected` (coverage build), `RESULT compare-r8
    BITWISE: 1789 arrays of 32 cases equal, 0 unexpected; 3 expected-different arrays differ`, `RESULT compare
    BITWISE: 1792 arrays ...` (literal control vs r8), `COVERAGE ... 440 of 442 executable lines executed`,
    `ORACLE_JOB_DONE`;
  - the committed bank reproduced from the committed tree: job 11922720 at b338db1eab — fourth comparison
    (fresh vs `banked/`) `RESULT compare BITWISE: 1792 arrays of 32 cases equal, 0 unexpected`, `ORACLE_JOB_DONE`;
  - the missing-bank gate fails closed: job 11922744 at a12655336b (a pushed commit without banked files, run
    without `NO_BANK=1`): `GATE FAILED: no banked fixtures ...`, `ORACLE_JOB_FAILED`.
- Next (stage B, hard port): decide the module location after a RULE 4 search (`physics/radiation/` is where the
  IFS counterpart lives); port `radheat` first (rules T1-T10), then the zenith kernels if the coordinator keeps
  them (rules T11-T16, explicit SAVE carry O4). Read the operand order of every `MAX`/`MIN` (T6) from
  `<job out>/radheat_zenith_x.objdump` (written by every run of the sbatch file under
  `/burg-archive/glab/users/pg2328/_icon2_build/nwp_radheat_zenith/out/<job>/`; not banked). Add glibc hooks for
  `sin`/`cos`/`asin`/`atan2` to the compare script or measure XLA against them (T14). What to compare: radheat —
  only the columns `set_jcs-1 .. set_jce-1` (they differ from the whole block in `rh_subrange`; outside them
  the four net-flux fields and the tile fields hold their zero prefill, everything else NaN); inside them skip
  NaN (outputs not written in that configuration) and use `wrt_tiles` for the two tile fields. Zenith —
  `out_zsmu0`, `out_cosmu0_slp`, `out_shading_mask` where their `wrt_*` mask is true; `out_zsct` for the calls
  with `set_with_zsct` true (it is NaN, not passed, for the others).
  `rh_no_nh_corr_*` bank no longwave output (H1). Intermediate quantities of radheat (`trsolclr`,
  `dflxsw_o_dalb`, `dlwflxall_o_dtg`) are locals and are not banked: localise a mismatch with the simple outputs
  first (`swflxall`, the `swflx_*`, `lwflx_up_sfc`, then heating, then tiles). A one-site mutant must make the
  comparison fail. Stage B may need one more fixture for UNCOVERED item 8 (a column on the terminator); that is
  a fixture-design vote.
- Open votes: none. OPEN FOR COORDINATOR: the five items above.
- Rerun: `sbatch -o <log> --export=ALL,EXPECT_SHA=$(git -C <job tree> rev-parse HEAD)
  <job tree>/scripts/cluster/icon_physics/build_run_radheat_zenith_oracle.sbatch` (about 2 minutes; it compares
  the fresh oracle output with `banked/` and fails if any array moved or the bank is missing).
