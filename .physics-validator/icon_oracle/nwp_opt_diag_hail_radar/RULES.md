# ICON hydrometeor, hail and radar diagnostics — ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_opt_diag_hail_radar`. Source: ICON release-2026.10-public, commit 7de853356c97db40d9f57105c58e72c3bf822cb0,
`src/atm_phy_nwp/mo_opt_nwp_diagnostics.f90` (6917 lines, 49 routines, sha256 39e5f10b...7efff99). This unit is fourteen of them:
column masses of water, the mean and largest hail size, the energy flux of hail, and the products ICON derives from the radar
reflectivity. All are output diagnostics: nothing feeds back on the model state.

Status: **stage A** (compiled oracle, banked fixtures, controls, coverage). No JAX code exists yet. `## HANDOFF` at the end is what the
next stage reads first.

## Scope: the routine table

`docs/icon_port/schemes/nwp_opt_diag_hail_radar.json`, 18 rows (vote A1). The other 32 routines of the Fortran file are rows of
`docs/icon_port/schemes/nwp_cape_parcel.json`, the finished unit of the same file; that file also lists the 17 routines below, as "not applicable" to that unit.

| routine (line) | what it computes | decision |
|---|---|---|
| `compute_field_twater` (1843) | column water: vapour plus all condensates, sum of rho q dz [kg/m2] | port |
| `calc_qsum` (`mo_nh_diagnose_pres_temp.f90:361`) | sum of the condensate masses, called by twater only here | port, inside twater |
| `compute_field_q_sedim` (1955) | rain + snow + graupel + hail [kg/kg] | port |
| `compute_field_tcond_max` (2234) | column condensate, whole column and colder than -10 degC, maximum with the stored value [kg/m2] | port |
| `compute_field_dbz3d_lin` (4088) | picks the fields for the one- or two-moment reflectivity by scheme and aerosol switch | port of the default arm; the arms of the external EMVORADO library (`HAVE_RADARFWO`, :4089-4091, :4103-4111, :4128-4136, :4321-4807) are not applicable |
| `compute_field_dbzcmax` (4815) | column maximum of the reflectivity | port |
| `compute_field_dbz850` (4879) | reflectivity at a given level index (850 hPa) | port |
| `compute_field_dbzlmx` (4949) | maximum of the reflectivity between two heights above ground | port |
| `compute_field_echotop` (5022) | lowest pressure where the reflectivity reaches a threshold, minimum with the stored value [Pa] | port |
| `compute_field_echotopinm` (5132) | the same as a height above sea level, maximum with the stored value [m] | port |
| `compute_hail_statistics` (5498) | maximum, mean, sample standard deviation of the five embryo diameters of hailcast | port of the statistics |
| `compute_field_dhail` (5478) | only calls hailcast | not applicable: hailcast is not converted (coordinator vote Y6: later); its five diameters are plain inputs |
| `compute_field_dmean_2mom` (6392) | mean-mass diameter of one species, two-moment scheme [m] | port |
| `compute_field_dmhail_2mom_surf` (6517) | the same for hail on the lowest level | port |
| `compute_field_demaxhail_2mom_surf` (6593) | largest hail diameter: a factor times the mean one where hail rate, energy flux and number pass thresholds [m] | port |
| `compute_field_kef_2mom_surf` (6700) | kinetic energy flux of hail on the lowest level, with or without wind | port |
| `maximize_field_2dr` (6807), `maximize_field_3d2dr` (6861) | a bare MAX of the stored and the new field | not applicable: output bookkeeping (coordinator note) |

RULE 4 search (packages, src/legoesm, scripts): `echo_?top|dbz_?c?max|composite_reflect|hail_?(size|diam|kinetic)|kinetic_energy_flux` finds nothing;
`def .*(column_integral|column_water|condensate|mean_mass|mean_diam|qsum|water_path)` finds no sum of rho q dz over height
(`diagnostics/column_integrals.py:column_water_vapor` integrates over pressure). Existing pieces stage B has to use instead of porting:

| ICON routine called here | repository symbol (`atmosphere/physics/microphysics/`) |
|---|---|
| `compute_field_dbz_1mom`, `compute_field_dbz_2mom` | `icon_radar_reflectivity.icon_compute_field_dbz_1mom`, `_2mom` and their constants functions |
| `init_2mom_scheme` | `_icon_2mom_tables.init_2mom_scheme(inwp_gscp, cfg)` |
| `particle_meanmass`, `particle_diameter` | `_icon_2mom._meanmass`, `_diameter` (private names: a public name is needed first, `tests/test_no_private_cross_imports.py`) |
| `get_diag_coeffs_2mom` | `_icon_2mom_setup_ext.setup_diag_coeffs(hail)` (the three energy flux coefficients) |
| `get_cloud_number` | `icon_graupel.icon_1mom_coefficients(...)["cloud_num"]` = 200e6 |

## The oracle

| file | role |
|---|---|
| `extract.py` | copies the fifteen routines (the fourteen and `compute_field_dhail`) and `calc_qsum` byte for byte into two generated modules; every line keeps its ICON line number; file sha256 pinned, one sha256 per span in `banked/extract_manifest.txt` |
| `stubs.f90` | the framework: patch, state, configuration, MPI, timers, reduced to what is read; the hailcast stub leaves its result as the caller set it |
| `oracle_wrapper.f90` | BIND(C) entries; points ICON's structures at the caller's buffers and forwards; no real arithmetic |
| `fixtures.py`, `run_oracle.py` | inputs; `fixtures`, `replay`, `mutant`, `abort`, `compare`, `coverage` |
| `mutants.txt` | 48 planted one-line changes of the extract |
| `scripts/cluster/icon_physics/build_run_opt_diag_hail_radar_oracle.sbatch` | builds and runs everything; `ORACLE_JOB_DONE` only if no gate failed |
| `banked/` | `fixtures/*.npz` with `meta.json` (the calls), and six listings and the manifest |

Compiled with gfortran 10.2.0, `-O0 -ffp-contract=off`, glibc 2.28. Everything with arithmetic is ICON's own file: `mo_opt_nwp_reflectivity`, the
one-moment chain up to `microphysics_1mom_schemes`, the two-moment chain up to `mo_2mom_mcrph_main`, `mo_loopindices`, the constants; `mo_exception`
and `mo_fortran_tools` from fortran-support f15d8eb5, `mo_math_constants` and `mo_lib_loopindices` from iconmath a66ba16b.

Run: `sbatch --export=ALL,WT=<job worktree>,EXPECT_SHA=<full sha>[,FIRST_BANK=1] scripts/cluster/icon_physics/build_run_opt_diag_hail_radar_oracle.sbatch`
(about 4 minutes). With `FIRST_BANK=1` it writes a new bank and does not enforce the committed one. Any edit of a harness file needs a new bank, because
the manifest holds the hashes of the harness.

**Two time levels.** ICON passes the dynamics state (rho, w) and the physics state (tracers) separately; the wrapper leaves the other member of each
unassociated, so a routine that read the wrong one would stop.

**First-call state.** The reflectivity routines keep coefficients in SAVE variables from the first call. Every coefficient set runs in its own
process, and the first call of every case, the reflectivity included, is repeated at the end of the process: bitwise equal in all nine.

## Fixtures

`banked/fixtures/<set>_<case>.npz`: inputs `in_<name>` (column, level from the model top[, tracer in ICON's order for scheme 7]) and results
`out_<call>__<output>`. `meta.json` holds per file the calls with every switch and argument, the ties, and the outputs that depend on a single-precision
literal (`sp`). 28 files, 126 calls, 152 output arrays, 1,000,376 bytes with the listings.
Seeds and ranges are in `fixtures.py`. Inputs in the bank are what counts: numpy's `exp` may differ between processors, so the job replays the banked inputs.

| set | scheme | coefficients |
|---|---|---|
| g1, g2, g3 | inwp_gscp 1, 2, 3 | mu_rain 0 (ICON default) |
| t4, t5, t6, t7, t8 | inwp_gscp 4 to 8 | ICON defaults; 7 has its own graupel and hail particles, the other four give the same bytes for the same input |
| t4x | inwp_gscp 4 | namelist values of nu, mu, rain mu-D, hail x_max, a_geo, b_geo, a_vel, b_vel (`fixtures.TUNED`) |

| case (sets) | columns x levels | content |
|---|---|---|
| `params` (all) | | what the library reports: droplet number, or the particle parameters and the three energy flux coefficients |
| `mass` (g1) | 36 x 24 | `twater`, `q_sedim`, `tcond_max` for every combination of condensates ICON can have (cloud ice and snow, graupel, two-moment, two-moment with liquid on graupel and hail), `kstart_moist` 1 and 4, `opt_slev` absent, 2, 4 and 9, each flag of `tcond_max` alone. ICON's NWP always has cloud ice and snow (`mo_advection_utils.f90:324-366`), yet the routines test for them; two combinations ICON does not have (neither of them, cloud ice without snow) make both tests visible. Masses 1e-10 to 1e-2, 25 % zero, 5 % slightly negative |
| `tcond_literal` (g1) | 12 x 6 | temperatures at the -10 degC threshold, its neighbour, and between the single- and double-precision value of 263.15 |
| `echo` (g1) | 40 x 24 | reflectivity profiles: none, everywhere, only the lowest or the top level, two layers, increasing and decreasing with height, echo top at the first searched level with weak, strong, zero and equal echo above it, 26 random storms; thresholds 10, 18 (ICON's default), 20, 35.5 dBZ together and 18 alone; stored values missing (-999) or present; `kstart_moist` 1 and 4 |
| `echo_ties` (g1) | 16 x 8 | echo exactly at each threshold and one double below; a level exactly at 1000 and 2000 m above ground and one double outside; a stored value just below and at 0; an echo exactly at the threshold on the top level |
| `hailstats` (g1) | 36 x 5 | random diameters with zeros, all zero, all equal, one non-zero, the largest in each of the five places |
| `hail` (t4, t4x, t7) | 36 x 24 | the mean diameter of all six species, the four surface hail routines, energy flux with and without wind; for the largest diameter ICON's factor and thresholds, all four changed together and each changed alone (every change shows in the result). Mean particle masses from x_min/30 to 30 x_max, 5 % zero and 3 % negative numbers; w = 0, -0, 3 m/s and no horizontal wind in one column each |
| `meanmass` (t4) | 12 x 8 | mean diameter of hail and rain for every sign and size of mass and number, numbers of -1.5e-20, -5e-21, 0 and 5e-21 around the zero of the denominator included |
| `hail_ties` (t4) | 12 x 5 | hail rate, energy flux and number density exactly at ICON's thresholds and one double below; one column where only the number per kg passes |
| `dbz3d` (all) | 12 x 24 | schemes 1-3 with `icpl_aero_gscp` 0, 1, 2, 3; schemes 4-8 with and without the rain mu-D relation; `kstart_moist` 3 and 1 |

**Layouts** (vote A7). Every call runs twice, with all columns in one block and spread over blocks 2 to 4 of 5, with NaN in all input cells outside the loop
range: bitwise equal, or nothing is written. Every computed cell must have lost the -999 it held before the call; a stored
value that is updated in place must change in at least one column, and in none if its flag of `tcond_max` is off. Cells outside the range hold 0, -HUGE or the caller's value after the call. For
`dbz3d_lin` the levels above `kstart_moist` are INTENT(OUT) cells that ICON never writes: the bank holds the -999 of the caller there, and the port is
compared on the computed levels only (vote A12).

**Ties** (vote A10). 15 pairs of neighbouring doubles; the fixture run fails unless the two results of a pair differ by more than 1e-6 relative.

## Controls

(job numbers and lines: "Evidence", below)

- `cov` (coverage build) and `chk` (run-time checks of bounds and pointers, local variables preset to signalling NaN, -99999, .TRUE.): bitwise equal to the oracle.
- `r8` (default reals in double precision): 70 of 152 arrays differ, exactly the declared set: every output that reads a single-precision value of the particle table,
  and the condensate colder than -10 degC of `tcond_literal`. Largest relative change: 1.2e-6, except in `tcond_literal`, where a layer is counted or not.
- `r8k` (the same, but the 104 plain literals of the particle table and 263.15 carry kind 4): bitwise equal to the oracle. So no other single-precision
  literal matters for what the fixtures exercise. The repository's `_icon_2mom_tables.PARTICLES` already holds the single-precision values.
- 48 planted changes (wrong level, wrong tracer, `>` for `>=`, MIN for MAX, missing density, ...): every one changes a banked output (a crash does not count).
- The comparison rejects `r8`; an empty coverage file is rejected.
- Eight `CALL finish` arms stop with ICON's message (`banked/abort_cases.txt`).
- By hand, not a reference: the mean hail diameter is a_geo x^b_geo to 7e-16, and the three energy flux coefficients agree to 2e-15 with
  0.5 a^3 M(3b+1), 1.5 a^2 M(2b+1), 1.5 a M(b+1) of the generalised gamma distribution, computed with Python's `math.gamma`.

**Evidence.** The arrays of the bank were written by job 11942811 (commit 327cda6ab4) and came out byte for byte the same in job 11943044, which wrote the
present manifest (commit 28697e03a2). Job 11943059 (commit 3379db5fd0; log
`/burg-archive/glab/users/pg2328/_icon2_build/nwp_opt_diag_hail_radar/logs/oracle-11943059.out`) rebuilt everything and enforced the committed bank:
`compare fixtures vs rep_oracle: 152/152 output arrays bitwise equal -> BITWISE`, the same line for `rep_cov`, `rep_chk` and `rep_r8k`;
`compare fixtures vs rep_r8: 82/152 output arrays bitwise equal; 70 arrays differ, all of them the declared single-precision set -> SP SET MATCHES`;
`mutants: 48 of 48 planted changes change an output`; `banked manifest: fixture, harness and oracle library hashes agree with this run`;
`banked text: 0 of 6 banked listings differ from this run`; `ORACLE_JOB_DONE`. The oracle library is byte-identical in all runs (sha256 a878ce28...).
The checks by hand, the equal results of schemes 4, 5, 6 and 8 and of the aerosol switches (H18), and the echo heights of H8 are in `look_11942855.log` of the log
directory (script `look.py` there, run on the committed bank).

## Translation rules for stage B

Read from gfortran's own expression trees (`-fdump-tree-original`, in the job's `tree/`), `banked/minmax_sites.txt` and `banked/libm_calls.txt`.

| id | Fortran pattern | guard | what the compiled code does |
|---|---|---|---|
| H1 | `Tzero_m_10K = 263.15` without `_wp` (:2260) | the only literal without `_wp` in these routines; every other one (0.66666, 0.2, 0.5, 10.0, 0.1, 1e8, 1e-8) is double | the threshold is `float(np.float32(263.15))` = 263.1499938964844 K, compared with `<=` |
| L1 | particle table, `mo_2mom_mcrph_main.f90:159-415`: 104 literals such as 0.1366 or 0.333333 without `_wp` | the two-moment routines read x_min, x_max, a_geo, b_geo, a_vel, b_vel, nu, mu | single-precision values converted to double; those written with a `d` exponent are double. `_icon_2mom_tables.PARTICLES` has them already: take them from there, write none by hand |
| H2 | sums over levels `tcond + rho*q*dz`, `twater + rho*q*dz` (:1937, :2341, :2365) | sequential loop | `x + (rho*q)*dz`, from the top level down; never `jnp.sum` |
| H3 | `SUM(tracer(jc,jk,jb,list))` | list order = tracer index order | starts at 0.0 and adds in list order; vapour is added last (:1925) |
| H4 | `q_cond` = qc + qr, then qi, qs, qg, qh; `q_sedim` = qr, then qs, qg, qh | presence is configuration, not state | that order; hail only with `l2moment`, graupel only with `lhave_graupel`. The liquid on graupel and hail is in twater only (its list holds every condensate mass, `mo_nonhydro_state.f90:878-924`) |
| H5 | `slev_moist = MAX(kstart_moist, slev)` | configuration | condensates count from `slev_moist` down, vapour from `slev` down |
| H6 | initial values | outputs outside the computed levels | `twater`, `q_sedim`, `dmean`, `demax`, `kef`, `dbz850`, `dbzlmx` start at 0; `dbzcmax` at -HUGE; `tcond_max`, `echotop` keep the stored value |
| H7 | `zthresh = 10**(0.1*dBZ)`, `zzthresh = (zthresh+eps)**0.66666` | configuration | libm `pow`, both; eps = 1e8 TINY = 2.2250738585072014e-300 |
| H8 | `zzdbz = EXP(0.66666*LOG(z+eps))` | state | libm `log`, product, libm `exp`; not the same rounding as H7. At an echo exactly at the threshold the two can disagree: at 18 and 35.5 dBZ the lower value rounds below the threshold and ICON takes the ELSE arm (the height of the level above, 4000 m in `echo_ties`), at 10 and 20 dBZ it interpolates (2500 m) |
| H9 | `zzdbzA - zzdbzB > eps .AND. zzdbzA >= zzthresh .AND. zzdbzB < zzthresh` | all three | the first test is implied by the other two; it never decides alone |
| H10 | interpolation: `zA + (zB-zA)/(zzdbzB-zzdbzA)*(zzthresh-zzdbzA)` | pressure: in LOG(p), then EXP | division first, then the product, then the sum |
| H11 | search `jk = MAX(kstart_moist,2) .. nlev`, first level with `z >= zthresh` | 1-based levels, top = 1 | the level above (`jk-1`) is the upper point; at the first searched level it was not tested itself: with an echo above the threshold there ICON returns that level |
| H12 | `IF (echotop_p < 0) new ELSE MIN(old, new)`; `MAX(old, new)` for heights | missing value -999 | the pressure form replaces any negative stored value; the height form relies on -999 being smaller |
| H13 | `z_agl_low <= zml .AND. zml <= z_agl_up`, `zml = z_mc - z_ifc(nlev+1)` | heights are fixed geometry | both bounds inclusive |
| H14 | `delta_v = 0.2*SQRT(u**2+v**2) - 0.2*MIN(w,0)` | w positive upwards, on half level nlev-4 (1-based); u, v on level nlev-2 | `x*x`; a downdraught raises the impact speed, an updraught does not lower it |
| H15 | energy flux: four terms, `delta_v**2` = `x*x`, `delta_v**3` = libgcc `__powidf2` = `x*(x*x)` | | `(c3*q)*e3 + ((dv*c2)*q)*e2 + (((dv*dv)*c1)*q)*e1 + ((dv**3)*0.5)*q` with `e = EXP(p*LOG(x))`, added left to right |
| H16 | `MAX`/`MIN` of two reals: 11 sites | finite inputs | the operand order shows only for signed zeros and NaN |
| H17 | `SQRT(SUM((d-mean)**2)/4)`, mean = sum/5 | five embryos | sums start at 0, embryo 1 first |
| H18 | `icpl_aero_gscp == 1, 2, 3` for schemes 1 and 3, only `1, 2` for scheme 2 | configuration | otherwise the constant droplet number 200e6; scheme 2 with the switch at 3 ignores the aerosol, the other two do not (`dbz3d`: `icpl3` equals `icpl0` in g2 and `icpl1` in g1 and g3) |
| H19 | `particle_meanmass`: `MIN(MAX(q/(n+1e-20), x_min), x_max)` | no `MAX(q,0)`, `MAX(n,0)` here, unlike the reflectivity | the sign of the quotient decides: negative or zero gives x_min. Mass and number both negative give a positive quotient, unless the number lies between -1e-20 and 0, where the denominator is still positive (`meanmass`) |

ICON's own oddities, kept as they are: the energy flux multiplies by the mass of hail per kg of air and not per m3 (:6776-6781), so it lacks the factor rho that its
unit W/m2 needs, while the number test of the largest hail diameter does use rho (:6656); the abort message of `compute_field_dmhail_2mom_surf` names the wrong routine;
for scheme 8 ICON never sets `l2moment` (`mo_atm_phy_nwp_config.f90:361-373`); the caller of `compute_field_q_sedim` passes the state of the dynamics time level (`prog(nnow)`,
`mo_pp_tasks.f90:1261, 1354`), the caller of `compute_field_twater` the tracers of the physics time level (`prog(nnow_rcf)`, :1262, :1349). The kernels take one set of tracers, so
which time level they get is a matter of the later wiring.

## Switches on traced state, for stage C

`T <= 263.15` of the condensate above -10 degC; the search for the first level with `z >= zthresh`, the three tests of the interpolation and the ELSE arm (H8, H11 make the
echo top jump by a layer); `echotop_p < 0`; every MAX / MIN with a stored value or over levels (`tcond_max` twice, `dbzcmax`, `dbzlmx`, `echotop`, `echotopinm`, hail maximum);
the three thresholds of the largest hail diameter; `MIN(w,0)`; both limits of the mean mass (repository switch class `limiter`); `SQRT` at zero spread and at zero wind (infinite slope).
Not on traced state: the presence of a species, scheme and aerosol switches, `kstart_moist`, the level of 850 hPa (an input index), the height test H13 (fixed geometry).

## UNCOVERED

- `banked/coverage.txt`: every compiled line of the sixteen routines runs; the job fails otherwise. 33 branches on 19 lines are not taken. All are generated by the compiler: the
  tests of array strides and of the optional `lacc` in the argument prologue of a routine, and the clean-up of the character strings of two abort messages. The job fails if any
  other branch is not taken.
- Not compiled: the EMVORADO arms (`HAVE_RADARFWO`) and OpenACC (`_OPENACC`, `lacc = .TRUE.`).
- Not in the fixtures: NaN or infinite inputs; a particle number of exactly -1e-20 per kg, which makes the denominator of the mean mass zero (vote A11); more than four echo thresholds
  (ICON allows ten; same loop).

## Votes

Vote A, 2026-12-24, before any code (prompt and answers in the log directory, `voteA_*`). Claude proposed (A) everywhere.

| # | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| A1 | 18 JSON rows here, the other 32 stay in `nwp_cape_parcel.json` | A | A | A | A |
| A2 | verbatim spans on their ICON line numbers | A | A | A | A |
| A3 | own reduced stubs, real files for everything else | A | A | A | A |
| A4 | hailcast stub leaves the diameters as passed in | A | A | A | A |
| A5 | nine coefficient sets, one process each | A | A | A | A (codex: repeat the first call last; done) |
| A6 | builds oracle, cov, chk, r8, r8k | A | A | A | A |
| A7 | bank columns; run one block and 3 of 5 blocks | A | A | A | A |
| A8 | all abort arms in child processes | A | A | A | A |
| A9 | fixtures as proposed | A | A | B: also `opt_slev` below, at and above `kstart_moist`, all flags of `tcond_max`, both wind settings, all six species, varying `k850` | A, with codex's additions |
| A10 | ties as pairs one double apart that must differ | A | A | A | A |
| A11 | NaN, Inf and n = -1e-20 are UNCOVERED | A | A | A | A |
| A12 | cells ICON never writes: bank -999, compare computed levels | A | A | B: mask and pad after the call | A |
| A13 | names | A | A | A | A |
| A14 | what is missing | planted changes | both wind settings; several thresholds in one call; every line covered | first-hit echoes at `kstart_moist` 4 with independent level 3; planted changes of index, tracer and comparison | all done |

Vote B, 2026-12-24, on details settled while the harness was written, asked together with review round 1.

| # | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| B1 | a tie pair decides if the two results differ by more than 1e-6 relative (to the larger one) | agree | agree | agree | agree |
| B2 | 48 planted one-line changes are a gate of the oracle job | agree | agree | agree, only with a demonstrated output difference | agree, with codex's condition |
| B3 | ties are a gate of the fixture run; in a replay the comparison of the outputs decides | agree | agree | agree | agree |
| B4 | bank cloud ice without snow, labelled as not an ICON combination | agree | agree | agree | agree |
| B5 | the r8k control marks all 104 plain literals of the particle table | agree | agree | agree | agree |

UNASKED: none. The numbers in `fixtures.py` that vote A9 did not name one by one (seeds, the layer bounds 500-2500 m and 5-30 km beside ICON's 1000-2000 m, the heights of `echo_ties`,
the namelist values of `t4x`) were in front of both reviewers in round 1; neither asked for a change.

## Review record of stage A

Round 1, commit 8517f49afa (answers: `reviewA1_codex.out`, `reviewA1_glm.answer.txt` in the log directory). Both answered FIX.

| finding | settled |
|---|---|
| codex 1: ICON calls `compute_field_q_sedim` with the dynamics time level, the wrapper passes the tracers' one | true, a property of ICON's caller; the kernel takes one tracer array. Recorded under "ICON's own oddities" |
| codex 2: a crashed planted change counted as detected | fixed: only a difference in a written output counts; all 48 had shown one already |
| codex 3: an unwritten cell keeps a finite -999 and passes | fixed: every computed cell is checked |
| codex 4: reflectivity always from level 3 | fixed: one more call per set from level 1 |
| codex 5: the four parameters of the largest diameter changed only together | fixed: each alone, and each must change the result |
| codex 6: the repeated first call was not a reflectivity call | fixed: the first call of every case is repeated |
| codex 7: H19 wrong for two negative arguments and for numbers between -1e-20 and 0 | fixed, new case `meanmass` |
| codex 8: the combination without cloud ice and snow does not exist in ICON's NWP either | fixed: renamed `warm_only` and labelled |
| codex 9: 33 branches on 19 lines, not 19 branches; a coverage gap did not fail the job | fixed |
| codex 10: line numbers of the EMVORADO arms | fixed |
| GLM 1: ICON's loop is a rectangle si..ei in every block, so the split layout banks unwritten cells | refuted: `get_indices_c` (iconmath `mo_lib_loopindices.F90:46-56`) gives si..nproma in the first block, 1..nproma in the middle ones, 1..ei in the last. The bank holds the one-block result, and the split run equals it bit for bit |
| GLM 2: no proof that an updated-in-place output was written | fixed: it must change in at least one column, or in none if its flag is off |
| GLM 3: H1 reads as if no other single-precision literal existed | fixed: H1 reworded, rule L1 added |
| GLM 4: does `same` compare bytes? | it does (`tobytes`); the function was cut off in the text GLM got |
| GLM 5: `nlev` is 5 for the hail statistics | true and harmless: that routine reads no level field |
| GLM 6: `kstart_moist` 3 is not explained | any level is an ordinary setting of ICON (it follows from the height `htop_moist_proc`) |

Round 2, commit bee9e03534 (`reviewA2_codex.out`, `reviewA2_glm.answer.txt`). GLM SHIP, codex FIX for one sentence of this file; nothing in the oracle or the bank.

| finding | settled |
|---|---|
| codex 1: H19 said that two negative arguments give the diameter of the two positive ones; `meanmass` shows otherwise for a number between -1e-20 and 0 | fixed: H19 reworded |
| codex 2: `slev` 0 in `meta.json` means "absent", not a level | fixed in HANDOFF |
| GLM 1: the text at the head of `run_oracle.py` did not name one of the branches the coverage gate lets pass | fixed; the bank was written again because its manifest holds the hash of the script |

Round 3, commit b75b632354 (texts only; `reviewA3_codex.out`, codex job 11943075; `reviewA3_glm.answer.txt`): codex SHIP, GLM SHIP. One remark of GLM stays open as a
remark: H19 does not name the number -1e-20 itself, where the denominator is +0; that value is listed under UNCOVERED.

## HANDOFF

Stage A is complete. Next: stage B, the hard-form JAX port.

- Branch `feat/icon2-nwp_opt_diag_hail_radar`, pushed. Edit tree `/burg-archive/glab/users/pg2328/_icon2_nwp_opt_diag_hail_radar_edit`, job tree `..._job`, oracle
  output `/burg-archive/glab/users/pg2328/_icon2_build/nwp_opt_diag_hail_radar/out/oracle_<job>/`, logs, prompts and answers
  `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_opt_diag_hail_radar/` (`jobs.txt` lists every job; `submit_oracle.sh [FIRST_BANK=1]` moves the job tree to the
  pushed head and submits the oracle job).
- Proof: "Evidence" above. No JAX code, no change to any existing file.
- For stage B: rules L1 and H1 to H19; the repository symbols to reuse are in the second table of "Scope". gfortran's expression trees are in `out/oracle_11943059/tree/`.
  `exp`, `log`, `pow` and `sqrt` are the only library functions (`banked/libm_calls.txt`): the glibc hooks and XLA flags of the other ICON ports apply.
  Needs a vote: the module's place and name (candidate: `microphysics/icon_hail_radar_diagnostics.py`), public names for `_icon_2mom._meanmass` and `_diameter`, whether
  `kstart_moist` stays an argument, and what the reflectivity dispatcher returns above it (ICON leaves those cells undefined).
- Bank conventions: columns first, level 0 = model top, level numbers in `meta.json` (`kmoist`, `slev`) and `in_k850` are ICON's 1-based ones, `slev` 0 = the optional argument is absent, missing echo top = -999.

OPEN FOR COORDINATOR
1. The hail energy flux of ICON lacks the factor rho (see "ICON's own oddities"). The hard form keeps ICON's formula; whether a corrected default is wanted is not decided here.
2. hailcast (`mo_diag_hailcast`) stays unported (vote Y6), so `compute_hail_statistics` has no source for its five diameters in this repository yet.
