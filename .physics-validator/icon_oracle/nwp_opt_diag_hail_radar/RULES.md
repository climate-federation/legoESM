# ICON hydrometeor, hail and radar diagnostics — ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_opt_diag_hail_radar`. Source: ICON release-2026.10-public, commit 7de853356c97db40d9f57105c58e72c3bf822cb0,
`src/atm_phy_nwp/mo_opt_nwp_diagnostics.f90` (6917 lines, 49 routines, sha256 39e5f10b...7efff99). This unit is fourteen of them:
column masses of water, the mean and largest hail size, the energy flux of hail, and the products ICON derives from the radar
reflectivity. All are output diagnostics: nothing feeds back on the model state.

Status: stage A (compiled oracle, banked fixtures, controls, coverage), stage B (hard-form JAX port, bitwise on the bank), stage C (smooth
differentiable default, tests per switch, contract, parameter spec, records) and stage D (review by codex and GLM, pull request) are done. `## HANDOFF` at the end is what the next stage reads first.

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
`compute_field_dbz3d_lin` passes the droplet numbers `cloud_num` and `acdnc`, which ICON holds per m3 (`mo_nwp_phy_types.f90:92-94`), as if they were per kg (the comment at :4159 says so for the
near-surface one), so the mean droplet mass and the reflectivity of the cloud water lack a factor rho;
for scheme 8 ICON never sets `l2moment` (`mo_atm_phy_nwp_config.f90:361-373`); the caller of `compute_field_q_sedim` passes the state of the dynamics time level (`prog(nnow)`,
`mo_pp_tasks.f90:1261, 1354`), the caller of `compute_field_twater` the tracers of the physics time level (`prog(nnow_rcf)`, :1262, :1349). The kernels take one set of tracers, so
which time level they get is a matter of the later wiring.

## The port (stage B)

`packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_hail_radar_diagnostics.py`, ICON's arithmetic and evaluation order; every IF on the state is a `where`.

| ICON routine | port |
|---|---|
| `compute_field_twater`, `calc_qsum` | `icon_compute_field_twater(rho, dz, qv, condensates, kstart, kstart_moist)` |
| `compute_field_q_sedim` | `icon_compute_field_q_sedim(qr, qs, qg, qh, kstart_moist)` |
| `compute_field_tcond_max` | `icon_compute_field_tcond_max(rho, dz, temp, qc, qr, qi, qs, qg, qh, tcond_max, tcond10_max, kstart_moist)` -> both maxima |
| `compute_field_dbz3d_lin` | `icon_dbz3d_lin_constants(inwp_gscp, setup)`, `icon_compute_field_dbz3d_lin(c, inwp_gscp, t, rho, ...)` |
| `compute_field_dbzcmax`, `_dbz850`, `_dbzlmx` | `icon_compute_field_dbzcmax`, `icon_compute_field_dbz850`, `icon_compute_field_dbzlmx` |
| `compute_field_echotop`, `_echotopinm` | `icon_compute_field_echotop`, `icon_compute_field_echotopinm` (one shared search and interpolation) |
| `compute_hail_statistics` | `icon_compute_hail_statistics(dhail)` -> maximum, mean, standard deviation |
| `compute_field_dmean_2mom`, `_dmhail_2mom_surf` | `icon_compute_field_dmean_2mom(particle, q, n, kstart_moist)`, `icon_compute_field_dmhail_2mom_surf(hail, q_hail, n_hail)` |
| `compute_field_demaxhail_2mom_surf`, `_kef_2mom_surf` | `icon_compute_field_demaxhail_2mom_surf`, `icon_compute_field_kef_2mom_surf`, settings in `IconHailRadarConfig` |

Conventions: arrays `[..., nlev]`, level 0 = model top; level numbers are ICON's minus one and static, except `k850`, an array; a condensate the run does not have is `None`; a stored
maximum of `tcond_max` that is `None` is not computed. ICON's default settings of the largest hail diameter and of the wind switch are the defaults of
`IconHailRadarConfig` (`mo_nwp_tuning_nml.f90:623-627`); `tune_v_h`, `tune_v_v` are PARAMETERs in ICON and module constants here.

RULE 4 search for the port (besides the one under Scope). `git grep -nE "def \w*(level_sum|seq\w*_sum|column_sum|ordered_sum|running_sum|column_integral)\w*" -- packages src` finds only
private helpers of single schemes (`myj_wrf._seq_sum`, `mynnedmf_wrf._seq_sum`, `dca._row_seq_sums`, `ozone_icon_nwp._running_sum`, `icon_cloud_diag_fsd._column_sum`) and `ascending_level_sum` of the ocean
package, which the atmosphere cannot import: the top-down sum is one `lax.scan` line here. Reused: `icon_radar_reflectivity` (both kernels and their constants), `icon_1mom_coefficients` (droplet number),
`setup_diag_coeffs` (flux coefficients), `_icon_2mom._meanmass` and `_diameter`, `icon_switches.fmax_gf10, fmin_gf10, Switches`; in the harness the glibc hooks, the two-moment
coefficients and the byte comparison of `nwp_radar_reflectivity/port/compare_port.py`.

Changes to existing files: `_icon_2mom_setup_ext.py` has two new public functions, `particle_meanmass(p, q, n, sw)` and `particle_diameter(p, x)`, beside its `particle_mass`; they call the two
private ones of `_icon_2mom.py` (vote C5), and `particle_meanmass` holds the smooth form of the mean mass (vote E7). `param_collector.SPEC_MODULES` has one more line, directly after `icon_effective_radius`; it
adds no trainable parameter. Besides these, `_icon_2mom_setup_ext.py` has two import lines (one new, `stable_div`; `if_` added to the other) and the constant `_MEANMASS_EPS` (ICON's 1e-20), all for
`particle_meanmass`; nothing else in an existing file is changed.

`port/compare_port.py FIXTURE_DIR` computes every banked output with the port, eager and under jit, and compares the bytes; the reflectivity on the levels ICON computes, and it must be 0 above them.
The 15 arrays of the `params` files are host arithmetic, the same code in both runs. The reflectivity runs with the sibling's hard limit, passed explicitly: the sibling's own default is smooth.
`--sweep` plants 54 one-span changes, one at a time; `--mutant LABEL` runs the full comparison with one of them; `--native` runs the module as shipped, with XLA's own `exp` and `log`.

### Audit record of the rules

"Mutant" = a site of `--sweep`. Every rule also rests on the bitwise comparison of all calls.

| rule | ICON source | evidence beyond the comparison (mutants) | known failure condition |
|---|---|---|---|
| H1 single-precision 263.15 | :2260 | `tcond_literal`, `tcond_strict` | an ICON built with `-fdefault-real-8` |
| L1 particle table | `mo_2mom_mcrph_main.f90:159-415` | the `params` files: all 48 table values and the three flux coefficients of six sets, bitwise | as H1 |
| H2 sums from the top down, `(rho q) dz` | :1937, :2342, :2365 | `sum_upwards`, `twater_product` | XLA flags that allow fused multiply-add |
| H3 condensates in tracer order, vapour last | `mo_nh_diagnose_pres_temp.f90:403`, :1925 | `twater_list_order` | the caller must give them in tracer order |
| H4 order of `q_cond` and `q_sedim` | :2289-2325, :1993-2019 | `tcond_order`, `q_sedim_order` | - |
| H5 start levels | :1893 and every loop over `jk` | `twater_start`, `q_sedim_start`, `tcond_start`, `dbz3d_start`, `dbzcmax_start`, `dbzlmx_start`, `echo_start`, `dmean_start` | a `kstart_moist` outside `0 .. nlev-1` is not checked: from `nlev` on the echo tops stop with an error of JAX, where ICON returns the stored values |
| H6 initial values | `init` calls | 0 above `kstart_moist` is compared for `q_sedim` and `dmean`; the start value -HUGE of `dbzcmax` is never the result in the bank | - |
| H7, H8 `pow` for the threshold, `exp(log)` for the echo | :5061-5062, :5098-5099 | `echo_rate_pow`, `echo_threshold_exp`, `echo_exponent` | another libm: at an echo exactly at the threshold the other arm |
| H9 three tests | :5100 | `echo_low_test`, `echo_high_test`; the first test is implied by the other two (read) | - |
| H10 association, logarithm of the pressure | :5104, :5212 | `echo_quotient`, `echotop_linear` | - |
| H11 search from the second level | :5081 | `echo_start`, `echo_strict`, `echo_else` | - |
| H12 stored values | :5108-5111, :5216 | `echotop_missing`, `echotop_stored`, `echotopinm_stored` | - |
| H13 bounds inclusive | :4998-4999 | `dbzlmx_low`, `dbzlmx_up`, `dbzlmx_ground` | - |
| H14 impact speed | :6773-6774 | `kef_wind_level`, `kef_w_level`, `kef_downdraught`, `kef_updraught`; the closed-form test integrates 1/2 x (v+A)^3 N(x) | - |
| H15 four terms | :6776-6779 | `kef_exponent`, `kef_square`, `kef_cube`. `x*(x*x)` and `(x*x)*x` are the same number, so `__powidf2` needs no care | - |
| H16 operand order of MAX and MIN | 11 sites | read: `fmax_gf10`, `fmin_gf10` with the operands of the object code where two values are compared; `jnp.max` over levels and embryos (vote C13) | NaN inputs: `jnp.max` hands a NaN on, ICON's running MAX can drop it; the sign of a zero |
| H17 sample deviation | :5537-5543 | `hail_mean`, `hail_sample` | XLA's default passes turn `x/5` into `x*(1/5)`: a deviation of one rounding error between equal diameters |
| H18 aerosol switches | :4158, :4197 | `aerosol_scheme_1`, `_2`, `_3`, `aerosol_3d`; `liquid_scheme` for the liquid on graupel and hail | - |
| H19 mean mass | `mo_2mom_mcrph_setup.f90:105-115`, `particle_meanmass` | `mass_min`, `mass_max`, case `meanmass` | a number of exactly -1e-20: division by zero |
| largest hail diameter | :6656-6658 | `demax_rate`, `demax_number`, `demax_kef`, `demax_density`, `dmhail_level` | - |

ICON's `CALL finish` arms: an unknown `inwp_gscp` and a call of `tcond_max` without a wanted maximum raise `ValueError`. The one-moment guards, the unknown species name and the tracer number have no
counterpart, because the port takes particles and arrays instead of names and numbers (votes C6, C7). Not in ICON: `ValueError` for a droplet number or liquid water that ICON would have passed and the caller did
not (vote C9), and for a number of stored echo tops that differs from the number of thresholds (vote D3).

### Evidence (stage B)

Commit baa94c1ae3; the logs are in the log directory, `<name>_<job>.log`. "Bitwise" always means: x64, glibc's `exp`, `log` and `tanh` in place of XLA's, and
`XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`.

- `cmp`, job 11943701: `RESULT port-vs-oracle (hard form, mutant=''): 28 files, 126 calls, arrays bitwise: eager 152/152, jit 152/152 -> ALL BITWISE`. The first run of the port (job 11943262, commit d60b2a683b) was already bitwise.
- `sweep`, job 11943703: `mutant control, unchanged source, eager: BITWISE` and `mutants: 54/54 caught; not caught: none`.
- `native`, job 11943702, the module as shipped with default XLA flags: `35636 numbers and 12 ties`, largest relative difference 1.4e-14 for the reflectivity, at most 4e-16 for every other output,
  `-> WITHIN 1e-12`. The spread of the hail embryos is measured against the largest embryo (vote D1), because for five embryos of 7.3 ICON has 0 and the port under jit 9.9e-16 (probe of the second audit, job 11948209; first seen in job 11943263);
  apart from the 12 ties the largest difference of a number that is not 0 in ICON, relative to the number itself, is 1.41e-14 for the reflectivity and 3.56e-16 for the rest (same probe). In the ties ICON's choice between the two arms can turn over, which moves the echo top by one layer (2500 or 4000 m in `echo_ties`).
- `test`, job 11943704: `16 passed`; the same with numpy's AVX-512 loops off, job 11943705: `INDICATOR ... = 0.350248`, `16 passed`. The final code commit adds one shape assertion to one test: commit 1cd16a45f7, job 11943747, `16 passed`.
- `neighbours`, job 11943706: the tests of the touched `_icon_2mom_setup_ext.py`, of the reflectivity port, and the checks for private imports and inline coefficients, `510 passed`.
- Other rule checks, job 11943292 on commit c4c9fbb8c7: `3 failed, 15587 passed`. The three failures: the contract and the
  parameter spec of the new module, both delivered in stage C, and `test_no_canonical_formula_reimpl[exner_potential_temperature]`, from the branch's old base.

## The smooth default (stage C)

`IconHailRadarConfig()` is the smooth form, `IconHailRadarConfig(**ICON_HAIL_RADAR_HARD_LIMIT)` (four widths, all 0) is ICON. Both run the same code: a test is a bool in the hard form
and a weight 0 to 1 in the smooth one (`icon_switches.Switches`, `if_`, `and_`, `not_`). A weight is a C1 cubic step, exactly 1 on ICON's side of a threshold, the tie included, and exactly 0 beyond the band,
which lies on the other side (vote E2). "First level that reaches the threshold" becomes `g_k prod_{j<k}(1 - g_j)`, as in `icon_cape_parcel`; a field "at that level" is the weighted mean.
Outside the bands the default is the number of the hard form; `smooth_gaps.py` writes every number that differs. One of them is a rounding error, 3.6e-12 Pa in `echo_ties` column 14: with an echo exactly at 18 dBZ on the top level the hard form
returns exp(log(p)) and the default p (vote I4).

"Bank" = largest gap in the 93 banked calls of the other routines than the reflectivity (111 numbers differ); "band" = the gap at 0.25, 0.5 and 0.9 of the band (two-sided bands: -0.6, 0, 0.6), largest of the three.

| switch (ICON line, rule) | ICON | default form | width field, band | largest recorded gap | what breaks inside the band |
|---|---|---|---|---|---|
| echo at a level (:5084, H11) | first level with Z >= threshold | weight of every level; one not quite at the threshold gives its own pressure or height; mean over the partly chosen levels | `comparison_rel_width` 0.01 (Z + threshold), below the threshold | bank: 204 hPa, 1.9 km (`echo_ties`, one double below), 18 Pa and 2.3 m (`echo`, next to the storm); band: 193 hPa, 2.9 km between two echoes | the echo top lies between two echoes |
| no level at the threshold (:5093, :5201) | the stored value stays | stored + W (extremum - stored), W = total weight; a missing stored value is not mixed (below) | same | bank: 161 m (`echo`); band: 337 hPa, 4.6 km (a stored value lower down) | - |
| interpolation, lower level (:5100-5104, H9, H10) | Z^0.66666 of the level | C1 maximum of it and the threshold's | same, in Z^0.66666, above the threshold | band: 17 Pa, 2.2 m | - |
| ELSE arm (:5106, H9, H11): the level above reaches the threshold too, only possible at the first level searched | that level | weight of the level above | same as the first row | band: 17 Pa, 2.7 m | - |
| Z^0.66666 at Z = 0 (:5098-5099, H8) | infinite slope | C1 bridge `b^p t^2 (3 - p + (p-2) t)`, t = Z/b, p = 0.66666 | 0.01 of the threshold = b | bank: 3.6 Pa, 2.5 m (`echo`); band: 28 Pa, 4.4 m | - |
| MAX and MIN with a stored value (:2349, :2373, :5108-5111, :5216, H12) | larger, smaller | stored + step (new - stored) | `limiter_rel_width` 0.01 (abs(stored) + abs(new)), where new exceeds stored | band: 0.010 of 2 kg/m2, 235 Pa, 32 m | short of the extremum by at most 0.53 %, for any number of calls (`test_stored_maximum_call_after_call`) |
| maximum over levels (:4861, :5003) and embryos (:5534) | MAX | the same operation level by level | same | bank: 0.045 of 9.45 mm6/m3; band: 5.0 of 1010 mm6/m3, 0.5 % of the largest embryo | same |
| limits of the mean mass (H19) | MIN(MAX(q/(n + 1e-20), x_min), x_max) | C1 on both sides of each limit | same, of the two masses | bank: 2.1e-5 m (`snow`); band: 0.08 % of the diameter, 0.13 % of the energy flux | - |
| sign of n + 1e-20 (H19) | x_max on one side, x_min on the other | ICON's value for n >= 0; for n < 0 a step to it | same, of abs(q)/x_max, n + 1e-20 < 0 | bank: 2.3 cm (`meanmass`: mass and number negative); band: 2.2 cm, 3.0 of 3.3 W/m2 | mean of the smallest and largest particle |
| T <= -10 degC (:2364, H1) | counted or not | weight of the layer | `temperature_width_K` 0.1 K above it | bank: 13.5 kg/m2 (`tcond_literal`), 1.0 (`mass`); band: 1.7 of 2 kg/m2 | - |
| hail rate, energy flux, number density at their thresholds (:6656-6658) | all three reached, else 0 | product of three weights | `comparison_rel_width`, below each threshold | bank: 3.7 cm (`hail_ties`, one double below); band: 8.6 mm of 1.0 cm | - |
| MIN(w, 0) of the impact speed (:6774, H14) | downdraught only | C1 over the first 0.1 m/s | `downdraught_width_m_s` 0.1 m/s | bank: 2.6e-6 W/m2; band: 4.6e-4 of 0.59 W/m2 | - |

Left as they are, and why
- Missing echo tops (vote E4). A stored pressure below 0 or height at or below -999 (ICON's initial value, `mo_nwp_phy_state.f90:6110, 6135`) is a flag: any weight W > 0 replaces it by the echo top. So the output jumps
  from missing to a value where the first level comes within the band. The hard form of `echotopinm` relies on -999 being smaller than every height, the default tests it.
- Wind speed and standard deviation of the embryos (vote E8): ICON's value; at exactly 0 the derivative is 0 (`safe_sqrt_nan`). A corner with a bounded slope, no gap.
- The point where the first level searched and the one above are both exactly at the threshold: 0/0 in the interpolation, in ICON too. The default stays between the two levels and its slope stays below four times their distance per
  band width (`test_echo_top_where_two_neighbours_are_at_the_threshold`). Likewise q = 0 and n = -1e-20 together.
- Two numbers that are both 0 (votes I1, I2): the bands are relative, so there is none. The larger of a stored 0 and a new value has the slope 1 from 0 on and 0 for a negative new value: a slightly negative mass, or an echo top below sea level after one at exactly 0 m;
  between two zeros the derivative goes to the new value (`scale == 0`, vote F2). A hail threshold that the namelist sets to 0 is a hard test that only negative values fail; ICON's three defaults are positive.
- Comparisons on the state that change neither value nor slope (vote I3). They choose between two expressions that agree there, or keep an arm finite that is not used:

  | site | what it chooses | shown by |
  |---|---|---|
  | `divide = high < rate` in `_echo_top` | whether the quotient is formed; at `high >= rate` its arm has the weight 0 | `test_echo_top_where_two_neighbours_are_at_the_threshold`, `test_two_strong_echoes_one_above_the_other`, planted change `unused_arm_extrapolates` |
  | `z >= b` and the clip of `z/b` in `_echo_rate` | power law or bridge, equal in value and slope at `b` | `test_no_jump_and_no_kink_at_the_ends_of_a_band` ("weak echo above"), planted change `bridge_slope` |
  | `total > 0` in `_first`, `nonzero(found)` in `_update` | divisor 1 where no level is reached; there the stored value stays | `test_a_missing_echo_top_is_never_mixed_with_a_value` |
  | `number < 0`, `q > 0`, `few > 0` and the bound of the divisor in `particle_meanmass` | the side of ICON's jump that is spread out; the bound (4 x_max) lies where the limits already give x_max or x_min | the "number negative" switches of `smooth_gaps.py`, planted changes `number_jump_wrong_way`, `quotient_unbounded` |
  | the tests `t >= 1`, `c >= 1`, `c <= 0`, `0 < x < w` in the shared helpers (`max_c1`, `positive_part_c1`, `step_rel`, `max_rel`, `if_`) | the exact operand outside a band | `test_no_jump_and_no_kink_at_the_ends_of_a_band`, all 29 switches |
- Not on traced state: the presence of a species, scheme and aerosol switches, `kstart_moist`, the level of 850 hPa (an input index, not checked: vote I6), the heights of `dbzlmx` (H13, fixed fields; a level outside the layer is skipped). `twater`, `q_sedim`, `dbz850`: no switch.
- `dbz3d_lin` has no switch of its own (vote E14): its `config` holds the widths of `icon_radar_reflectivity`, with that module's gap table.
- NaN (outside ICON's range): a step of a NaN would be 0 or 1. In the default a NaN reaches the output instead (`test_a_nan_stays_visible_at_the_default`).

### Tests per switch

1. Hard limit: `test_icon_hail_radar_diagnostics_oracle.py`; the comparison passes the hard limit explicitly, for this module and for the reflectivity.
2. Gap: `test_gap_per_number_is_the_recorded_one` against `tests/atmosphere/icon_hail_radar_smooth_gaps.json`, written by `port/smooth_gaps.py`, at 1e-6 relative with a floor of 1e-12, the same numbers non-zero; and each width
   moves exactly the three points inside the bands of its own switches.
3. Gradient: `test_gradient_through_each_switch_at_the_default` for all 29 entries of `smooth_gaps.SWITCHES`: `check_grads` forward and reverse, a finite derivative above 1e-4 inside the band that is not the one with that width 0, and equal to
   it outside.
Besides: the exact derivatives, and `check_grads` of order 2, of the routines without a switch (`twater`, with `calc_qsum` as the sum of its condensates, `q_sedim`, `dbz850`), of the mean and spread of the embryos and of the mean diameter of all six species outside the bands
(`test_derivative_outside_the_bands_is_the_exact_one`); value and slope on either side of both ends of every band (and the jump or kink of the hard form at the switch), stored values call after call, missing stored values, two partly reached
levels, strong echoes, dry columns, float32 against float64, jit against eager, one chain from rain water to echo top.
`port/smooth_mutants.py` plants 37 changes in the smooth form, one at a time, and runs these tests on each: each makes an assertion fail, without the gap test. The first test that fails:

| test | planted changes |
|---|---|
| `test_gradient_through_each_switch_at_the_default` | `thresholds_hard`, `cold_hard`, `stored_kinked`, `stored_symmetric`, `no_bridge_at_zero_echo`, `level_above_hard`, `level_itself_kinked`, `level_itself_extrapolated`, `levels_below_count_too`, `weights_not_normalised`, `stored_replaced_at_once`, `hail_weights_or`, `downdraught_hard`, `mass_limits_kinked`, `number_jump`, `number_jump_wrong_way` |
| `test_derivative_outside_the_bands_is_the_exact_one` | `no_slope_by_vapour`, `no_slope_by_thickness`, `no_slope_by_condensate`, `no_slope_by_rain`, `no_slope_at_850_hPa`, `no_slope_of_the_mean`, `no_slope_by_number` |
| `test_no_jump_and_no_kink_at_the_ends_of_a_band` | `threshold_band_above`, `bridge_slope` |
| `test_defaults_and_hard_limit` | `one_default_is_hard`, `widths_above_one` |
| `test_a_nan_stays_visible_at_the_default` | `nan_dropped_in_maximum`, `nan_dropped_in_weight` |
| `test_derivatives_are_finite_without_water_hail_and_wind` | `root_of_zero`, `spread_of_zero`, `quotient_unbounded` |
| `test_two_strong_echoes_one_above_the_other` | `unused_arm_extrapolates` |
| `test_two_partly_reached_levels` | `only_the_level_just_above` |
| `test_a_missing_echo_top_is_never_mixed_with_a_value` | `missing_mixed` |
| `test_condensate_of_a_dry_column_has_the_derivative_of_the_new_value` | `zero_tie_to_stored` |
| `test_maximum_of_a_dry_column_has_the_derivative_of_its_lowest_level` | `levels_outside_count_as_zero` |

### Evidence (stages C and D)

Commit 263e4a72e6. The whole set ran again, with the same results, on commit 57bbf74c94, which changes one sentence of the module's docstring and this file (second audit): jobs 11948386 (`cmp`), 11948387 (`smooth`), 11948388 (`test`),
11948389 (`ratchets`), 11948390 (`sweep`), 11948391 (`native`), 11948392 (`gaps`), 11948393 (`mutants`), 11948394 (`neighbours`), 11948395 (`collect`), 11948396 (`nocpu`), 11948397 (`extra`), 11948398 (`constant_inputs`); later commits change
this file only. The logs are in the log directory, `<name>_<job>.log`. "Bitwise" as in stage B: x64, glibc's `exp`, `log` and `tanh`, and the fixed XLA flags. The same set, without `constant_inputs`, ran on commit 9bf121e180 (jobs 11945538 to
11945548, 11945614), before the first audit, with the same results for 11 tests and 7 planted changes less; between 9bf121e180 and 263e4a72e6 one sentence of the module's docstring, one test, its planted changes and the notes of the JSON file changed, no arithmetic.

- `cmp`, job 11947004, hard limit: `28 files, 126 calls, arrays bitwise: eager 152/152, jit 152/152 -> ALL BITWISE`.
- `sweep`, job 11947008: `mutant control, unchanged source, eager: BITWISE` and `mutants: 54/54 caught; not caught: none`.
- `native`, job 11947009, hard limit with XLA's own functions and default flags: `35636 numbers and 12 ties`, largest relative difference 1.4e-14 for the reflectivity, at most 4e-16 for every other output
  (the spread of the embryos against the largest embryo, as in stage B), `-> WITHIN 1e-12`.
- `gaps`, job 11947010: `RESULT table: comparison_rel_width 92, limiter_rel_width 78, temperature_width_K 22, downdraught_width_m_s 6, all_default 198 entries`, of which 87 (39, 42, 3, 3) are the synthetic points; the same bytes as the
  stored table.
- `smooth`, job 11947005: `141 passed`; `test`, job 11947006: `16 passed`; both with numpy's AVX-512 loops off, `nocpu`, job 11947014: `INDICATOR ... = 0.350248`, `157 passed`.
- `mutants`, job 11947011: `unchanged: PASSES` and `smooth mutants: 37 planted changes, wrong: none`.
- `neighbours`, job 11947012: tests of the touched `_icon_2mom_setup_ext.py` and of the reflectivity port, `135 passed`. `collect`, job 11947013: all of `tests/atmosphere` in one process, no error.
- `ratchets`, job 11947007, the ten rule checks and `test_param_collector`: `1 failed, 15733 passed, 4 skipped`. The failure, `test_no_canonical_formula_reimpl[exner_potential_temperature]`, comes from the branch's old base and names no file of
  this unit.
- `extra`, job 11947941 on commit cc9ba76288, where only this file differs: CI's lint selection (`All checks passed!`) and the tests of layout, public surface, import boundaries, undefined names, latent heat, sigma pressure and the federation plan, `3717 passed, 3226 skipped`.
- `constant_inputs`, job 11947015: the constant inputs of the bank (review round D1).
- Commit 263e4a72e6 merged with main 37ea1d1fd8, merge commit c93314228a, which is not pushed; logs in `premerge/`: this unit's tests, job 11947485, `157 passed`; the rule checks, jobs 11947486 and 11947487, `18698 passed, 3237 skipped` and `518 passed`, no failure: the
  check named above passes there.

## UNCOVERED

- `banked/coverage.txt`: every compiled line of the sixteen routines runs; the job fails otherwise. 33 branches on 19 lines are not taken. All are generated by the compiler: the
  tests of array strides and of the optional `lacc` in the argument prologue of a routine, and the clean-up of the character strings of two abort messages. The job fails if any
  other branch is not taken.
- Not compiled: the EMVORADO arms (`HAVE_RADARFWO`) and OpenACC (`_OPENACC`, `lacc = .TRUE.`).
- Not run: GPU. Every job of this unit ran on a CPU (`JAX_PLATFORMS=cpu`).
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

Vote C, 2026-12-24, before the port was tested (`voteC_*` in the log directory). Claude proposed (A) everywhere.

| # | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| C1 | one module `microphysics/icon_hail_radar_diagnostics.py` | A | A | A | A |
| C2 | names `icon_` + ICON's routine name | A | A | A | A |
| C3 | `kstart_moist` a static 0-based argument, default 0 | A | A | A | A |
| C4 | reflectivity 0 above `kstart_moist` | A | A | A | A |
| C5 | two public particle functions in `_icon_2mom_setup_ext.py` that call the private ones | A | A | A | A |
| C6 | `dmean` takes the particle, not a species name | A | A | A | A |
| C7 | a missing condensate is `None`; `twater` takes a sequence in tracer order | A | A | A | A |
| C8 | a stored maximum that is `None` is not computed, both `None` raises | A | A | A | A |
| C9 | `ValueError` for an unknown scheme and for inputs ICON always passes; liquid ignored for schemes 4, 5, 6, 8 | A | A | A | A |
| C10 | static thresholds in dBZ without a default, computed with C's `pow`; the epsilon 1e8 TINY of the array's own precision | A | A | A | A |
| C11 | `IconHailRadarConfig` with ICON's five namelist settings under the names of the Fortran arguments; 0.2 and 0.2 module constants | A | A | A | A |
| C12 | `icon_dbz3d_lin_constants` adds ICON's droplet number to the sibling's constants | A | A | A | A |
| C13 | `jnp.max` for column maxima, start value -HUGE or 0 | A | A | A | A |
| C14 | comparison of all 152 arrays, eager and jit, and a sweep of about 40 planted changes | A | A, plus tests of the errors of C9 | A, plus tests of C8 and C9, the zeros of C4, and a changed output for every mutant | A with all additions; 54 changes |
| C15 | run with XLA's own functions within 1e-12, `echo_ties` exempt | A | A | exempt only the single cells at a threshold, each must match one of ICON's two arms | codex's stricter form (12 cells) |

Vote D, 2026-12-24, on details that vote C did not name, asked together with review round B1. Claude's proposal is the text of the row.

| # | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| D1 | run with XLA's own functions: 1e-12 relative; the standard deviation of the hail diameters relative to the largest of them; an echo is "at" the threshold within 1e-14; exactly 12 such echo tops, each one of ICON's two arms | agree | agree | agree | agreed |
| D2 | closed-form tests: 1e-13 for column sums, 1e-12 for echo tops and diameters, 1e-6 for the energy flux against a trapezoidal integral with 40001 points in log x from 1e-16 to 1 kg; numpy's default 1e-7 for stored values that come back unchanged | agree | agree | exact equality for unchanged stored values, the rest agreed | agreed, with codex's exact equality |
| D3 | `ValueError` if the number of stored echo tops is not the number of thresholds | agree | agree | agree | agreed |
| D4 | the dispatcher hands the other arguments of the kernels through; a missing one is their `TypeError` | agree | agree | agree | agreed |
| D5 | the planted changes run eagerly, the unchanged port eager and under jit | agree | agree | agree | agreed |
| D6 | species that ICON always has are required arguments | agree | agree | agree | agreed |

Vote E, 2026-12-24, before the smooth form was tested (`voteE_*` in the log directory; codex job 11943961). Claude proposed (A) everywhere.

| # | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| E1 | fields `comparison_rel_width` 0.01, `limiter_rel_width` 0.01, `temperature_width_K` 0.1, `downdraught_width_m_s` 0.1 | A | A | B: one more width for the spread of the embryos (E8) | A |
| E2 | weight 1 on ICON's side including the tie, band on the other side | A | A | A | A |
| E3 | echo top: weights over the levels, a partly reached level gives its own height, ELSE arm by the weight of the level above | A | A | A, with a guarded divisor | A |
| E4 | a valid stored value is mixed, a missing one is a flag (height: at or below -999) | A | A | B: return a validity weight beside the echo top | A |
| E5 | C1 bridge of Z^0.66666 below 0.01 of the threshold | A | A | A | A |
| E6 | MAX, MIN and column maxima as stored + step (new - stored) | A | A | A, with care at two zeros | A; between two zeros the new value, as ICON's operand order |
| E7 | C1 limits of the mean mass; the jump at a negative number spread over negative numbers only | A | A | D: also a small regularisation around q = n = 0 | A |
| E8 | wind speed and spread: ICON's value, derivative 0 at 0 | A | A | B: C1 bridge with one more width | A |
| E9 | largest hail diameter times the product of the three weights | A | A | A | A |
| E10 | relative widths at most 1, `ValueError` above | A | A | A | A |
| E11 | nothing trainable in `__param_spec__` | A | A | A | A |
| E12 | gap table in the unit of the output, per number, plus the synthetic points | A | A | A, with simultaneous crossings, missing values, coincident levels | A; codex's three cases are tests of their own |
| E13 | numbers of the tests: `check_grads` eps, atol, rtol 1e-6 on outputs divided by their size; derivative above 1e-4 inside; 1e-12 outside; float32 1e-3; jit 1e-12 | A | A | B: the same numbers, inputs in units of the band, a floor in the normalisation | A; the inputs are in units of the band and the size has a floor |
| E14 | the reflectivity dispatcher gets no new width | A | A | A | A |

Vote F, 2026-12-24, on details settled while the smooth form was written; both reviewers also looked at the code of commit f538486784 (`voteF_*`; codex job 11944496). Claude's proposal is the text of the row.

| # | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| F1 | a NaN stays visible at the default (weights, maxima, roots, mean mass); the hard form keeps ICON's comparisons, but for `jnp.max` (C13) | agree | agree | agree | agreed |
| F2 | MAX(0, 0) takes the derivative of the new value | agree | agree | agree | agreed |
| F3 | quotient of the mean mass bounded at 4 x_max | agree | a floor for the divisor as well | agree | agreed |
| F4 | test points 0.25, 0.5, 0.9 and 1.5 of a band; -0.6, 0, 0.6 and 1.5 for the limits | agree | agree | agree | agreed |
| F5 | ends of the bands: value and slope 1e-9 band widths on either side agree within 1e-6 of the output; the hard form fails by more than 1e-4 at the switch | codex's form | tolerance relative to the slope | the exact ends of the mass bands, and the hard kink of the two-sided limits too | codex's form |
| F6 | running maximum: 400 calls, 16 columns, seed 1, steps -0.8 % to +0.9 %, at most 0.53 % short; the same over 400 levels (1e-13) | agree | agree | agree | agreed |
| F7 | missing and stored values with a partly reached level: 1e-12 and 1e-9 | agree | agree | agree | agreed |
| F8 | 49 x 49 points around the 0/0 point: between the two levels (1e-6), slope below 4 times their distance | codex's form | agree | also two strong echoes, both precisions | codex's form |
| F9 | dry columns finite in both precisions; derivative of the condensate 100 kg/m2 (1e-12); chain from rain water, derivatives above 1e-2 | codex's form | agree | each species and each maximum alone, both precisions (float32: 1e-6) | codex's form |
| F10 | planted changes of the smooth form as the control of the tests | with both additions | also a column with two partly reached levels | accept failed assertions only | both additions; 28 changes |
| F11 | the gap script uses XLA's own `exp` and `log` | agree | agree | agree | agreed |

Findings that came with vote F:

| finding | settled |
|---|---|
| codex 3: where nothing is interpolated, the pressure was still extrapolated from the two rates, and `exp` overflowed between two strong echoes: the value was right, the reverse derivative NaN | true, a defect; fixed in commit 4c7192d005 (the unused arm returns the lower level), test `test_two_strong_echoes_one_above_the_other`, planted change `unused_arm_extrapolates` |
| codex 1: the ends of the mass bands were 8e-6 band widths off | fixed: test points in units of the exact band; six gaps moved by at most 9e-6 relative |
| codex 2, 4, 5: hard kink of the limits, one species at a time, crashes counted as caught | fixed (F5, F9, F10) |
| GLM 1: in the hard form `jnp.max` hands a NaN on and `fmax_gf10` does not | known (votes A11, C13, audit record H16); now also in F1 |
| GLM 2: in float32 the divisor of the mean mass can be subnormal | only for a number of exactly -1e-20, where ICON divides by zero; listed under UNCOVERED |
| GLM 3: a slope tolerance relative to the output can fail a C1 bridge for a threshold near 0.01 mm6/m3 | not for the thresholds tested (18 dBZ, 63 mm6/m3), where the test passes and its planted change `bridge_slope` fails it |
| GLM 4: no test with two partly reached levels | fixed: `test_two_partly_reached_levels`, planted changes `levels_below_count_too` and `only_the_level_just_above` |

Vote G, 2026-12-24, on the last small choices, commit 175e42c5fd (`voteG_*`; codex job 11944923). Claude's proposal is the text of the row.

| # | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| G1 | derivative outside a band: 1e-12 relative (E13) and, where ICON's is 0, an absolute floor of 1e-15 | agree | agree | agree | agreed |
| G2 | the weighted mean over two partly reached levels to 1e-9, as F7 | agree | agree | agree | agreed |
| G3 | condensate of a dry column, derivative to 1e-12 in float64 and 1e-6 in float32 | agree | agree | agree | agreed |
| G4 | strong echoes of 1e6 and 1e7 mm6/m3 at a threshold of 18 dBZ, both precisions | agree | agree | agree | agreed |
| G5 | names of the hard limit, the width list, the parameter key, the test files and the two scripts | agree | agree | agree | agreed |

Vote H, 2026-12-24, with review round D1 (`D/D1_*`; codex job 11945105): numbers that the votes above did not name one by one. Claude's proposal is the text of the row.

| # | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| H1 | inputs of the 29 synthetic switch points (columns of 3 to 6 levels, 18 dBZ, stored 2 kg/m2, 8e4 Pa and 2e3 m, hail 1e-3 kg/kg with a mean mass of 1e-4 kg, wind 3 m/s, embryos 10, 5, 3, 0), of the dry, NaN and two-level tests, and of the chain test | agree | agree | agree | agreed |
| H2 | floor 1e-30 of the size by which `check_grads` normalises an output; rejected widths -0.1, NaN, infinity, False, and 1.001 for the relative ones; accepted width 1 | agree | agree | agree | agreed |
| H3 | `fixtures.py`: seeds 20261224 to 20261228, layer bounds 500-2500 m and 5-30 km beside ICON's 1000-2000 m, heights and echoes of `echo_ties`, namelist values of `t4x` | agree | agree | agree | agreed |

Vote I, 2026-12-24, on what round D1 brought up (`D/voteI_*`; codex job 11945439). Claude's proposal is the text of the row.

| # | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| I1 | a stored 0 and a new value: no relative band, a corner that a negative new value reaches (asked as "only a slightly negative mass"; round D2: a height below sea level too); named in the module, no further absolute width | agree | agree | agree | agreed |
| I2 | a hail threshold set to 0 is a hard test; named in the module, no `ValueError` (ICON accepts it) | agree | agree | agree | agreed |
| I3 | comparisons that change neither value nor slope get no width and are listed above with the test that shows it | agree | agree | `scale == 0` under "not smooth" as well, because it chooses the derivative at the corner; the rest agreed | agreed; `scale == 0` stands under "Two numbers that are both 0", as codex asks |
| I4 | the gap of one rounding error (3.6e-12 Pa) stays in the table; measured under fixed XLA flags | agree | agree | agree | agreed |
| I5 | test of dry maxima: six levels of `smooth_gaps.HEIGHT`; layers 1000-5000, 2000-7000, 5000-7000 (from level 2) and 10-20 m (empty); derivative exactly 1 at the last level searched and 0 elsewhere, both precisions; echoes 7, 5, 3, 4, 2, 9 give 4 and 0 | agree | agree | agree | agreed |
| I6 | the level of 850 hPa is an input and not checked | agree | agree | agree | agreed |

Vote J, 2026-12-24, after the first audit found input numbers that no vote names (`R/voteJ_*` and `R/voteJ2_*` in the log directory; codex jobs 11946382 and 11947018). Claude's proposal is the text of the row; "text" = the voter agreed with the values and asked for a correction
or an addition to the wording, which the row has now.

| # | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| J1 | `fixtures.py`, columns of `mass`, `echo`, `hail`, `dbz3d`: ground at 0 m in 40 % of the columns, else 0 to 3 km; half levels stretched with exponent 1.6 up to 20 km; temperature 268 to 305 K at sea level, minus 6.5 K/km, not below 205 K, then noise of 1 K; pressure 1e5 Pa exp(-z / 7600 m); density 1.2 kg/m3 exp(-z / 9000 m) within 3 %; the slightly negative masses 1e-14 to 1e-9 | agree | agree | text | agreed |
| J2 | `mass`: stored condensate 1e-3 to 10^1.5 kg/m2, 40 % zero. `tcond_literal`: on level 3 the temperatures ICON's threshold, the next double, 5e-6 K above it, 263.15, the next double, 250, 263, 263.1, 263.2, 264, 270, 280 K, elsewhere 280 K; density 1, layers of 500 m, k g/kg of tracer k | agree | agree | text | agreed |
| J3 | `echo`: 14 designed profiles [dBZ]: none; 40 on every level; 5 on every level; 45 on the lowest level only; 45 on the top level only; 45 and 40, and 40 and 45, on the two uppermost levels; two layers, 30 on the levels 7 to 9 and 50 from level 15 down; a ramp from 50 at the top to 0 at the ground; a ramp from -20 at the top to 55; and four with 45 from level 4 down under 10.5, 42, no echo and 45 on level 3; 26 random storms with a peak of 5 to 60 dBZ, falling off above level 4 to 20 by 0.5 dB times the distance in levels to the power 1.5, noise 3 dB, below -5 dBZ no echo; stored values missing in half of the cells, else 1e4 to 9.5e4 Pa and 500 to 16000 m; level of 850 hPa 1 to 24. `echo_ties`: 1 mm6/m3 outside the tested levels, 1e4 in the storm, 1e5 at the layer bounds, 1e3 under the tie on the top level; stored pressures -1e-300 and 0 Pa; ground at 0 m, half levels 50 m above the full ones | agree | text | text | agreed |
| J4 | `hailstats`: diameters 0.1 to 100, 30 % zero; designed columns: all 0, all 7.3, one 25, 1 to 5, and 30 in each place over a tenth of random others | agree | agree | agree | agreed |
| J5 | `hail`: u and v normal with spread 12 m/s, w with 6 m/s, u = v = 0 at the level ICON reads in one column; hail rate 1e-5 to 1e-2 kg/m2/s and energy flux 1e-2 to 1e2 W/m2, 10 % zero each; changed settings of the largest diameter: factor 1, thresholds 0. `meanmass`: numbers -1e3, -1, -1.5e-20, -5e-21, 0, 5e-21, 1e-20, 1e-3, 1, 1e3, 1e6, 1e8 per kg with masses -1e-3, -1e-6, -1e-20, 0, 1e-20, 1e-9, 1e-6, 1e-3 kg/kg. `hail_ties`: away from the tested threshold hail 1e-4 kg/kg, 1 per kg, density 1, rate 1e-2, energy flux 10; the column where only the number per kg passes: density 0.5, 0.02 per kg | agree | text | agree | agreed |
| J6 | `dbz3d`: droplet numbers `cloud_num` and `acdnc` 1e6 to 10^9.5 per m3; the call from level 1 uses `icpl_aero_gscp` 1, or the rain mu-D relation. `run_oracle.py`: second layout with a third of the columns plus 2 per block, first column 2; abort arms on 12 columns of ones with 6 levels, tracer number 16, species "sleet", scheme 0; the coverage gate lets pass untaken branches in a SUBROUTINE statement and the 3 lines after it, in the text of an abort message and in END SUBROUTINE; time limits 900 and 600 s | agree | agree | text | agreed |
| J7 | closed-form tests of `test_icon_hail_radar_diagnostics_oracle.py`: column water with 5 levels of 0.5 kg/m3 and 200 m, vapour 10, condensates 1 and 2 g/kg, start levels 1 and 3; cold condensate at 230, 260, 264, 280 K with 4 g/kg in layers of 100 kg/m2 over stored 1.0 and 0.9 kg/m2; echo tops for Z^0.66666 of 1 and 3 around 2, at 9, 6, 4, 1 km and 300, 400, 900, 950 hPa, stored -999, 5e4 Pa, 7e3 m; energy flux with and without wind for 2 g/kg, 5 per kg, u 12, v 16, w -10 m/s on 6 full and 7 half levels, integral on the grid of vote D2; diameters for 1 g/kg and 1 per kg from level 1, density 1 or 0.01, rate 1e-2 or 1e-4, energy flux 1 or 0.1, factor 1.6 | agree | text | text | agreed |
| J8 | tests of the errors and of the level range in the same file: 2 columns of 3 levels, 1 g/kg and 1000 per kg of every species, 280.001 K, density 1.001; schemes 1, 2, 4 and 7 as valid ones with `icpl_aero_gscp` 1 and 2, rain mu-D relation off, 0 and 9 as unknown ones; arrays of ones (1 x 4) for the other wrong arguments, one stored value for the thresholds 18 and 20 dBZ; droplet number 1e8; start level 2; `tcond_strict` and `echo_strict` as the two changes whose files are named, exit status 4 for a comparison that is not bitwise | agree | text | text | agreed |
| J9 | `test_icon_hail_radar_diagnostics_smooth.py`: widths tried on arrays of ones (1 column, 6 levels, layer 0 to 1 m); the reflectivity with the widths of its own module: rain 2e-9, 1.05e-8 (inside that module's band) and 1e-3 kg/kg, 280 K, density 1 | agree | agree | agree | agreed |
| J10 | new test `test_derivative_outside_the_bands_is_the_exact_one`: column water (density 0.4 to 1.1 kg/m3, layers of 3000 to 500 m, vapour 8, condensates 1, 2, 0.3, 0.5, 0.7, 0.9 g/kg, start levels 1 and 3), precipitating mass (8, 1, 2, 0.3 g/kg from level 3), reflectivity on the levels 4 and 1, mean and spread of the embryos 10, 5, 3, 1, 0.5, mean diameter of the six species (1 g/kg, mean masses x_min (x_max/x_min)^t with t = 0.5, -0.2, 0.1, 0.5, 0.9, 1.2, from level 1); `check_grads` of order 2, forward and reverse, eps, atol, rtol 1e-6 in units of the inputs, output divided by its largest value; the first derivatives equal the exact ones to 1e-12 | agree | agree | text | agreed |
| J11 | seven planted changes for J10 in `port/smooth_mutants.py`, each a `stop_gradient`: vapour, layer thickness, condensates, rain, the 850 hPa level, the mean of the embryos, the particle number | agree | agree | agree | agreed |
| J12 | bank and harness: start levels 1, 3 and 4 and the optional start level absent, 2, 4 and 9; mean particle masses a factor 10^1.5 beyond the limits (30 in vote A9); ten slots for echo thresholds, the unused ones -999.99; 1 in integer input cells outside the loop range; exit status 7 for an abort arm; at least 2 executed lines per routine in the coverage gate; a bank of 28 files, 126 calls and 152 output arrays, else the comparison stops; 15 tracers in ICON's order (nine masses, six numbers) | agree | agree | text | agreed |
| J13 | tests of the smooth form: storm of 0, 5, 100, 300, 300, 200 mm6/m3 at 300, 400, 500, 600, 700, 900 hPa and 9, 7.5, 6, 4.5, 3, 1 km; hail rate 1e-2 kg/m2/s and energy flux 10 W/m2 away from their thresholds; layer maximum with 1e3 inside and 1e4 mm6/m3 outside 1000 to 2000 m; the random walk of vote F6 starts at 1000 kg/m2; 0/0 point: distances 1e-9 to 1.5 bands, geometric; strong echoes 0, 1, 1e6, 1e6, 1e7, 1e5 mm6/m3; four processes at a time; sizes of the planted changes as in `smooth_mutants.py` and `compare_port.py` | agree | agree | agree | agreed |

UNASKED: none. The numbers of `fixtures.py`, `run_oracle.py`, the three scripts in `port/` and the two test files were gone through one by one for vote J; the rows of votes A to I that hold the others: A5, A7, A9, A10, B1, C14, D1, D2, E1, E12, E13, F4 to F9, G1 to G4, H1 to H3, I5.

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

## Review record of stage B

Round B1, commit c4c9fbb8c7 (codex job 11943305, `reviewB1_codex.out`; GLM `reviewB1_glm.answer.txt` in the log directory). codex FIX, GLM SHIP.

| finding | settled |
|---|---|
| codex 1 (BUG): the dispatcher is smooth by default, because the sibling's default widths are, although the module says "hard form" | true and intended (RULE 5: the smooth form is the default); now said in the module and at the argument, with the setting that gives ICON's hard form |
| codex 2: `--native` skips the 15 arrays of the `params` files, and they are not under jit | true and harmless: host arithmetic, the same code in both runs. Now said in the script and here |
| codex 3: the harness fills in the stored value for a `None`, which could hide a missing wanted maximum | fixed: it stops unless exactly the unwanted ones are `None` |
| codex 4: the test accepts "53/53 caught" | fixed: 54/54 |
| codex 5: "never 0" is wrong above `kstart_moist`, and "largest without number" for a tiny mass | fixed: the docstring gives the formula |
| codex 6: droplet numbers are per m3 in ICON, the docstring said per kg | fixed, and true for `acdnc` too; recorded under "ICON's own oddities" |
| GLM 1: `MIN(w, 0)` has its operands swapped, which shows for w = NaN | refuted: `banked/minmax_sites.txt`, first site, is `minsd w, 0` = `(0 < w) ? 0 : w`, so the compiled ICON returns NaN there as well. A comment now says where the order comes from |
| GLM 2: `jnp.max` hands on a NaN that gfortran's running MAX can drop | true; NaN inputs are UNCOVERED (votes A11, C13); in the audit record, H16 |
| GLM 3: ICON's largest diameter reads a stored mean diameter, the port computes it | refuted: ICON calls `compute_field_dmhail_2mom_surf` itself (:6632) |
| GLM 4: is the constant droplet number right for scheme 2 with aerosol switch 3? | yes: :4197, H18, and the bank holds that pair (`g2_dbz3d`, `icpl3`; mutant `aerosol_scheme_2`) |
| GLM 5: with `kstart_moist >= nlev` the echo top raises where ICON returns the stored values | true, an error and not a wrong number; in the audit record, H5 |

Round B2, commit baa94c1ae3 (the settlements of B1; codex job 11943707, `reviewB2_codex.out`; GLM `reviewB2_glm.answer.txt`): codex SHIP, GLM SHIP.

| finding | settled |
|---|---|
| codex (NIT): the rewritten echo-top test no longer checks the shape of the result | fixed; the comparison with the bank checks every shape as well |
| GLM (NIT): NaN inputs and `kstart_moist >= nlev` were recorded only here, not in the module | fixed: two lines in the module docstring |

After round B2 only texts and one shape assertion of a test changed.

## Review record of stage D

Round D1, commit d6d212add2, the whole branch (codex job 11945105, `D/D1_codex.out`; GLM in three parts, port, smooth tests and hard-form tests: `D/D1P_glm.answer.txt`, `D/D1T_glm.answer.txt`, `D/D1H_glm.answer.txt`). codex FIX; GLM FIX, FIX, SHIP.

| finding | settled |
|---|---|
| codex 1 (BUG): in `dbzlmx` a level outside the layer counted as a 0, so in a layer without echo it took the derivative of the level inside | true, a defect of the default's derivative; values were right. Fixed in commit 5f3b0696a4: the level is skipped as in ICON. `test_maximum_of_a_dry_column_has_the_derivative_of_its_lowest_level`, planted change `levels_outside_count_as_zero` |
| codex 2 (BUG), GLM port 5: the larger of a stored 0 and a new value has a corner at 0 | true, reached only by a negative new value: a slightly negative mass, or an echo top below sea level after one at exactly 0 m; vote I1: named in the module, no further width |
| codex 3: a hail threshold of 0 is a hard test | true, not ICON's default; vote I2: named in the module |
| codex 4, GLM tests 1: only two routines are checked for their default argument | fixed: all ten and the dispatcher; planted change `one_default_is_hard` |
| codex 5 (NIT): 0.52 % is 0.522 % for a minimum of the pressure | fixed: 0.53 %, the bound of the test |
| GLM port 1: comparisons on the state that change nothing are not recorded | fixed: listed under "Left as they are" (vote I3) |
| GLM port 2: ICON finds the level of 850 hPa itself and has a fallback | refuted for this routine: `k850` is an INTENT(IN) index (:4879-4882), set at the start (`mo_nwp_phy_init.f90:1333-1387`, `nlev` if no level fits); now said at the function (vote I6) |
| GLM port 3: no evidence that the literal 263.15 is single precision | refuted: H1, case `tcond_literal` holds a temperature between the two values, and the planted change `tcond_literal` is caught |
| GLM port 4 (NIT): the echo tops also stop with a single level | true; the docstring gives the condition `max(kstart_moist, 1) >= nlev` |
| GLM port 6: `__param_spec__` and the line of `param_collector.py` were not in its text | shown in round D2 |
| GLM tests 2: the gap test overwrites the stored table before it checks | refuted: `icon_gaps.measure` appends the path of a temporary file (`tests/atmosphere/conftest.py:20-27`); the stored table is only read |
| GLM tests 3 (NIT): "for any number of calls" rests on one random walk | the bound is derived in the docstring of the test, by induction over the calls; the walk is the check |
| GLM tests 4 (NIT): unclear docstring of the strong-echo test | fixed |
| GLM tests 5 (NIT): the float32 tolerance is relative to the largest value along a band, not to each | kept: vote E13. Near the end of a band the derivative goes to 0; a tolerance relative to each value would ask for more than single precision holds there |
| GLM tests 6 (NIT): no list of which test notices which planted change | added under "Tests per switch" |
| GLM hard form 1: an input array that the port ignored would go unnoticed if it were constant | refuted: a constant input stands in three constructed files only, `tcond_literal` (density, layer thickness, every mass, the stored 0), `echo_ties` (the stored heights, -999) and `hail_ties` (the hail mass, 1e-4), and each of them varies in another file that the same routine reads (all 28 files read, `numpy.ptp` per array and per tracer over the finite cells: job 11947015, `constant_inputs_11947015.log`, script `R/constant_inputs.py`; stored condensate varies in `mass`); for its example, `acdnc`, the planted change `aerosol_3d` is caught |
| GLM hard form 2 to 4 (NIT): `--native` runs under jit only and allows 70 times the largest difference; a doubled verdict line would hide the first one; the `params` arrays compare host code | kept: votes C15, D1 and D5 fixed the first; the script prints each line once; the `params` arrays are compared with what compiled ICON reports, not with the port itself |

Round D2, commit 6812a846e0, the settlements of D1 (codex job 11945755, `D/D2_codex.out`; GLM `D/D2_glm.answer.txt`): codex SHIP, GLM SHIP.

| finding | settled |
|---|---|
| codex (NIT): three sentences of the pull request | corrected there: the reflectivity has a hard limit of its own, "outside the bands" means the hard limit up to the rounding error of vote I4, and 15 of the 152 arrays are computed on the host |
| codex (NIT): a negative mass is not the only way below a stored 0, a height below sea level is another | true; reworded here (vote I1, "Left as they are") |
| GLM (NIT): the jump of the mean mass is moved to n + 1e-20 = -abs(q)/x_max, not spread over -w abs(q)/x_max, so its docstring is wrong | refuted: the step is `le(-number, few)` with the band w `few`, `few` = abs(q)/x_max; the "negative number" switches place their fourth point at 1.5 w `few`, where default and hard form are equal (job 11945544: `1.5: 0.000187836`, difference `+0.000e+00`) |
| GLM (NIT): `lwindeffect` is not listed in `__param_spec__` | not needed: only fields annotated `float` belong there (`tests/test_param_specs.py`); it is a bool |

Round D3, commit 82aa452054, the record of D2 (codex job 11946011, `D/D3_codex.out`; GLM `D/D3_glm.answer.txt`): codex SHIP, GLM SHIP, no findings.

First independent audit (stage E), commit 82aa452054: no defect in the port, the oracle, the bank, the smooth default or the tests; it failed on four points of the records.

| point | settled |
|---|---|
| 1: `twater`, `calc_qsum`, `q_sedim` and `dbz850` are recorded as differentiable, but no test differentiates them; `dmean_2mom` only through the surface routine of hail | fixed: `test_derivative_outside_the_bands_is_the_exact_one`, 11 cases, with seven planted changes (votes J10, J11). It also covers the mean and spread of the embryos away from 0 |
| 2: a third bank file, `hail_ties`, has a constant input; no log of the check | fixed: row "GLM hard form 1" of round D1, job 11947015 |
| 3: input numbers of tests and fixtures in no vote | fixed: vote J |
| 4: round D1 said that only a negative mass reaches the corner of the maximum at a stored 0; the module named only that way too | fixed in round D1 and in the module; "Left as they are" names both ways since round D2 |

With vote J both reviewers looked at the new test (commit d86fbad66e; codex SHIP, GLM FIX for the wording of four rows of the vote).

| finding | settled |
|---|---|
| codex (RISK): the derivative by the layer thickness is not checked, a stopped one would pass | true; added, with the planted change `no_slope_by_thickness` |
| codex (RISK): an embryo of 0 stays where it is when finite differences scale the inputs | true; the smallest embryo is 0.5 now. The point 0 itself is in `test_derivatives_are_finite_without_water_hail_and_wind` |
| codex (NIT): the exact slope of the diameter leaves out ICON's 1e-20 beside the number | true, it rounds away; now said in the test |
| codex (NIT): the exact comparison takes the sum of the outputs, not each entry of the Jacobian | true and enough: every output is one column or one level that depends on its own inputs only, and `check_grads` looks at the outputs one by one along random directions |
| GLM (RISK): "beyond the limits" is unchecked for a species with a small range of masses | refuted: the test asserts the exact slope 0 at these two points and b D / q inside; it fails if a band reaches a point |
| GLM (RISK, NIT): the first mean mass appears twice; level numbers from 0 beside "level 1" | the first level is not computed; both now said in the test |
| GLM (NIT): the inputs are built again for every case; an output of 0 would divide by 0 | kept: it costs nothing, as in the test of the dry columns; a NaN fails the comparison |

Round D4, commit cc9ba76288, the change since D3 (codex job 11947841, `R/D4_codex.out`; GLM `R/D4_glm.answer.txt`): codex FIX, GLM FIX.

| finding | settled |
|---|---|
| codex (BUG): vote J12 said that the comparison stops if the bank has not 15 tracers; it counts files, calls and output arrays only | true; reworded |
| codex (RISK): vote J3 did not name the echoes of 10.5 and 42 dBZ above the first level searched | true; J3 now lists all 14 designed profiles with their values |
| codex (NIT): the merge commit of the run merged with main was not named | fixed: c93314228a |
| GLM (RISK): the text on the new test does not say that `calc_qsum` is covered | true; it is the sum of the condensates inside `twater`, now said under "Tests per switch"; its row of the JSON file has the note (five rows have it, not the four that the question to GLM named) |
| GLM (NIT): round D1, "each of them but the stored 0 varies in another file", while the stored condensate varies in `mass` | true; reworded |
| GLM (NIT): point 4 of the audit was "fixed in both places", but three places name the two ways, in different words | reworded: round D1 and the module; "Left as they are" named both since round D2 |
| GLM (NIT): `extra` fell from 3717 to 3442 passed without a word | the second run had left out two test files (undefined names, sigma pressure); run again with the same seven files as before |

Round D5, commit 439064c288, the record of D4 (codex job 11948003, `R/D5_codex.out`; GLM `R/D5_glm.answer.txt`): codex SHIP, GLM SHIP. One remark of GLM: the excerpt of the log it was given does not show the stored 0 of
`tcond_literal`. The log itself does (`constant_inputs_11947015.log`: `zero=0 (12 cells)`).

Second independent audit (stage E), commit 439064c288 (its logs: `E2/`): no defect in the port, the oracle, the bank, the smooth default, the tests or the JSON file. It failed on sentences.

| point | settled |
|---|---|
| 1: "the three failures are named in HANDOFF" (job 11943292), which named only one of them | true; all three are named under "Evidence (stage B)" now |
| 2: "No other line of an existing file is changed" left out two import lines and a constant | true; reworded under "The port (stage B)" |
| 3: the docstring of the module and both `native` entries here give 1.4e-14 and 4e-16 without the spread of five equal embryos, 0 in ICON and 1e-15 in the port | true; added in the three places. The measure itself is vote D1; no arithmetic changed |
| 4, 5: the pull request left out the same number, and named only one of the two changes of the port's arithmetic that a reviewer caused: the echo top (codex 3 of vote F, commit 4c7192d005) and the layer maximum (codex 1 of round D1, commit 5f3b0696a4) | true; corrected there |
| 6: the pull request says that GPU is not covered and points to "UNCOVERED", which did not name it | true; added there |

Found while settling these: "`jobs.txt` lists every job" in HANDOFF; the runs merged with main and the audits have their own lists. Reworded.

Round D6, commit 57bbf74c94, the settlements above and the new text of the pull request (codex job 11948663, `R2/D6_codex.out`; GLM `R2/D6_glm.answer.txt`): codex FIX, GLM SHIP.

| finding | settled |
|---|---|
| codex (BUG): "within 1.4e-14" is no bound for the reflectivity, the probe gives 1.41e-14; GLM names the same number as a NIT | true; the pull request says within 1.5e-14, "Evidence (stage B)" gives the two maxima with three figures |
| codex (NIT): "Evidence (stages C and D)" pointed to `verdicts.txt` for the last jobs, which still described round D5 | true; the job numbers stand there now |
| GLM (NIT): the import lines and the constant serve `particle_meanmass` alone | true; reworded |
| GLM (NIT): the probe of the second audit ran on 439064c288, not on the commit that the table of the pull request names | true; its commit is named there now |
| GLM (NIT): HANDOFF leaves out that the second audit named a sentence of the module's docstring | true; added |
| GLM (NIT): the list of changed files it was given showed modified files only | there are no others: `git diff --name-status --diff-filter=DRTCUX origin/main...HEAD` is empty |

Round D7 reads this record; its answers: `verdicts.txt` in the log directory and the pull request.

## HANDOFF

Stages A to D are complete. The first audit (stage E) failed on four points of the records, the second one on sentences of the records, of the module's docstring and of the pull request; all are settled (see "Review record of stage D").
Next: the third audit, on what changed since commit 439064c288.

- Branch `feat/icon2-nwp_opt_diag_hail_radar`, pushed. Edit tree `/burg-archive/glab/users/pg2328/_icon2_nwp_opt_diag_hail_radar_edit`, job tree `..._job`, oracle
  output `/burg-archive/glab/users/pg2328/_icon2_build/nwp_opt_diag_hail_radar/out/oracle_<job>/`, logs, prompts and answers
  `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_opt_diag_hail_radar/` (stage D in its folder `D/`, the repairs after the audits in `R/` and `R2/`; `jobs.txt` lists the jobs of stages A to D, `premerge/ids` the runs merged with main, `E_jobids.txt` and `E2/jobids.txt` those of the audits; `sync_job.sh` moves the job tree to the pushed head; `submit_oracle.sh [FIRST_BANK=1]`
  submits the oracle job; `runC.sh NAME ["command"]` submits one job: `cmp`, `sweep`, `native`, `gaps` or a command; `finalC.sh [all|text]` the whole set).
- Proof: the "Evidence" sections of the oracle, of stage B and of stages C and D.
- Votes E4, E7 and E8 were 2 to 1; codex's objections stand in the tables.
- Red on the branch, green on newest main: `test_no_canonical_formula_reimpl[exner_potential_temperature]` (see "Evidence (stages C and D)").
- Bank conventions: columns first, level 0 = model top, level numbers in `meta.json` (`kmoist`, `slev`) and `in_k850` are ICON's 1-based ones, `slev` 0 = the optional argument is absent, missing echo top = -999.

OPEN FOR COORDINATOR
1. The hail energy flux of ICON lacks the factor rho (see "ICON's own oddities"). The hard form keeps ICON's formula; whether a corrected default is wanted is not decided here.
2. ICON's one-moment reflectivity takes droplet numbers per m3 for numbers per kg (same place). Kept in the hard form; the callers of the port have to pass them per m3.
3. hailcast (`mo_diag_hailcast`) stays unported (vote Y6), so `compute_hail_statistics` has no source for its five diameters in this repository yet.  SETTLED: `icon_hailcast.py` computes them (`../nwp_hailcast/RULES.md`).
