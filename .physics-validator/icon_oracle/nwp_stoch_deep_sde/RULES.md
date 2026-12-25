# ICON stochastic deep convection closure (Plant-Craig, SDE form) and its random numbers: ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_stoch_deep_sde`. Source: ICON release-2026.10-public, commit 7de853356c97db40d9f57105c58e72c3bf822cb0:
`src/atm_phy_schemes/mo_stoch_deep.f90` (356 lines), `src/atm_phy_schemes/cloud_random_numbers.f90` (267 lines) and two routines of
`src/shared/mo_random_util.f90`.

What it does. The Tiedtke-Bechtold scheme computes one bulk cloud-base mass flux per cell for deep convection. This closure replaces it with
the flux of a random ensemble of clouds. Two numbers per cell are carried from step to step: the cloud number per m2 and the
ensemble mass flux. In a step, new clouds are drawn from a Poisson distribution with mean (bulk flux x area) / (2e7 kg/s x 2700 s) x dt, dying clouds from one with
mean (number x area) / 2700 s x dt, and each cloud's mass flux from an exponential distribution. ICON has it off by default (`lstoch_deep = .FALSE.`) and
refuses it on GPUs.

Status: stage A (compiled oracle, fixtures, controls, coverage), stage B (hard-form JAX port, bitwise) and stage C (differentiable default, its tests and records) done; stage D (review by codex and GLM, then the pull request): "Review record". No model code calls the port.

## Scope: the routine table

`docs/icon_port/schemes/nwp_stoch_deep_sde.json`, one row per routine of the three files.

| routine | decision |
|---|---|
| `deep_stoch_sde` (mo_stoch_deep.f90:48) | port |
| `initialize`, `uniform_distribution_1d`, `_2d`, `_2d_masked` (cloud_random_numbers.f90:110, :167, :197, :231) | port the MINSTD generator; the native-generator arms (Fortran `random_seed`, `random_number`) are not applicable: compiler dependent, and every ICON caller passes `IRngMinstdVector` |
| `poisson_distr_array`, `poisson_distr_scalar` (mo_random_util.f90:199, :310) | port |
| `add_random_noise_global`, `_3d`, `_2d` (mo_random_util.f90:34, :141, :168) | not applicable: they perturb a model field; this scheme does not call them |

The shallow stochastic schemes (`mo_stoch_sde`, `mo_stoch_explicit`, `random_rewrite`) stay out (scope vote of 2026-12-24).
Not routines, hence no rows, and only needed if the scheme is ever wired: the seed formula of the host (`mo_nwp_conv_interface.f90:396-401`) and the
block of `mo_cumaster.f90:1465-1507` that puts the perturbed flux in place of the bulk flux and switches off cells where it is zero.

Repository search (RULE 4): `git grep -niE "minstd|lehmer|16807|48271|2147483647|poisson_distr|plant.?craig|machulsk|deep_stoch|stoch_deep"` over `*.py *.md
*.f90 *.json` finds no generator and no such closure, only the switches `lstoch_deep=False` of `convection/_icon_cumastrn.py:192` and the stubs of the Tiedtke-Bechtold oracle. For stage
B: `turbulence/clubb_mf.py:356-460` has another Poisson sampler (Knuth / Hormann on CAM's KISS generator), `radiation/ecrad_ifs/mcica_generator.py:10-21` takes its uniforms as an input array.

## The oracle

This directory: `stubs.f90` (framework modules, no arithmetic), `oracle_wrapper.f90` (BIND(C) entries), `replay_rng.f90` (a control, below), `fixtures.py` (seeded inputs),
`run_oracle.py` (`fixtures`, `replay`, `compare`, `coverage`); job file `scripts/cluster/icon_physics/build_run_stoch_deep_oracle.sbatch`.

gfortran 10.2.0, `-O0 -ffp-contract=off`, glibc 2.28. The three files are compiled whole and unmodified, with the real `mo_kind`, `mo_impl_constants`, `mo_impl_constants_grf`,
`mo_time_base`, `mo_nwp_parameters`, `mo_nwp_tuning_config` and `mo_cuparameters`. Stubs: `netcdf` (empty; `mo_stoch_deep` uses the module and names nothing of it), `mo_exception`,
`mo_grid_subset`, `mo_math_types`, `mo_random_number_generators` (their procedures stop the program; only `add_random_noise_*` would call them).
`deep_mean_mf` = 2e7 kg/s and `deep_mean_tau` = 2700 s are set by ICON's own `sucumf(..., lstoch_deep=.TRUE., ...)`.

**Random numbers.** Element k of the generator's stream depends only on the seed and on k (checked for lengths 1, 100, 137, 5119, 5120), so the scheme's random input is one array
u(cell, k), k = 1 ... 5120: u(1) decides the births, u(50) the deaths, u(101) ... u(100 + births) are the mass fluxes of the born clouds and u(101 + births) ... u(100 + births + deaths)
those of the dying ones. This holds with a negative number of births too (after the cap): the deaths then start before u(101). The oracle
records this array from the Fortran generator and banks it with every case, as far as the case reads it.

## Fixtures

`banked/fixtures/*.npz` (`in_*` as passed, `out_*` as returned) and `meta.json` (constants, scheme parameters per case, outputs that depend on the single-precision literal). 36 cases, 128 output
arrays, 2.08 MB banked in total. `out_x3d` holds ICON's nine extra diagnostics (birth mean, number of clouds, births, deaths, ensemble flux, born flux, dying flux, mean flux per
cloud, death mean), which ICON writes for `luse3d = .TRUE.`; every call is repeated without them, as ICON makes it, and must give the same results.
-999 marks output that ICON leaves undefined: `mfp` and `clnum` where the cell is not deep or outside the range, uniforms beyond the generated ones. The nine diagnostics are defined for every cell in the range (:271-279 deep,
:342-350 not deep).

| case | content |
|---|---|
| deep_mixed (48 cells) | areas 4e8 to 2.6e10 m2 (about 20 to 160 km), bulk flux 1e-3 to 0.2 kg/m2/s, dt 600 s, convection types 0 to 3, a quarter of the cells without clouds, seeds from the host's formula |
| deep_evolve (480) | 16 cells x 30 steps of 600 s with the state fed back, the type switching and the seed advancing with the clock; stored as 480 independent cells |
| deep_edges (156) | area 2^31 m2 so that ties are exact, dt 1 s: cloud number 0, -0.0, -0.5, 0.5, 1, both sides of 1e-10, 0.1 and 0.9; ensemble flux 0, -0.0, 5e-324, 1e-30, 0.01, -0.001; bulk flux 0 and 0.01 |
| deep_literal (20) | cloud numbers from the single-precision 0.9 (the exact tie) to the double 0.9 |
| deep_nondeep (72) | types 0, 2, 3: clipping, removal of the flux at or below 0.9 clouds, otherwise frozen |
| deep_large (11), deep_cap (5) | expected births and deaths up to 12000: logarithmic start of the Poisson table, the cap at 5120 uniforms, counts below zero after it; drawn counts that need exactly 5120, 5121 (three splits) and 10240 numbers |
| deep_few_deaths (6) | capped births with almost no deaths, see G4 |
| deep_bands (352) | area 2^31 m2, dt 1 s, types 1 and 2: 0.3 and 0.7 of the way into the bands of the smooth default (stage C): 0.003, 0.007, 0.093, 0.097, 0.3, 0.7, 0.903, 0.907, 1 and (1 -+ 0.003)*1e-10 clouds, with an ensemble flux of 0, 0.003, 0.007 mean clouds and 0.01 kg/m2/s and a bulk flux of 0, 0.01 kg/m2/s and (1 -+ 0.003)*1e-10 mean clouds |
| deep_seeds (12), deep_dt0 (8), deep_subrange (24), deep_other_params (32) | special seeds (0, +-1, +-(2^31-1), 2^24+1, ...); dt = 0; only cells 5 to 19 computed; 1.3e7 kg/s, 3600 s and dt 900 s |
| rng_* (20) | generator state after `initialize` and after the last call, and the uniforms: ten seeds with three calls, three seeds at full length, no optional arguments, fewer and more streams than array elements for the 1-D, 2-D and masked routine |
| poisson_grid | 25 means (0, 5e-324, ..., 300 and both neighbours, ..., 12000, -0.1, -0.95) x 64 uniforms including 0 and 1 - 2^-53 |
| poisson_ties | 35 uniforms at which the count changes, found by bisection over the doubles with the compiled routine, with both neighbours |
| poisson_sweep | 2000 log-uniform means from 1e-6 to 12000 through the scalar version |

## Controls

Job 11943411 (log `/burg-archive/glab/users/pg2328/_icon2_build/nwp_stoch_deep_sde/logs/oracle-11943411.out`, commit f0ec189f2b), run against the committed bank, which job 11943398 made from the same files. (Stage C added the case
`deep_bands`; every other banked array is byte for byte that of stage A, jobs 11942228 and 11942232.) Decisive lines:

| control | result |
|---|---|
| coverage build | `128/128 output arrays bitwise equal -> BITWISE` |
| check build: `-fcheck=bounds`, local variables preset to signalling NaN, -99999, `.TRUE.` | `128/128 ... -> BITWISE`: no index out of range, and these presets show no result that depends on an unset local variable |
| r8 build: `-fdefault-real-8` | `125/128 output arrays bitwise equal; 3 differ, exactly the declared single-precision set -> SP SET MATCHES`: flux, `mfp` and diagnostics of `deep_literal` |
| r8k build: the same flags, `.9_4` on lines 113 and 191 of a copy (`banked/literal_r8k.txt`) | `128/128 ... -> BITWISE`: that literal explains every difference the fixtures can show |
| replay build: the generator module replaced by `replay_rng.f90`, which hands out the banked uniforms | `65/65 output arrays bitwise equal -> BITWISE` over the 13 deep cases: the scheme sees the generator only through u |
| buffers | the harness stops unless `NMaxStreams0` is 5120, unless the generator leaves its state and the output beyond the generated numbers untouched, and if an INTENT(IN) argument changes |
| planted failures | `the bitwise comparison rejects oracle vs r8`; in the replay build a halved u(101) of one cell of `deep_mixed`, and a halved u(96) of a cell of `deep_large` with -5 births, change the flux of that cell only, and a halved u(100) or u(95) changes nothing |
| time sequence | `30 steps one after another vs all columns in one call: BITWISE` |
| cap | drawn counts (2511, 2510), (4971, 50), (50, 4971), (5070, 5070) leave (2510, 2509), (4970, 49), (49, 4970), (-50, -50), `AS THE FORMULA OF :213-219` (recomputed in Python) |
| Poisson draws | for the 677 means above 5 of `poisson_sweep`, (count - mean) / sqrt(mean) has mean +0.028 and standard deviation 1.003 (expected 0 +- 0.038 and 1) |

A normal run also requires the committed bank: fixtures bitwise, the four listings byte for byte, and the manifest (ICON files, harness files, flags, oracle library, list of fixtures).
`FIRST_BANK=1` makes a new bank and ends with `ORACLE_BANKING_RUN_DONE`, not `ORACLE_JOB_DONE`. Any edit of a harness file therefore needs a new bank.

## Guards: where the port may be compared, and what ICON does outside

| id | condition | outside it |
|---|---|---|
| G1 | the mean of a Poisson draw is finite and the table size `INT(20*(mean + 1))` is at least 1 and fits a 4-byte integer: from -0.95 to about 1.0737e8 (2^31/20 - 1) | below -0.95 element 1 of the table is written out of bounds (:219, :266); above the upper bound, for infinity and for NaN the size itself is undefined (:219). ICON's bulk flux and stored state are not negative (the state is clipped at the end of every call), so its means are >= 0; `deep_edges` holds -0.5 clouds (mean -1.9e-4), `poisson_grid` the means -0.1 and -0.95 |
| G2 | the seed is not -2^31 | `ABS` overflows |
| G3 | double precision, at most 5120 streams | the MINSTD state needs integers up to 1e14, which single precision cannot hold; `initialize` with more than 5120 streams writes beyond its state array (:142-146), whatever the size of the output |
| G4 | capped births with few deaths: births + 100 uniforms are read | **ICON defect.** After the cap (:213-219) the count of deaths can be negative (0 deaths always become -1 or less). ICON then generates births + deaths + 100 uniforms, fewer than the births + 100 it reads (:223-236); the last ones are left over from the cell before, or are uninitialised memory. The same cell behind three different cells gives three results (0.0098518, 0.0098642, 0.0098562 kg/m2/s). Banked only behind a cell with the same seed, where the left-over numbers are the cell's own stream; a port with the complete array u gives that result for every order of cells. It needs more than 5020 births and deaths in one cell and step |
| G5 | the integers of the cap fit 4 bytes: each reduction `CEILING((n + 50)*(total/5120 - 1))` is below 2^31 and the sum of the capped counts is not below -2^31. That holds up to about 3.3e6 births and deaths drawn in a cell (less for a `u` shorter than 5120 numbers in the port) | beyond it `CEILING` (:215-216) or the sum (:217) overflows; the port gives NaN |

Source facts that are easy to misread:
- For cells that are not deep the comment (:283-286) says the ensemble keeps decaying. It does not: `death_rate` is set for deep cells only (:104, :145), so no cloud dies there and the ensemble is frozen until
  deep convection returns, except that its flux is set to 0 when its number is at or below 0.9 clouds, and negative values are clipped.
- In a cell without clouds the deaths are drawn from an assumed ensemble (bulk flux / 2e7 kg/s clouds, :124-133) that is not added to the state. Births and deaths then have
  means that differ only by rounding, and a negative balance is clipped to an empty cell.
- `deep_k_wei`, `deep_alpha_mf`, `deep_beta_mf` and `pi` are declared or imported and never used.
- The bulk flux enters only through the Poisson mean of the births, and through the assumed ensemble when the cell has no clouds. With the counts held fixed, the perturbed flux does not depend on it.

## Translation rules (gfortran's expression trees, `-fdump-tree-original`, and the object code)

The trees are in `/burg-archive/glab/users/pg2328/_icon2_build/nwp_stoch_deep_sde/out/oracle_<job>/tree/`; `banked/minmax_sites.txt` and `banked/libm_calls.txt` come from the oracle objects.

| id | Fortran | guard | what the compiler evaluates |
|---|---|---|---|
| T1 | generator seed (cloud_random_numbers.f90:140-146) | G2, G3 | `s0 = lround(fmod(((j*r) * ((1 - j*0.05) + (j*j)*0.005)) * 16807, M))` with r = abs(seed), j = 1, 2, ... and j*j an integer product; `state = fmod(s0*48271, M)`, M = 2147483647. `NINT(..., kind=i8)` is `lround`: half away from zero, not `round`. The argument of the first fmod passes 2^53 and is rounded: order matters |
| T2 | next number (:180-181) | G3 | `state = fmod(state*48271, M)` (exact, below 2^47); `u = state * 4.656612875245797e-10`: a product with the stored reciprocal, not a division |
| T3 | loops to `min(nmaxstreams, size)` | | static sizes; elements beyond are undefined (1-D, 2-D) or kept (masked) |
| T4 | Poisson table, mean < 300 (:226-230) | G1 | `p(0) = exp(-mu)`, `limit(0) = 0` |
| T5 | mean >= 300 (:239-248) | G1 | start index = first i with `lp >= -300`, where `lp = log(mu/i) + lp` from `lp = -mu`; `p = exp(lp)`, `limit = 0` there |
| T6 | recurrence (:257-277) | G1 | `p(i) = (p(i-1)*mu)/i`; `limit(i) = limit(i-1) + p(i-1)`; ends at the first i with `p(i) < p(i-1)` and `p(i) < 1e-16` |
| T7 | bisection (:289-301) | `limit` never decreases | the largest index from the start index to the last but one with `limit(index) <= u`: at the tie the higher count |
| T8 | rates (:119-123, :141-145, :172, :177) | | births: `((mfb*area) / (mean_mf*tau)) * dt`; deaths: `((number*area) / tau) * dt`; `mean_m = (flux*area) / max(number*area, 1e-10)` |
| T9 | `eps = .9*rdxy` (:113, :191) | | `rdxy * 0.8999999761581421`: the literal is single precision. The only literal that matters (control r8k) |
| T10 | no clouds yet (:124-137) | | `number < eps .and. flux == 0`: number = mfb/mean_mf, flux = mfb, for the death rate and mean_m only |
| T11 | cap at 5120 uniforms (:207-219) | G5 | if `total = births + deaths + 100 > 5120`: `e = total/5120 - 1`; `n = n - ceil((n + 50)*e)` for each of the two, `n + 50` in single precision (exact); counts can become negative and are used as such |
| T12 | flux of each cloud (:226-245) | G4 | births k = 101 ... 100 + births, deaths k = 101 + births ... 100 + births + deaths, also when births < 0; one by one in this order: `flux = flux - (log(1 - u(k))*mean_mf)*rdxy`, then `flux = flux + (log(1 - u(k))*mean_m)*rdxy`; the two diagnostics are summed separately from 0, both with a minus sign: `mf_new - (log(1 - u(k))*mean_mf)*rdxy`, `mf_die - (log(1 - u(k))*mean_m)*rdxy` |
| T13 | cloud number (:249) | counts below 2^24 | `number + (n_births - n_deaths)*rdxy`, the difference passes through single precision (exact) |
| T14 | clips (:250-260, :314-321) | no NaN | flux and number `max(x, 0)`; flux = 0 where `number <= eps`. All six `MAX` sites: `banked/minmax_sites.txt`; `max(x, 0)` is `0 > x ? 0 : x`, so -0.0 stays -0.0 |
| T15 | diagnostics (:263-267) | deep cells | `mfp = flux`; `clnum = number*area`, 0 below 0.1 |

Two rules were found in stage B and are described there: T16 (subnormal numbers) and the float32 rounding of T13 beyond 2^24.

Switches on traced state (smooth forms: "The smooth default"): the counts themselves (T4 to T7), `number < eps .and. flux == 0`, `max(number*area, 1e-10)`, the cap, the two clips at 0, the removal of the flux at `number <= eps`,
`clnum < 0.1`. Not traced: the convection type and the seed (integers), the range of cells.

## The port (stage B)

Module `packages/atmosphere/legoesm/atmosphere/physics/convection/icon_stoch_deep.py`: `icon_minstd_state`, `icon_minstd_uniform`, `icon_minstd_uniform_2d` (generator), `icon_poisson`,
`icon_deep_stoch_sde`. Comparison `port/compare_port.py`, tests `tests/atmosphere/test_icon_stoch_deep_oracle.py`. The shallow scheme (`nwp_stoch_shallow_sde`, another branch) is to import the first four, not to
port them again.

Search before building (RULE 4), over `packages/*.py` and `src/*.py`: `git grep` for `def _?(f?nint|round_half|anint)` finds seven NINT helpers inside other schemes and `core.smooth.smooth_round(x, 0)`, which is used; for
`deep_mean_mf|deep_mean_tau` nothing; for `poisson` as a random draw only `turbulence/clubb_mf.py` (other algorithm, other generator). `MAX` of gfortran 10.2: `icon_switches.fmax_gf10`, used. The hooks `_exp`, `_log` for glibc's functions
follow the other ICON ports.

Result, job 11946338 on 0216d93974 (every width 0; the code of the module is that of 1fb74fdc52), x64, glibc's exp and log, `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`:
`36 cases, 189 arrays compared, 189 BITWISE, 0 differ, 0 wrong`. Every deep case runs twice: with the banked uniforms padded with NaN to 5120 (so an unread number that mattered would show), and with the 5120 numbers of the port's own
generator for the banked seeds. Not compared: 9 cells outside `i_startidx..i_endidx`; `mfp` and `clnum` of 525 cells that are not deep (undefined in ICON, 0 in the port); two diagnostics of 26 cells, rule T16.

As shipped (XLA's default flags, XLA's own exp and log), job 11946170 on 1fb74fdc52: 133 of the 189 arrays are bitwise, among them the 60 generator arrays and the 3 Poisson arrays, and the closure differs in the last bits. Largest differences over the 13 deep cases (per output: job 11942976 in stage B, 12 cases): none in the
counts of births and deaths; 1.4e-17 kg/m2/s in the new flux (of 0.067); 1.04e-25 per m2 in the cloud number (of 6.0e-10, 1 of 11 cells of `deep_large`); 7.5e-9 kg/s in the mean flux per cloud (of 2e7); 1.9e-12 expected births (of 12000).

Every rule with its evidence. "Seen by": a one-operation change of the port (`MUTANTS` in `compare_port.py`) that the bank catches; all 23 are caught (jobs 11946187 to 11946190 on 1fb74fdc52; exit status 4 or 1), six of them are tests.

| rule | in the port | seen by | known failure conditions |
|---|---|---|---|
| T1 seeding | `icon_minstd_state`; two `optimization_barrier`s keep the order of the products | `seed_order` (24 of 60 arrays), `seed_nint` (57) | without the barriers XLA's default passes regroup the constants and 862 of the 5120 numbers of seed 20261224 become other numbers (job 11942385, first draft); needs float64 |
| T2 next number | `icon_minstd_uniform` | `scale_division` (11 of 60) | needs float64 |
| T3 lengths | slices of static size; elements ICON leaves undefined are not returned; a masked-out block returns NaN | `all_streams` (3 arrays, 6 lengths) | |
| T4, T5 start of the table | first `while_loop` of `_poisson_one`; the branch `mean < 300` needs no code, the loop makes 0 steps for mean <= 300 | `table_start` (2 of 3), `log_order` (2) | outside G1 the port returns NaN |
| T6 recurrence and its end | second `while_loop`, no table | `table_order` (2), `table_end` (1) | |
| T7 bisection | the walk stops at the first `limit(i+1) > u`; the same count because the limits never decrease (p >= 0 for mean >= 0; for a negative mean the table has one step) | `tie` (2) | |
| T8 rates | `birth_mean`, `death_mean`, `mean_m` | `birth_rate_order`, `death_rate_order`, `clouds_floor` (2 of 10 each) | |
| T9 single-precision .9 | `_ONE_CLOUD` | `one_cloud_double` (6 of 10) | |
| T10 no clouds yet | `empty` | `empty_by_number`, `empty_tie` (2 of 10 each) | T16 |
| T11 cap | `total > n_u`; `n_u` = length of `u`, 5120 in ICON, 626 to 5120 accepted; an `optimization_barrier` keeps the division by K | `cap_offset` (2 of 10); counts recomputed in two tests | without the barrier XLA's default passes multiply by 1/K and the ceiling turns that rounding into a whole cloud: 7 of 5121 pairs of counts for K = 5120, e.g. 50 births and 5994 deaths (job 11942755; none with the barrier, job 11942976). Beyond 10240 needed numbers both counts can become negative, and a negative count of deaths ADDS clouds (`deep_large`: 100 births and 12000 deaths expected leave -100 and -4073, and 54000 clouds become 57973; 12000 births and 100 deaths expected leave -4737 and -109, and 450 clouds become 0; job 11942976 prints the cells): ICON does this, the port follows. With K numbers the cap leaves at most K - 100 + 625/K births (K - 75 drawn, no deaths): never more than ICON's 5020, and never more than K - 100 for K > 625; below that births would find no number, hence the lower bound 626 (test `test_every_capped_birth_has_a_number`) |
| T12 flux of each cloud | `lax.scan` over all numbers with masks, in the order of k | `first_flux`, `flux_order`, `cap_no_negative` (6 of 10 each) | a masked sum would add in another order |
| T13 cloud number | the difference goes through float32, and so do the two counts in the output (:273-274) | `number_order` (6 of 10); beyond 2^24: below | |
| T14 clips | `fmax_gf10(0.0, x)`, `number <= eps` | `number_tie` (6 of 10), `max_zero_sign` (4 of 6) | |
| T15 diagnostics | `cell_clouds`, `mass_flux` | `diag_tie` (2 of 10) | |
| T16 subnormal numbers | none | the 26 cells of `deep_edges` with an ensemble flux of 5e-324 kg/m2/s | XLA on x86 reads them as 0. In a cell with less than 0.9 clouds the port then takes ICON's branch for an empty cell (:124): expected deaths and mean flux per cloud are those of an ensemble without flux, and the drawn deaths, hence the state, can differ (in none of the 26 cells, which have dt = 1 s). The comparison uses that formula for these two diagnostics; state, `mfp`, `clnum` and the seven other diagnostics of these cells are ICON's bit for bit |

T13 beyond 2^24 clouds (not in the bank): job 11942499 runs ICON's compiled routine (library of oracle job 11942232) and the port on 8 cells of 1 m2 with 332701 to 339701 expected deaths, seeds 1000 to 1007 (repeated on ef30c82414 by job 11942976). All 8 cloud numbers and counts are equal. In 4 of them
(seeds 1001, 1003, 1004, 1007) the difference of the counts before any rounding, as job 11942499 prints it, is odd, and without the rounding the number would be one cloud off. Seed 1001 is a test.

G5 at its edge (not in the bank): job 11942976 on ef30c82414 runs ICON's compiled routine and the port on single cells of 1e13 m2 (seed 2024), one process per cell. Expected births and deaths of 1.4e6, 1.655e6 and 1.658e6 each, and 0 births with 3.2e6 deaths: counts, cloud
number and flux equal. 1.661e6 of each, 2e6 of each, 3.4e6 births alone: ICON stops with a segmentation fault (the sum or the reduction overflows and becomes the length of the random sequence), the port gives NaN. 3.4e6 deaths alone: ICON returns a
wrapped integer (-2144080640 deaths), the port NaN.

Cost of one draw: the walk takes about as many steps as the mean, for all cells of a call the largest one. Means up to 1.07e8 are accepted (G1); such a call ends, after about 1e8 steps (not run).

What the port does where ICON is undefined or has a host around it: a Poisson mean outside G1 gives a NaN count, and NaN cloud number and flux (ICON: endless loop, or a table of undefined size); seed -2^31 is
defined (G2: the absolute value is taken in float64); G4: the cell's own numbers are read; no column range; ICON's message about the limit of 5000 clouds (:218) is not printed. counts beyond G5 give NaN too.
Everything is computed in float64 except `FLOAT` of the counts (T13), which is float32 as in ICON; without `jax_enable_x64` the functions refuse. All outputs come back in the type `result_type(number, flux, 0.0)` of
the state: float32 if both parts are float32, float64 if both are integers. The whole counts of the hard form are constants for the gradient.

## The smooth default (stage C)

**The count.** At a fixed uniform number u, ICON's count jumps from n to n + 1 where the distribution function P(N <= n; mean) passes u, and is constant in between. `icon_poisson(mean, u, width)` replaces each jump by a C2 step
S (`smoothstep_quintic`) centred on it, over w_n = `width` * min(P(n), P(n + 1)) in u, so neighbouring steps never overlap (`width` <= 1). Because S(-x) = 1 - S(x) about the jump, what a step adds below it, it takes away above it. Hence for every `width`:
- averaged over u, whole number n gets exactly the weight P(n): the mean of the count is `mean` and the mean of its derivative is 1 (for mean > 0);
- the variance is mean - 0.108 `width` * sum over n of min(P(n), P(n + 1)); 0.108 = integral of S (1 - S) over the step = 1/2 - integral of S^2 = 0.10823; the sum is about `mean` far below 1 and tends to 1 for large means;
- the count never decreases with the mean.
These are identities in real numbers. The uniform numbers are not: the largest one of ICON's generator is 1 - 4.7e-10, so for an expected count below 3.1e-10 every draw and its derivative are 0 (for one below 1e-16 whatever u is). The smooth count has no step at the two ends of ICON's table. The last count is the one behind which the probability falls below 1e-16; without this rule the largest u below 1 would give up to one cloud more than ICON. For a mean above 300 the table begins at the first count
with a probability of at least exp(-300): u = 0 (seed 0 gives nothing else) gives that count as in ICON, a whole number that jumps with the mean, with the derivative 0.
The minimum is rounded where the two probabilities are equal (`min_rel`, relative width 0.01), which keeps it C1 and below both. The derivative is a custom rule on the table: at a fixed count i, d P(N < i)/d mean = -P(i - 1), d P(i)/d mean = P(i - 1) - P(i) (for a table that starts at a count m above 0, whose sum leaves out what is below, P(m - 1) - P(i - 1) in place of the first);
the loops that find i are not differentiated. This count is public for the shallow scheme; with two arguments `icon_poisson` stays ICON's whole count.

**Between whole numbers.** n + r clouds stand for the mean of ICON's results for n clouds (weight 1 - r) and n + 1 clouds (weight r) (`core.smooth.blend_integer_index`), in the births, in the deaths and in the clouds x = number * area that are in the cell at the start of the step; the two
neighbours of x carry the cell's flux per cloud. Everything ICON tests on a number of clouds (T9 to T11, T13, T14) is therefore evaluated at whole numbers, as in ICON, and enters the default without a smoothing of its own.
From a whole number of clouds (without a flux if there is none, as ICON leaves its cells) and with a bulk flux above 0, one step averaged over u(1) and u(50) is ICON's expected step, value and derivative with respect to the bulk flux, up to the clip of the flux (S8 below).

Two simpler forms were measured and rejected (4000 cells, 0.1 expected clouds, before the vote): the smooth count with ICON's thresholds of 0.9 clouds on parts of clouds gave 2.6 times the expected clouds and 0.70 of the bulk flux (job 11943196); a threshold at 0 clouds instead gave 1.37 and
1.59 (job 11943257). ICON: 1.07 and 1.09.

| switch (ICON lines) | ICON | default | width field, default | largest recorded gap, this width alone |
|---|---|---|---|---|
| S1: births (:171, T4 to T7) | whole count | n + r | `count_width` 1 | 0.495 clouds (`deep_evolve`), 1.45 above the cap (`deep_large`); 3270 in one cell, see below |
| S2: deaths (:177) | whole count | n + r | `count_width` | 0.498 clouds (`deep_evolve`), 1.32 above the cap; 524 in one cell, see below |
| S3: cap, CEILING, negative counts, choice of the numbers, FLOAT (:207-249; T11 to T13) | on whole counts | mean of ICON's results at the neighbouring whole counts | `count_width` | cloud number 0.933, flux 2.775 mean clouds (state after the step, below the cap); 2738 and 2685 in that cell |
| S4: cell without clouds: number < 0.9 and flux = 0 (:124-137, T10) | bulk ensemble or own ensemble | x = m + r clouds: tested at m and m + 1 | `count_width` | 0.1 of the mean flux per cloud, and the full value where ICON divides a flux by 1e-10 clouds (`deep_edges`) |
| S5: flux removed at or below 0.9 clouds (:256, :317, T14) | 0 or all | as above; the flux of x < 0.01 clouds fades with a C1 step over 0 to 0.01 clouds. With whole counts: step over 0.9 to 0.91 clouds | `count_width`; `comparison_rel_width` 0.01 | 1.07 mean clouds = the whole flux of the cell, for either width |
| S6: number below 0.1 clouds is not counted in `clnum` (:267, T15) | 0 or the number | the number. With whole counts: C1 step over 0.09 to 0.1 | `count_width`; `comparison_rel_width` | 0.1 clouds, for either width |
| S7: max(number*area, 1e-10) (:141, T8) | hard | `max_rel`, band 1 -+ 0.01 around 1e-10 clouds | `limiter_rel_width` 0.01 | 0.25 % of the mean flux per cloud |
| S8: max(flux, 0) (:251, :259, :320) | hard | C1, exact from 0.01 mean clouds on, never above ICON | `positive_part_rel_width` 0.01 | 0.00147 mean clouds |
| S9: max(number, 0) (:250, :314) | hard | deep cells: at whole numbers. Other cells: C1, exact from 0.01 clouds on | `count_width`; `positive_part_rel_width` | 0.00147 clouds |

Gaps are in clouds per cell and in units of a mean cloud (2e7 kg/s, or 2e7 kg/s / area), per banked deep cell, each width alone and all together, in `tests/atmosphere/icon_stoch_deep_smooth_gaps.json` (`port/smooth_gaps.py`, job 11943725; the same bytes from job 11946171 on 1fb74fdc52).
The largest numbers of clouds (3270 births, 524 deaths, 2738 clouds left) belong to cell 1 of `deep_few_deaths`, 1e13 m2 given with 0.45 clouds and a bulk flux for 24750: ICON takes 0.45 as its own ensemble and lets almost no cloud die, the default takes it as an empty cell with the weight 0.55, whose deaths balance the births; with them the cap takes away more births.
ICON itself never leaves a part of a cloud.

Not smooth at the default, by vote C5 or because it is no switch on state: (1) at a whole number of clouds the result is continuous, but its derivative with respect to the cloud number is the slope towards one of the two neighbours (which one: round-off of number * area). A C1 rounding would set it to 0 there or give up
ICON's value at whole numbers. (2) `floor` and `ceil` act on counts and pick neighbours; their jumps have the weight 0. (3) The guards G1, G5 and "2^31 - 1 clouds or more in the cell" give NaN, and so does a cell less than one cloud below them, whose upper neighbour is beyond (vote E1) (a whole count has no upper neighbour). (4) Without a bulk flux the expected births are 0 and so is their derivative, in every draw. (5) The convection type and the seed are integers.

What it does to the ensemble (`port/ensemble_statistics.py`; one draw: job 11946178; one step: job 11946177, both on 1fb74fdc52; state fed back: jobs 11946180 to 11946183 on 1fb74fdc52; bulk flux 0.02 kg/m2/s, dt 600 s, 4000 cells, steps 201 to 1000, the same random numbers for every arm; "ICON" is the port's hard form in these tables). In units of the expected number of clouds (bulk flux * area / 2e7 kg/s) and of the bulk flux:

| expected clouds (cell) | form | mean number | std of the number | mean flux | std of the flux |
|---|---|---|---|---|---|
| 0.1 (10 km) | ICON | 1.0746 | 3.2822 | 1.0905 | 4.7026 |
| 0.1 (10 km) | default | 1.0765 | 2.9766 | 1.0906 | 4.2409 |
| 0.1 (10 km) | `count_width` 0.1 | 1.0734 | 3.2472 | 1.0877 | 4.6397 |
| 0.1 (10 km) | `count_width` 0.01 | 1.0743 | 3.2784 | 1.0899 | 4.6938 |
| 0.4 (20 km) | ICON | 1.0134 | 1.6177 | 1.0586 | 2.3744 |
| 0.4 (20 km) | default | 1.0147 | 1.4838 | 1.0581 | 2.1321 |
| 0.4 (20 km) | `count_width` 0.1 | 1.0135 | 1.6022 | 1.0586 | 2.3449 |
| 0.4 (20 km) | `count_width` 0.01 | 1.0134 | 1.6161 | 1.0588 | 2.3718 |
| 1 (32 km) | ICON | 0.9624 | 1.0333 | 1.0328 | 1.5381 |
| 1 (32 km) | default | 0.9651 | 0.9644 | 1.0337 | 1.3897 |
| 1 (32 km) | `count_width` 0.1 | 0.9626 | 1.0245 | 1.0326 | 1.5176 |
| 1 (32 km) | `count_width` 0.01 | 0.9625 | 1.0324 | 1.0327 | 1.5361 |
| 2.5 (50 km) | ICON | 0.9613 | 0.6813 | 1.0202 | 0.9945 |
| 2.5 (50 km) | default | 0.9666 | 0.6466 | 1.0254 | 0.9132 |
| 2.5 (50 km) | `count_width` 0.1 | 0.9616 | 0.6764 | 1.0206 | 0.9831 |
| 2.5 (50 km) | `count_width` 0.01 | 0.9613 | 0.6808 | 1.0202 | 0.9933 |

One draw at an expected count of 3: derivative 0 in 22 % of the draws and rms 1.43 for `count_width` 1; 92 % and 4.5 for 0.1; 99 % and 14 for 0.01 (0.01 expected: 99 % and 12 for `count_width` 1). One step from 0, 1, 2, 4 and 25 clouds, averaged over 1000 x 1000 pairs of u(1), u(50): within 0.13 % of ICON's expected values, derivatives with
respect to the bulk flux within 0.6 %, which is the error of that grid; ICON's own derivative is 0 in every draw.

Through 40 steps with the state fed back (`port/ensemble_statistics.py path`, job 11946179 on 1fb74fdc52; 4000 cells from no clouds, bulk flux 0.02 kg/m2/s, six sets of random numbers, +- one standard error), derivative of the ensemble mean with respect to the bulk flux:

| cell | form | d clouds / d bulk flux [m2 s/kg] | d flux / d bulk flux |
|---|---|---|---|
| 20 km | default | 19.17 +- 0.25 | 1.0382 +- 0.0220 |
| 20 km | ICON (slope between 0.01 and 0.03 kg/m2/s) | 19.16 +- 0.32 | 1.0437 +- 0.0201 |
| 50 km | default | 124.84 +- 0.58 | 1.0195 +- 0.0168 |
| 50 km | ICON (slope between 0.01 and 0.03 kg/m2/s) | 123.09 +- 0.43 | 1.0117 +- 0.0056 |

Tests on 0216d93974, after which only RULES.md changed: `tests/atmosphere/test_icon_stoch_deep_smooth.py` and, for the hard limit, `test_icon_stoch_deep_oracle.py`: job 11946336 `81 passed`; with numpy's AVX-512 loops off job 11946337 `81 passed`. `pytest --collect-only tests/atmosphere`
(job 11946342): `12000/12054 tests collected (54 deselected)`, no error. Rule checks of brief section 4 and `tests/unit/test_param_collector.py`: job 11946339, `1 failed, 15697 passed, 4 skipped`; the one failure is `test_no_canonical_formula_reimpl[exner_potential_temperature]`. It names two DCMIP files that this branch does not touch and comes from the branch's base 73fadbb1b3; main has corrected them since (02d0f971c6).
On the tree that `git merge-tree` makes of origin/main 8816cc2c40 and this branch (no conflict; nothing was merged) the same checks and both test files of the scheme: job 11946341, `15848 passed, 4 skipped`, no failure.

| requirement | test |
|---|---|
| hard limit bitwise, on the band cells too | `test_hard_form_bitwise` |
| recorded gap of every switch, cell by cell | `test_default_gap_per_cell_is_the_recorded_one`, `test_every_switch_has_a_recorded_gap` |
| derivative through every switch | `test_check_grads`, `test_every_switch_carries_a_derivative` (it changes when that width is 0), `test_count_derivatives` (second order), `test_default_gradient_is_finite_and_jit_equals_eager_in_every_banked_cell` |
| the two ends of the Poisson table | `test_first_count_of_the_table_has_no_step_below_it`, `test_count_is_within_half_a_cloud_of_icons_at_the_ends_of_the_table`, `test_derivatives_at_the_first_counts_of_a_table_that_starts_above_zero`, `test_slope_in_the_middle_of_the_first_step` |
| what the count means | `test_average_count_and_average_derivative_are_those_of_a_poisson_count`, `test_parts_of_the_count_are_the_poisson_probabilities` |
| between whole numbers | `test_between_whole_numbers_the_step_is_the_mean_of_icons_steps` (eight calls of the hard form weighted by hand), `test_cap_sets_in_smoothly`, `test_whole_counts_through_the_smooth_code_are_icons` (more than 700 banked cells), `test_whole_number_of_clouds` |
| derivatives finite for inputs from 0.1 down to 1e-307 | `test_derivatives_are_finite_down_to_the_smallest_numbers` |
| undefined input | `test_undefined_input_gives_nan_in_its_cell_only`, `test_cap_beyond_4_byte_integers_gives_nan`, `test_more_clouds_than_an_int32_gives_nan`, `test_count_without_a_mean_and_its_limits` |

One changed operation at a time in a private copy of 0216d93974, whole smooth test file (`mutsm_job.sh` in the log directory); all 22 are caught:

| change | failing tests |
|---|---|
| the steps of the count are not centred on ICON's jump | 17 of 63 (job 11946343): `test_default_gap_per_cell_is_the_recorded_one`, `test_average_count_and_average_derivative_are_those_of_a_poisson_count`, `test_derivatives_at_the_first_counts_of_a_table_that_starts_above_zero`, `test_count_is_within_half_a_cloud_of_icons_at_the_ends_of_the_table`, `test_slope_in_the_middle_of_the_first_step`, `test_parts_of_the_count_are_the_poisson_probabilities` |
| width of a step from the upper probability, not from the smaller one | 16 of 63 (job 11946344): `test_default_gap_per_cell_is_the_recorded_one`, `test_average_count_and_average_derivative_are_those_of_a_poisson_count`, `test_count_without_a_mean_and_its_limits`, `test_first_count_of_the_table_has_no_step_below_it`, `test_derivatives_at_the_first_counts_of_a_table_that_starts_above_zero`, `test_parts_of_the_count_are_the_poisson_probabilities`, `test_derivatives_are_finite_down_to_the_smallest_numbers` |
| derivative rule: P(i) in place of P(i - 1) | 15 of 63 (job 11946345): `test_average_count_and_average_derivative_are_those_of_a_poisson_count`, `test_derivatives_at_the_first_counts_of_a_table_that_starts_above_zero`, `test_slope_in_the_middle_of_the_first_step`, `test_count_derivatives`, `test_parts_of_the_count_are_the_poisson_probabilities`, `test_check_grads` |
| derivative rule: d P(i) without its second term | 18 of 63 (job 11946346): `test_average_count_and_average_derivative_are_those_of_a_poisson_count`, `test_derivatives_at_the_first_counts_of_a_table_that_starts_above_zero`, `test_count_derivatives`, `test_parts_of_the_count_are_the_poisson_probabilities`, `test_check_grads` |
| both neighbours of the cloud number get the whole flux | 7 of 63 (job 11946347): `test_default_gap_per_cell_is_the_recorded_one`, `test_between_whole_numbers_the_step_is_the_mean_of_icons_steps`, `test_whole_counts_through_the_smooth_code_are_icons`, `test_every_switch_carries_a_derivative` |
| no cap | 7 of 63 (job 11946348): `test_default_gap_per_cell_is_the_recorded_one`, `test_between_whole_numbers_the_step_is_the_mean_of_icons_steps`, `test_whole_counts_through_the_smooth_code_are_icons`, `test_cap_sets_in_smoothly`, `test_cap_beyond_4_byte_integers_gives_nan` |
| a negative number of deaths adds flux | 2 of 63 (job 11946349): `test_default_gap_per_cell_is_the_recorded_one` |
| a negative number of births removes flux | 4 of 63 (job 11946352): `test_default_gap_per_cell_is_the_recorded_one`, `test_between_whole_numbers_the_step_is_the_mean_of_icons_steps`, `test_whole_counts_through_the_smooth_code_are_icons` |
| the first dying cloud is skipped | 9 of 63 (job 11946354): `test_default_gap_per_cell_is_the_recorded_one`, `test_between_whole_numbers_the_step_is_the_mean_of_icons_steps`, `test_whole_counts_through_the_smooth_code_are_icons` |
| the flux fades over 0.02 clouds | 1 of 63 (job 11946356): `test_default_gap_per_cell_is_the_recorded_one` |
| a whole count is averaged with its upper neighbour (weight 0) | 1 of 63 (job 11946358): `test_cap_beyond_4_byte_integers_gives_nan` |
| no `stop_gradient` on u | 1 of 63 (job 11946360): `test_uniform_numbers_are_constants` |
| no guard at 2^31 - 1 clouds | 1 of 63 (job 11946362): `test_more_clouds_than_an_int32_gives_nan` |
| parts below 0.1 clouds are not counted | 2 of 63 (job 11946364): `test_default_gap_per_cell_is_the_recorded_one` |
| flux per cloud with a plain division (the form before stage D) | 1 of 63 (job 11946367): `test_derivatives_are_finite_down_to_the_smallest_numbers` |
| a step below the first count of the table (the form before stage D) | 2 of 63 (job 11946369): `test_first_count_of_the_table_has_no_step_below_it` |
| a step above the last count of the table (the form before stage D) | 2 of 63 (job 11946371): `test_count_is_within_half_a_cloud_of_icons_at_the_ends_of_the_table`, `test_derivatives_are_finite_down_to_the_smallest_numbers` |
| derivative rule: without the probability just below the first count of the table (the form before round 2) | 2 of 63 (job 11946373): `test_derivatives_at_the_first_counts_of_a_table_that_starts_above_zero` |
| the same probability held constant in the second derivative | 2 of 63 (job 11946374): `test_derivatives_at_the_first_counts_of_a_table_that_starts_above_zero` |
| its derivative without the probability two below the first count | 1 of 63 (job 11946375): `test_derivatives_at_the_first_counts_of_a_table_that_starts_above_zero` |
| the step of the count with a plain division (the form before stage D) | 2 of 63 (job 11946376): `test_derivatives_at_the_first_counts_of_a_table_that_starts_above_zero` |
| both neighbours get the expected deaths of the lower one | 8 of 63 (job 11946377): `test_default_gap_per_cell_is_the_recorded_one`, `test_between_whole_numbers_the_step_is_the_mean_of_icons_steps`, `test_whole_counts_through_the_smooth_code_are_icons`, `test_whole_number_of_clouds` |

## UNCOVERED

`banked/coverage.txt` (gcov, lines and branches; the generated code of declarations and ALLOCATE counts as branches there). Of the ported routines the fixtures never reach:
- `deep_stoch_sde` :293-294 and :308, the cap and the decay loop of cells that are not deep. Unreachable: the death rate is 0 there, so the count is 0. The port has no code for them. (If :293 were reached, :304-310 would read rn_u up to index 5220 of 5120.)
- `poisson_distr_array` :263, the message "you have to increase n_alloc". Not reached by any mean of the fixtures, among them the 2000 of `poisson_sweep`; not proved unreachable for every mean.
- the native-generator arms :124, :151-157, :185, :219, :256-258 of the generator: not applicable. `initialize` is never called without `itype`.

## Votes

Stage A design (prompts `voteA_codex.md`, `voteA_glm.md` and answers in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_stoch_deep_sde/`; codex job 11941964). A = the proposal.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| A1 one row for each of the ten routines, the three noise routines "not applicable" | A | A | A | A |
| A2 the three files whole and unmodified, five stub modules without arithmetic | A | A | A | A |
| A3 the two constants from ICON's `sucumf`, one case with other values | A | A | A | A |
| A4 bank the uniforms with every case; control build that hands them out in place of the generator | A | A, with the values really read when the cap leaves too few | A, with a guard against such reads | A with G4: that case is banked only where the numbers read are the cell's own stream |
| A5 bank the nine extra diagnostics; same results without them | A | A | A | A |
| A6 controls: coverage, preset locals, r8, r8 with `.9_4` | A | A | A, plus bounds checking; the r8k control speaks for the tested inputs only | A plus `-fcheck=bounds` |
| A7 list of scheme cases | A | A, evolve below the cap | add the exact cap transitions, dt = 0 and tell negative counts from zero | A with codex's additions (`deep_cap`, `deep_dt0`, the count of negative values in the log) and GLM's `deep_few_deaths` |
| A8 list of generator cases | A | A | A, undefined elements marked | A, marked with -999 |
| A9 list of Poisson cases | A | A, 300 exactly | A, 300 and both neighbours | A (300 and both neighbours are in) |
| A10 inputs left out where ICON is undefined | A | A | the bound is `INT(20*(mu+1)) < 1`, not mean <= -1 | A with codex's bound (G1) |
| A11 UNCOVERED list | A | A | the allocation message is "not reached", not "unreachable" | A with codex's wording |
| A12 `mfp`, `clnum` of cells that are not deep: preset to -999, checked, banked | A | A | the preset is no ICON requirement: store a filler | A; the harness writes the filler itself after the call and claims nothing about the compiler |
| A13 file names, at most about 3 MB | A | A | A | A |

Settled together with the check of the harness (prompts `reviewA_codex.md`, `reviewA_glm1.md`; codex job 11942089, answer `reviewA_codex.out`; GLM `reviewA_glm1.answer.txt`):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| B1 capped births with few deaths only behind a cell with the same seed that generated enough uniforms; the harness refuses any other | A | A | A | A |
| B2 undefined output is overwritten with -999 after the call | A | A | A, in every path of the harness | A, done inside the call itself |
| B3 settings: numpy seeds 101 to 110; dt 600 s, 1 s, 900 s, 0; numbers of cells as in the table; ties at the quantiles 1e-4, 0.1, 0.5, 0.9, 0.9999 of seven means; `deep_cap` takes the middle one of the means on a grid of 2401 points within 6 sqrt(n) that give the wanted count; planted change of a uniform (then 1e-12) | A | A | A, plus the exact bound of G1 and a check of the first index read with negative births | A plus both; the planted change is now a factor 0.5, so that it cannot be lost in rounding |
| B4 `-fcheck=bounds` together with the preset locals; r8 is `-fdefault-real-8` alone | A | A | A | A |
| C1 planted change of a uniform: factor 0.5 on the first flux draw of a cell with births and of one with a negative number of births; the element before it must change nothing | A | A | A | A |
| C2 generator output beyond `nmaxstreams` is checked to be untouched, not overwritten; stop unless `NMaxStreams0` is 5120 | A | A | A | A |
| C3 seed -2^31 stays out | A | A | A | A |

(C1 to C3: second round of the check, `reviewA2_codex.out` and `reviewA2_glm.answer.txt`.)

Stage B, hard port (prompts `voteB_codex.md`, `voteB_glm.md`, codex job 11942454 `voteB_codex.out`, GLM `voteB_glm.answer.txt`):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| B1 one module for generator, Poisson draw and closure | A | A | A | A |
| B2 `u[..., K]`, the cap follows K | A | A, K > 5120 refused | A | A, then C1 |
| B3 no column range | A | A | A | A |
| B4 `mfp`, `clnum` 0 where not deep | A | A | A | A |
| B5 G4: the cell's own numbers | A | A | A | A |
| B6 the clouds are added one by one with `lax.scan` | A | A | A | A |
| B7 a walk up the table instead of table and bisection; no code for the branch mean < 300 | A | A | A | A |
| B8 NaN outside G1 | A | A | A | A |
| B9 float64, refusal without x64, result in the type of the state | A | A, refusal also in the uniform functions | integers and float32 parameters must not change the result | A with both |
| B10 NINT from `smooth_round(x, 0)`; seed -2^31 defined | A | A | A | A |
| B11 counts constant for the gradient in this stage | A | A | A | A |
| B12 no code against XLA's flush of subnormal numbers | A | A | check these cells too | codex's form (T16) |
| B13 two config fields, the rest module constants | A | A | A | A |
| B14 NaN for a masked-out block | A | A | A | A |
| B15 no message at the cap | A | A | A | A |
| B16 tests as listed in the prompt, all comparisons exact | A | A | default flags for all Poisson cases, exact cap counts | A with both |
| C1 `u` holds 626 to 5120 numbers per cell, else an error (first 101; codex found the lower bound, T11) | A | A | A | A |
| C2 outputs in the type `result_type(number, flux, 0.0)` | A | A | A, test all-integer states | A with the test |
| C3 the two diagnostics of T16 are compared with the formula of an ensemble without flux | A | A | A, say that the state can differ too | A with codex's words |
| C4 single-precision `FLOAT`, test with ICON's numbers for seed 1001 | A | A | A | A |
| C5 a seed that is not an integer is not refused | A | A | A | A |
| C6 numbers used in the tests: exact comparisons only; bad Poisson means nan, +-inf, -0.951, -1, 1.08e8; pairs of births and deaths for G5 as listed in the test; `u` of 626, 700 and 5120 numbers; cells of 1, 1e10, 1e11, 1e12 m2; bulk flux 0.1 and 0.06 kg/m2/s for the cap; the exact number of arrays each mutant changes | A | A | A | A |
| C7 float output counts; the formula of C3 for deep cells only; test at 1e-9 clouds per m2; the barrier in the cap | A | A | A | A |
| C8 counts whose cap overflows ICON's 4-byte integers (G5) give NaN | A | A (its proposal) | A | A |

(C1 to C8 of stage B, other items than stage A's C1 to C3: GLM `reviewB8_glm.answer.txt`, codex job 11942977 `reviewB8_codex.out`, on ef30c82414.)

Stage C, smooth default (prompts `voteC_codex.md`, `voteC_glm.md` on b1fe3adefc; codex job 11943381 `voteC_codex.out`; GLM `voteC_glm.answer.txt`):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| C1 smooth count: C2 steps centred on ICON's jumps, width a part of min(P(n), P(n+1)). Not: straight-through, one-sided steps, interpolated distribution function | A | A | A | A |
| C2 default `count_width` 1.0; allowed 0 and (0, 1]. Not 0.1 or 0.01 | A | A | A | A |
| C3 that minimum rounded with the fixed relative width 0.01 (module constant) | A | A | A | A |
| C4 counts between whole numbers = mean of ICON's results for the two whole ones | A | A | A | A |
| C5 the same for the clouds in the cell; the kink of the derivative at whole numbers stays and is documented | A | A | A, with the convention of the derivative | A |
| C6 the other three widths 0.01, one-sided at ICON's thresholds, `max_rel` for the floor | A | A | A | A |
| C7 with `count_width` 0 the test for a cell without clouds stays hard | A | A | document both comparisons with 0.9 | A, both in the switch table |
| C8 names; `icon_poisson(mean, u, width=0.0)` | A | A | A | A |
| C9 `stop_gradient` on u | A | A | A | A |
| C10 all six fields "excluded" in `__param_spec__` | A | A | A | A |
| C11 banked case `deep_bands` | A | A | A | A |
| C12 gap table: six outputs, each width alone and all, above 1e-12 | A | A | A | A |
| C13 committed script for the ensemble statistics | A | A | A | A |

Findings of the voters on that commit: codex, BUG: ICON's test below 0.1 clouds was applied to parts of clouds in `cell_clouds`: fixed, parts are counted. codex, BUG: "ICON's expected step for every output" does not hold in the band of the flux clip, nor the derivative without a bulk flux, nor does every draw contribute above a
mean of 10: texts corrected. codex, RISK: a C1 interpolation through the whole numbers exists (cubic Hermite), but is no mean of two results and can leave their range: noted. GLM, BUG: a NaN count or state reaches an integer conversion: refuted, the weight of the mean is NaN too (`test_undefined_input_gives_nan_in_its_cell_only`,
`test_cap_beyond_4_byte_integers_gives_nan`). GLM, BUG: the docstring still said "hard form only": rewritten. GLM, RISK: spiky derivatives at small means: numbers in the docstring.

Second vote, on cc17e9849b (prompts `voteC2_codex.md`, `voteC2_glm.md`; codex job 11943948 `voteC2_codex_round1.out`: FIX; GLM `voteC2_glm.answer.txt`: SHIP):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| D1 a cell with 2^31 - 1 clouds or more gives NaN at `count_width` > 0 (index of the lower whole number is int32) | A | A | A | A |
| D2 `cell_clouds` counts parts of clouds at `count_width` > 0 | A | A | A | A |
| D3a gaps: 1e-6 relative, 1e-12 absolute, entries above 1e-12; each switch above 1e-6 in at least 8 cells of `deep_bands` | A | A | A | A |
| D3b averages over 200000 u, means 0.1 to 400, widths 1 and 0.1: count 1e-4, derivative 5e-3, variance 1e-3, at most 0.5 from ICON's count, share of draws between whole counts 0.2 to 1.5 width * min(mean, 1) | A | A | A | A |
| D3c weights of the whole numbers 0 to 7 (mean 2.3, widths 1 and 0.3): 1e-5, derivative 1e-3 | A | A | A | A |
| D3d second-order `check_grads` of the count, step 1e-4, jax's tolerance, means 0.5, 7, 310, three u on each side of the jumps | A | A | A, assert that there are three | A with codex's assertion |
| D3e eight hard steps weighted by hand: 1e-9, six cells | A | A | A | A |
| D3f whole counts through the smooth code: 1e-9; cells without a cloud but with a flux left out | A | A | A | A |
| D3g continuity at 3 clouds: 1e-7 at a distance of 1e-9 | A | A | A | A |
| D3h `check_grads` through every switch: step 1e-7, 1e-6 absolute, 1e-4 relative; the derivative changes by more than 1e-3 of its size without the width | A | A | A | A, now for all eleven outputs |
| D3i jit against eager 1e-11 relative, 1e-14 absolute; finite gradients in every banked deep cell | A | A | A, each output by itself | A with codex's form |
| D4 one-operation changes of the smooth form | A | A | A, one more for guard G5 | A with codex's addition |
| D5 "within 0.6 %", "8 to 10 % lower" | A | A, with the bulk flux | A, with the four cloud numbers and the bulk flux | A with both |

| finding | by | what was done |
|---|---|---|
| BUG: at a whole count the upper neighbour, weight 0, can be beyond G5, and 0 * NaN gives NaN | codex | confirmed (its example is not at the bound; the last defined count for 2048 numbers and as many deaths is 1049550): a whole count has no upper neighbour; test |
| RISK: "ICON's expected step" does not hold for a cell without a cloud but with a flux | codex | said in the docstring and above |
| RISK: gradients of the sum of the outputs could hide errors that cancel | codex | each output by itself |
| NIT: comment of `cell_clouds`, three draws per side, conditions of the closed-loop numbers | codex, GLM | corrected |
| RISK: the cap stays hard on traced counts and jumps by a cloud | GLM | refuted: it is evaluated at the whole neighbours only, the default goes linearly from one result to the other; `test_cap_sets_in_smoothly` |
| RISK: NaN converted to int32 is backend dependent | GLM | refuted: the weight of the mean is NaN as well, so the result is NaN whatever is looked up |
| RISK: a mean near 1.07e8 takes about 1e8 steps of the loop | GLM | as in stage B: "Cost of one draw" |
| NIT: the constant of the variance formula had a factor 2 too much in a test docstring | GLM | corrected, here too |

Third look, on 8cf7d20b16 (`reviewC3_codex.md`, `voteE1_codex.md`, `reviewC3_glm.md`; codex jobs 11944452 and 11944495; GLM `reviewC3_glm.answer.txt`). codex, BUG: a cell with a whole number m of clouds whose neighbour m + 1 is beyond guard G5 gives NaN where ICON is still defined (1049550 clouds and as many births in one step with 2048
random numbers). It holds; vote E1: keep it, it is in the docstring. The neighbour is needed there, since the derivative with respect to the cloud number at a whole number is the difference to it; replacing it would set this derivative to 0 without notice.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| E1 keep and document NaN less than one cloud below G1, G5 and 2^31 - 1 clouds | A | replace the neighbour by m where its result is NaN | A | A (2 of 3) |

codex, NIT: the comment of `cell_clouds` was wrong for whole counts with a smooth cut: corrected. GLM: FIX, because of E1 (outvoted). GLM, RISK: the test at guard G5 compares whole counts
only because u = 0.5: refuted, the test puts given whole counts in place of the Poisson draw. GLM, NIT: "less than one cloud away from these bounds" is "below" them: corrected.

Last vote, on c109bf50e2 (`voteF_codex.md`, `voteF_glm.md`; codex job 11944861: FIX because of F1; GLM `voteF_glm.answer.txt`: SHIP). With F1 corrected, on 2827a7d562, codex job 11945020 (`reviewC4_codex.out`): SHIP. GLM's SHIP is on c109bf50e2; after it only that assertion changed, as its own remark asks.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| F1 `test_cap_sets_in_smoothly`: births 4990 to 4992 in steps of 0.01, 29 deaths; no step above 1.01 times the mean step + 1e-9 | A | A, "its half" is not what the code does | each half by its own difference | each half by itself |
| F2 undefined input: the untouched cell to 1e-12 relative; `cell_clouds` = number * area to 1e-15 relative | A | A | A | A |
| F3 cells of `deep_bands` found by their inputs within 1e-4 relative; more than 700 whole-count cells compared | A | A | A | A |
| F4 guard G5: 1049545 to 1049554 births and as many deaths with 2048 numbers, undefined from 1049551 on; 1.6e6 and 3.319e6 + 0.5 births, 1.6e6 deaths, 5120 numbers | A | A | A | A |
| F5 MINSTD seed 20261224, area 2^31 m2, the cells written out in the tests | A | A | A | A |

Stage D (H1 to H7 are called G1 to G7 in the prompts; `reviewD1_codex.md` on d1e72d4be2 with H1 to H3 and `reviewD1_glm.md` with H1 to H4 on the code of 9454589eaa; codex job 11945390 `reviewD1_codex.out`; GLM `reviewD1_glm.answer.txt`; H4 of codex, H5 and H6: `reviewD2_codex.md`, `reviewD2_glm.md` on 16e3eb6c0a, codex job 11946028 `reviewD2_codex.out`, GLM `reviewD2_glm.answer.txt`; H7: `reviewD3_codex.md` on 1484d076b1, codex job 11946316 `reviewD3_codex.out`, `reviewD3_glm.md` with the code of 0216d93974, GLM `reviewD3_glm.answer.txt`):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| H1 both divisions of the smooth form through `core.smooth.stable_div`, the one of the count only inside its band (alternative: document the NaN below 1e-154) | A | A | A | A; the mask of the count's step is again the simple one, see H5 to H7 |
| H2 test of it: 10^-1 to 10^-307 in steps of 10^-3 for bulk flux, number and ensemble flux in six cells; count at u = 0, 0.3, 1 - 2^-53; forward and reverse; finite | A | A, and a known slope at a small mean, zeros at u = 0 and 0.3 | A | A with GLM's additions |
| H3 settings no earlier vote names. Derivative test of the count: 97 uniforms from 0.02 to 0.98, "rising part" within 0.4 of the middle between two counts. "Whole number of clouds": within 1e-9 of an integer. `ensemble_statistics.py`: keys 3 and 5, 4000 cells, 1000 steps of 600 s, 200 of them spin-up, bulk flux 0.02 kg/m2/s, 626 uniforms, 1000 x 1000 pairs, counts below 80, 400000 uniforms for one draw; `path`: key 7, six sets of numbers, 40 steps, cells of 4e8 and 2.5e9 m2, ICON's slope between 0.01 and 0.03 kg/m2/s | A | A | A | A |
| H4 no step below the first count of the table for a mean above 300 (alternative: keep the half step at u = 0 and correct its derivative); test at means 301, 500, 1000 and at a mean larger by 1e-7 | A | A | A, with the right derivative (H7) | A |
| H5 no step above the last count of the table (alternative: document up to one cloud more than ICON for the last 1e-15 of u); test: 200 means from 1e-3 to 1e4, u = 1 - k 2^-53 and k 2^-53, k = 1, 2, 4, 8, within 0.5 of ICON's count; slope of the first step at u = exp(-mean), means 1e-1 to 1e-9: 1.875 / mean to 1e-6 | A | A | A | A |
| H6 the step of the count divides plainly, as before stage D: after H5 a change of that line alone was seen by no test | A | A | A | A; replaced by H7 |
| H7 for a mean above 300 the derivative counts the probability just below the first count of the table (alternative: document it; only a u of about exp(-300) sees it); the step divides through `stable_div`, for the second derivative there; test at means 301 (m = 1) and 310 (m = 2), u = 0.75, 1.2 and 100 times P(m): count m, m + 1, m + 1, slopes above 0.1, `check_grads` of order 2 with step 1e-4 | A | A | A, test a table that starts at 2 too | A with codex's test |

UNASKED: none known. There is no tolerance in stages A and B: every comparison is exact.

## Review record

Check of the harness at the end of stage A (prompts and answers in the log directory named above).

codex on eeaa353a59 (job 11942089, `reviewA_codex.out`): FIX. All findings held:

| finding | what was done |
|---|---|
| BUG: G1 was wrong at its bound: at mean -0.95 the table size is 1, not 0; and means above 1.07e8 overflow it | G1 rewritten; mean -0.95 added to `poisson_grid` |
| BUG: with a negative number of births the first death reads the uniform before u(101); RULES.md said the flux draws start at u(101) | text on the random numbers and T12 corrected; the harness did it right (it runs ICON); new control on the index, see planted failures |
| RISK: the filler for undefined output was written while banking, not in the replay and time-sequence comparisons | moved into the call, so every path has it |
| RISK: no guard against more than 5120 streams in `initialize` | G3 |
| RISK: the planted change of a uniform did not check which cell changed | the new control names the cell |
| NIT: G1 said that the closure gives no negative mean, `deep_edges` has one | wording |

GLM, two requests on the same commit: RULES.md and the ICON source, SHIP (`reviewA_glm1.answer.txt`); harness code, FIX (`reviewA_glm2.answer.txt`):

| finding | what was done |
|---|---|
| RISK: `extra_3d` of cells that are not deep is unset memory | refuted: ICON writes it there too, `mo_stoch_deep.f90:342-350`; the extract given to GLM ended at line 335. The check build (locals preset) is bitwise |
| NIT: G1 at the bound; the area is missing in the death mean of the first paragraph | corrected |
| RISK: uniforms beyond `nmaxstreams` were overwritten without checking that ICON left them alone | now checked, not overwritten |
| RISK: buffers assume 5120 streams | now checked |
| RISK: seed -2^31 is missing | not added: `ABS(-2^31)` is an integer overflow, undefined in Fortran (guard G2, vote A10, 3 of 3) |
| NIT: about 19 %, not 25 %, of the cells of `mixed` are not deep | no share is claimed; the log line `reach` gives the numbers |
| NIT: `cap` ends in an IndexError when no mean on the grid gives the count | kept: the job then fails, as it should |

Second round, both on c177b344d9. GLM (`reviewA2_glm.answer.txt`): SHIP. codex (job 11942199, `reviewA2_codex.out`): FIX; all its findings held and concern RULES.md, except the third row:

| finding | by | what was done |
|---|---|---|
| BUG: upper bound of G1: a mean of 1.07e8 still fits, the bound is 2^31/20 - 1 | codex, GLM (NIT) | corrected |
| BUG: T11 said "counts below 2^24"; 4e6 births already overflow the 4-byte integer of `CEILING` | codex | guard G5 |
| RISK: the check that the generator leaves its state untouched began at the array size, not at `nmaxstreams` | codex | begins at `nmaxstreams`; new bank (only its manifest changed) |
| BUG: the handoff said that only the generator needs double precision; the Poisson table fails too in single precision | codex | handoff, point 6 |
| NIT: sign of the two diagnostics in T12 | codex | added |
| RISK: `run planted ... \| grep -v ... \|\| fail` would hide a failure without `pipefail` | GLM | refuted: the script starts with `set -euo pipefail` (line 23) |

Third round, both on 9f3838c048: codex SHIP (job 11942258, `reviewA3_codex.out`), GLM SHIP (`reviewA3_glm.answer.txt`). One NIT from both, corrected afterwards: point 6 of the handoff said that the
single-precision table "never ends"; its stopping test (:269-275) is never met and ICON runs past the end of the table.

Check of the hard port, stage B, first round on dc80226a55: codex FIX (job 11942454), GLM FIX.

| finding | by | what was done |
|---|---|---|
| BUG: with an integer state the outputs were cut to integers | codex | type rule C2, test |
| BUG: float32 parameters gave a float32 denominator; float32 generator state was not promoted; the uniform functions had no refusal without x64 | codex, GLM | all promoted, refusal, tests |
| BUG: `FLOAT` of :249 rounds beyond 2^24 clouds | codex | cast, T13; confirmed with ICON's compiled routine |
| RISK: cells with a subnormal flux were not compared | codex | T16 |
| RISK: default-flag test covered one Poisson case, the cap test accepted zero counts | codex | all cases; counts recomputed |
| RISK: `jnp.vectorize` builds one loop per cell | GLM | refuted: 2 loops for 1, 1000 and 100000 cells (job 11942633) |
| RISK: a `u` longer than 5120 raised the cap above ICON's | GLM | refused (C1) |
| RISK: `u` padded with NaN gives NaN where numbers are read | GLM | that is what the padding is for; the docstring says that every element must hold a number |
| NIT: operand order of `MAX(number*area, 1e-10)` | GLM | refuted with `banked/minmax_sites.txt`: `x > 1e-10 ? x : 1e-10` there, `0 > x ? 0 : x` at the five others |
| NIT: docstrings (first dying cloud after the cap, subnormal numbers, bound of G1, length of the result) | codex, GLM | corrected |
| NIT: a subnormal cloud number or bulk flux could differ too | GLM | no fixture has one; same cause as T16 |

Later rounds, findings and answers (codex round 2 on 433f39be4c, job 11942634; round 3 on 053489a511, job 11942669; round 4 on bc92d6f0f3, job 11942702; round 5 on bafb753c91, job 11942746: SHIP with one risk, which was confirmed; round 6 on e6ae606d84, job 11942849:
FIX, RULES.md only; round 7 on 89e6efafa6, job 11942891: FIX; round 8 on ef30c82414, job 11942977: SHIP with one risk about a test, settled in
bee3f1e64f). GLM round 2 on 2a048c3261 (`reviewB6_glm.answer.txt`): FIX, one finding; round 3 on ef30c82414 (`reviewB8_glm.answer.txt`): SHIP, three remarks.

| finding | by | what was done |
|---|---|---|
| BUG: the counts in the output are `FLOAT` too (:273-274) | codex 2 | rounded; confirmed with ICON's routine (seed 1001: -21034396, drawn and capped -21034395) |
| RISK: the formula for the two diagnostics of T16 replaced ICON's values in cells that are not deep | codex 2 | deep cells only |
| NIT: the test of float32 parameters could not fail with dt = 0 | codex 2 | dt = 600 s, expected births compared |
| BUG: with a short `u` the cap can leave births without a number | codex 3 | T11: at least 626 numbers; test over 0 to 3 K births |
| BUG: that test of float32 parameters then ran outside G1 and compared NaN with NaN | codex 4 | 1e-9 clouds per m2, outputs must be finite; an all-integer state is tested |
| RISK: a subnormal flux can change the drawn deaths too | codex 4 | said in T16 and in the docstring |
| RISK: default flags change the division in the cap | codex 5 | confirmed and closed with a barrier (T11), test under the flags of the test process |
| NIT: RULES.md was not up to date | codex 5 | this text |
| BUG: five statements of the new RULES.md (bound and origin of the differences under default flags, "everything in float64", type of the state, which job shows the odd differences, what was timed) | codex 6 | corrected; job 11942874 measured the differences per output |
| BUG: beyond G5 the port returned exact arithmetic where ICON's 4-byte integer overflows | GLM 2 | NaN, as outside G1 (vote C8), test on both sides |
| BUG: G5 named the sum of births and deaths, the port tested each reduction alone (2e6 births and 2e6 deaths gave numbers) | codex 7 | G5 written with the integers of the source; the sum of the capped counts (:217) overflows as well and is now part of the guard; confirmed with ICON's routine ("G5 at its edge") |
| NIT: a scalar `u` gave an IndexError; "else float64" was wrong for mixed types | codex 7 | corrected |
| RISK: a mean near the upper bound of G1 (1.07e8) makes the walk take about 1e8 steps and looks like a hang; NIT: ICON's cap of cells that are not deep is not in the port; NIT: float32 outputs were tested for their type only | GLM 3 | said below the rule table; said under UNCOVERED; values compared too |
| RISK: the test of G5 passed without the first of its two conditions | codex 8 | 3.319e6 births, and as many deaths, added: only the reduction overflows there |

Stage D, by an agent that did not write the code. Before the first round the verification set was run on d4c13d3b83: comparison job 11945132 `189 BITWISE, 0 differ, 0 wrong`, tests job 11945133 `74 passed`, without AVX-512 job 11945135 `74 passed`, rule checks job 11945134 (the one known failure), oracle rebuilt
in job 11945136 `ORACLE_JOB_DONE`. Its own findings:

| finding | what was done |
|---|---|
| BUG: the derivatives of the default were NaN for an expected number of births, or a number of clouds in the cell, above 0 but below 1e-154 (job 11945148): 1 / width^2 of a step of the count and 1 / clouds^2 overflow. The values were right | the flux per cloud through `core.smooth.stable_div` (H1); the step of the count too; test over 1e-1 to 1e-307; the gap table keeps its bytes |
| NIT: the docstring left out the largest recorded gaps, the switch table those of the births (3270) | added |
| check: 3000 random cells, 85 % of them deep (areas 3e8 to 1e11 m2, dt 30 to 1000 s), derivatives of the 11 outputs with respect to 7 inputs against central differences | all 231000 entries J: the best of the difference quotients with steps 1e-5, 1e-6, 1e-7 is within 1e-3 (abs(J) + 1e-3 (1 + abs(output))) of J, outputs in clouds and mean clouds; forward against reverse 3e-13 (job 11945226, `probeD2.py` in the log directory; the same on 1fb74fdc52, job 11946174) |

First round, codex on d1e72d4be2 (job 11945390): FIX; GLM on the code of 9454589eaa: SHIP.

| finding | by | what was done |
|---|---|---|
| BUG: at u = 0 with a mean above 300 the smooth count is half a cloud below the first count of the table, and its derivative (1.875 at mean 301) is not that of its value | codex | no step below the first count (H4), test |
| RISK: mean and mean derivative are not exact for uniform numbers of finite resolution; at a mean of 1e-17 every draw is 0 | codex | said with the numbers, docstring and "The smooth default" |
| RISK: "1e-3 relative" was not what the check in random cells measures | codex | the measure is written out |
| NIT: stage D done and next at once | codex | status line |
| RISK: a test that asks only for finite derivatives passes with slopes cut to 0 | GLM | `test_slope_in_the_middle_of_the_first_step`; zeros at u = 0 and 0.3 |
| RISK: the slope of `path` is compared with a secant; a tolerance would have to be loose | GLM | there is none: `path` prints numbers for the table above, no test uses it |
| RISK: ICON's hard test for a flux of exactly 0 (:124) is evaluated at the default for cells below 0.9 clouds, so the expected deaths jump there | GLM | refuted: the default evaluates it at whole numbers m of clouds with the flux m * (flux per cloud), so it is true for m = 0 and false for m >= 1 whatever the flux is. Job 11946175: the expected deaths are the same for ensemble fluxes of -1e-12, -1e-300, 0, 1e-300 and 1e-12 kg/m2/s with 0 to 2.5 clouds. Comment added |
| NIT: comment of `comparison_rel_width` | GLM | rewritten |
| NIT: `fmax_gf10(0.0, x)` turns the arguments of `MAX(x, 0)` round without saying why | GLM | refuted: T14, `banked/minmax_sites.txt`, mutant `max_zero_sign`; the comment now names the form |
| NIT: for u above the last limit of the table (about the last 1e-15 below 1) the smooth count is up to one cloud above ICON's | GLM | no step above the last count (H5), test |

Second round, both on 16e3eb6c0a: codex FIX (job 11946028), GLM SHIP.

| finding | by | what was done |
|---|---|---|
| BUG: for a mean above 300 the derivative rule left out the probability just below the first count of the table. At mean 301 and u = 0.75 P(1) the slope was 0.791 in place of 0.788 | codex | the rule counts it, first and second derivative tested (H7) |
| RISK: "all 36 cases bitwise" in the draft of the pull request without the elements that are not compared; BUG: it seemed to contradict the 26 cells named beside it | codex, GLM | one sentence that names what is compared and what is not |
| RISK: tables label the hard form of the port "ICON" | codex | said, here and in the pull request |
| NIT: "up to 0.93 clouds", the entry is 0.9327 | codex | 0.933 |
| RISK: a `count_width` of 1e-32 or 1e-170 could give a NaN derivative | GLM | refuted: `validate_smoothing_width` refuses widths other than 0 below 1.08e-19; the division goes through `stable_div` |
| NIT: "within 0.6 %" should be 0.7 % (0.961 against 0.967) | GLM | refuted with the four digits of the table: 0.9666 / 0.9613 = 1.0055, 1.0254 / 1.0202 = 1.0051 |
| NIT: the draft left out the gaps above the cap | GLM | added |

Third round: codex SHIP on 1484d076b1 (job 11946316), GLM SHIP on the code of 0216d93974, no remark. The code of the module is the same in both.

| finding | by | what was done |
|---|---|---|
| RISK: the test of H7 used a table that starts at 1 cloud only, where P(m - 2) is 0 | codex | mean 310, whose table starts at 2, added |
| NIT: the gaps above the cap in the draft of the pull request hold for cells given with whole numbers of clouds | codex | said |

Fourth round (the test at mean 310, this file, the text of the pull request), both on 1ebffaeba3: codex SHIP (job 11946997, `reviewD4_codex.out`), GLM SHIP (`reviewD4_glm.answer.txt`). NITs, all corrected: the handoff described the shallow scheme's use of the third argument as future work, and
this paragraph said that the fourth round covers no test (codex); the text of the pull request did not name two of the three Fortran files and gave the number 24750 without its noun (GLM). The fifth round covers only these corrections; its two answers are named in the pull request.

## HANDOFF

Branch `feat/icon2-nwp_stoch_deep_sde`, from origin/main 73fadbb1b3. Edit tree `/burg-archive/glab/users/pg2328/_icon2_nwp_stoch_deep_sde_edit`, job tree `..._job`; logs, prompts and small scripts
(`push.sh` commits, pushes and moves the job tree; `cmp.sh` the comparison; `tst.sh` the tests; `mut.sh` all mutants of the hard form; `mutsm.sh` those of the smooth form; `gap.sh` the gap table; `stat.sh` the ensemble statistics; `rules.sh` the rule checks; `oracle.sh` the oracle job; `bank.sh` a new bank)
in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_stoch_deep_sde/`.

Stage A: oracle job 11943411 on f0ec189f2b ends with `ORACLE_JOB_DONE`. Stage B: comparison job 11946338 `189 arrays compared, 189 BITWISE, 0 differ, 0 wrong`. Stage C: jobs in "The smooth default".

Stage D: rounds and findings in "Review record", votes H1 to H7; it ends with the pull request of this branch. Next, stage E: the independent audit.
1. The module is in `convection/icon_stoch_deep.py`; what is new since stage B: `_smooth_count`, `_count_and_table` with its derivative rule, `_capped` and `_clouds_in_order` (moved out of the scheme unchanged), `_between_whole_counts`, and the second arm of `icon_deep_stoch_sde`.
2. The shallow scheme (`nwp_stoch_shallow_sde`) must merge after this one. Its branch holds this branch up to 5d1cf58377, whose module has the code of the present one; since then only docstring lines, one test and this file changed. It calls `icon_poisson(mean, u, width)` with a width of its own.
3. Cost: in the default the step is evaluated for two numbers of clouds and four pairs of counts, on one cumulative sum over the numbers of `u` per cell; the hard form scans over them.

OPEN FOR COORDINATOR
- ICON defect G4 (left-over uniforms). It needs more than 5020 births and deaths per cell and step, about 1e4 clouds per cell, so it matters only for cells far larger than any ICON grid.
- ICON's cap (:207-219) beyond 10240 needed numbers: both counts can become negative; a negative count of deaths adds clouds, a negative count of births removes them (`deep_large`:
  12000 expected births leave no cloud at all). Same regime as G4. The port follows ICON.
- ICON's comments promise a decaying ensemble in cells that are not deep; the code freezes it. The port follows the code.
- If the scheme is ever wired: the host's seed (`mo_nwp_conv_interface.f90:398-401`) uses hour, minute and day of the month but neither month nor year, so every month repeats the same random numbers in a cell
  (read from the code, not run). ICON multiplies the longitude in radians by 1.08e8.
- The generator and the Poisson draw need float64 (`jax_enable_x64`).
- The default leaves parts of clouds in the two ensemble fields. A host that wants whole numbers in its output must round them itself.
