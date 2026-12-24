# ICON stochastic deep convection closure (Plant-Craig, SDE form) and its random numbers: ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_stoch_deep_sde`. Source: ICON release-2026.10-public, commit 7de853356c97db40d9f57105c58e72c3bf822cb0:
`src/atm_phy_schemes/mo_stoch_deep.f90` (356 lines), `src/atm_phy_schemes/cloud_random_numbers.f90` (267 lines) and two routines of
`src/shared/mo_random_util.f90`.

What it does. The Tiedtke-Bechtold scheme computes one bulk cloud-base mass flux per cell for deep convection. This closure replaces it with
the flux of a random ensemble of clouds. Two numbers per cell are carried from step to step: the cloud number per m2 and the
ensemble mass flux. In a step, new clouds are drawn from a Poisson distribution with mean (bulk flux x area) / (2e7 kg/s x 2700 s) x dt, dying clouds from one with
mean (number x area) / 2700 s x dt, and each cloud's mass flux from an exponential distribution. ICON has it off by default (`lstoch_deep = .FALSE.`) and
refuses it on GPUs.

Status: stage A done (compiled oracle, fixtures, controls, coverage). No JAX code yet. Nothing in the repository calls or uses these files.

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

`banked/fixtures/*.npz` (`in_*` as passed, `out_*` as returned) and `meta.json` (constants, scheme parameters per case, outputs that depend on the single-precision literal). 35 cases, 123 output
arrays, 2.07 MB banked in total. `out_x3d` holds ICON's nine extra diagnostics (birth mean, number of clouds, births, deaths, ensemble flux, born flux, dying flux, mean flux per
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
| deep_seeds (12), deep_dt0 (8), deep_subrange (24), deep_other_params (32) | special seeds (0, +-1, +-(2^31-1), 2^24+1, ...); dt = 0; only cells 5 to 19 computed; 1.3e7 kg/s, 3600 s and dt 900 s |
| rng_* (20) | generator state after `initialize` and after the last call, and the uniforms: ten seeds with three calls, three seeds at full length, no optional arguments, fewer and more streams than array elements for the 1-D, 2-D and masked routine |
| poisson_grid | 25 means (0, 5e-324, ..., 300 and both neighbours, ..., 12000, -0.1, -0.95) x 64 uniforms including 0 and 1 - 2^-53 |
| poisson_ties | 35 uniforms at which the count changes, found by bisection over the doubles with the compiled routine, with both neighbours |
| poisson_sweep | 2000 log-uniform means from 1e-6 to 12000 through the scalar version |

## Controls

Job 11942232 (log `/burg-archive/glab/users/pg2328/_icon2_build/nwp_stoch_deep_sde/logs/oracle-11942232.out`, commit 22d81f2f38), run against the committed bank, which job 11942228 made from the same files. Decisive lines:

| control | result |
|---|---|
| coverage build | `123/123 output arrays bitwise equal -> BITWISE` |
| check build: `-fcheck=bounds`, local variables preset to signalling NaN, -99999, `.TRUE.` | `123/123 ... -> BITWISE`: no index out of range, and these presets show no result that depends on an unset local variable |
| r8 build: `-fdefault-real-8` | `120/123 output arrays bitwise equal; 3 differ, exactly the declared single-precision set -> SP SET MATCHES`: flux, `mfp` and diagnostics of `deep_literal` |
| r8k build: the same flags, `.9_4` on lines 113 and 191 of a copy (`banked/literal_r8k.txt`) | `123/123 ... -> BITWISE`: that literal explains every difference the fixtures can show |
| replay build: the generator module replaced by `replay_rng.f90`, which hands out the banked uniforms | `60/60 output arrays bitwise equal -> BITWISE` over the 12 deep cases: the scheme sees the generator only through u |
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
| G5 | births + deaths drawn in a cell are at most 3.3e6 | the cap computes `CEILING((n + 50)*(total/5120 - 1))` as a 4-byte integer (:215-216); the product passes 2^31 near 3.3e6 clouds of one kind |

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

Switches on traced state, for stage C: the counts themselves (T4 to T7), `number < eps .and. flux == 0`, `max(number*area, 1e-10)`, the cap, the two clips at 0, the removal of the flux at `number <= eps`,
`clnum < 0.1`. Not traced: the convection type and the seed (integers), the range of cells.

## UNCOVERED

`banked/coverage.txt` (gcov, lines and branches; the generated code of declarations and ALLOCATE counts as branches there). Of the ported routines the fixtures never reach:
- `deep_stoch_sde` :293-294 and :308, the cap and the decay loop of cells that are not deep. Unreachable: the death rate is 0 there, so the count is 0. (If :293 were reached, :304-310 would read rn_u up to index 5220 of 5120.)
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

UNASKED: none known. There is no tolerance in this stage: every comparison is bitwise.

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

## HANDOFF

Branch `feat/icon2-nwp_stoch_deep_sde`, from origin/main 73fadbb1b3. Edit tree `/burg-archive/glab/users/pg2328/_icon2_nwp_stoch_deep_sde_edit`, job tree `..._job`; logs, prompts and small scripts
(`push.sh` commits, pushes and moves the job tree; `oracle.sh` submits the oracle job) in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_stoch_deep_sde/`.

Stage A is done; oracle job 11942232 on 22d81f2f38 ends with `ORACLE_JOB_DONE` (`fixtures: 123/123 output arrays bitwise equal -> BITWISE` against the committed bank). Later commits change this file only.

Next, stage B (hard port). To settle by vote first:
1. Place: a new module under `packages/atmosphere/legoesm/atmosphere/physics/convection/`; the MINSTD generator and the Poisson draw in the same file or apart.
2. Interface: the scheme takes `u` with shape `[..., 5120]` (or fewer, with a stated largest count); the seed enters only through the ported generator. The bank holds u as far as each case reads it; pad with
   any number.
3. G4: with a complete `u` the port gives the result ICON gives behind a cell with the same seed. `deep_few_deaths` is bitwise only with that reading, for every cell.
4. What `mfp` and `clnum` are where the cell is not deep (undefined in ICON; its caller presets the perturbed flux with 0, `mo_cumaster.f90:1270-1273`).
5. The two sums over clouds must run in the order of k (T12): a scan over 5020 draws, not a masked `sum`, for the bitwise form.
6. float32: the generator needs x64 (G3), and so does the Poisson draw as ICON writes it: in single precision `exp(-mean)` is 0 from a mean of about 104 on, every later term is 0 too, the stopping test (:269-275) is never met and ICON would run past the end of the table.
   What the port does in float32 is a choice to vote.
Stage C (decided in the scope vote: draws are constants for the gradient; the counts need a differentiable form with fixed uniforms, designed by vote, with its effect on mean and variance of
the ensemble stated). The switches are listed after the translation rules.

OPEN FOR COORDINATOR
- ICON defect G4 (left-over uniforms). It needs more than 5020 births and deaths per cell and step, about 1e4 clouds per cell, so it matters only for cells far larger than any ICON grid.
- ICON's comments promise a decaying ensemble in cells that are not deep; the code freezes it. The port follows the code.
- If the scheme is ever wired: the host's seed (`mo_nwp_conv_interface.f90:398-401`) uses hour, minute and day of the month but neither month nor year, so every month repeats the same random numbers in a cell
  (read from the code, not run). ICON multiplies the longitude in radians by 1.08e8.
