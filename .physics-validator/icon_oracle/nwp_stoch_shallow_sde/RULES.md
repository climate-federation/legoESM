# ICON stochastic shallow convection closure (cloud ensemble, SDE form): ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_stoch_shallow_sde`. Source: ICON release-2026.10-public, commit 7de853356c97db40d9f57105c58e72c3bf822cb0, `src/atm_phy_schemes/mo_stoch_sde.f90` (1053 lines).
The generator (`cloud_random_numbers.f90`) and the Poisson draw (`poisson_distr`, `mo_random_util.f90`) are ported by the sister unit `nwp_stoch_deep_sde` (branch `feat/icon2-nwp_stoch_deep_sde`).

What it does. The Tiedtke-Bechtold scheme computes one bulk cloud-base mass flux per cell for shallow convection. This closure replaces it with the flux of a random ensemble of clouds, of two kinds: active (buoyant) and
passive. Four numbers per cell are carried from step to step: the number per m2 and the mass flux per m2 of each kind. In a step
- the mean flux per active cloud, `mavg2`, follows from the surface fluxes, the cloud-base geopotential and the moist static energy excess; passive clouds have 5e4 kg/s;
- births are Poisson draws: 60 % of bulk flux x area goes to active, 40 % to passive clouds, divided by the flux and life time of the clouds; the flux of each new cloud is a Weibull draw (shape 0.8);
- deaths are Poisson draws with mean number x dt / life time, where the life time is 0.33 s x (0.39 x flux per cloud)^0.8; each dying cloud takes a Weibull draw away.

ICON has it off by default (`lstoch_sde = .FALSE.`), switches it off above 20 km grid spacing (`mo_atm_phy_nwp_config.f90:385-396`) and refuses it on GPUs.

Status: stages A (compiled oracle, fixtures, controls, coverage), B (JAX port in ICON's hard form, bitwise under glibc's `exp`, `log`, `pow`, `tgamma` and fixed XLA flags), C (smooth differentiable default, its tests and records) and D (review by codex and GLM, pull request) done; the points of the first audit (stage E) are settled. Nothing in the repository calls or uses the port.

## Scope: the routine table

`docs/icon_port/schemes/nwp_stoch_shallow_sde.json`, one row per routine of the file.

| routine | decision |
|---|---|
| `shallow_stoch_sde` (:62) | port |
| `shallow_stoch_sde_passive` (:637) | not applicable, dead code: its only call (`mo_cumaster.f90:1284-1286`) needs `lpassive`, a PARAMETER that is `.FALSE.` (:510); it would only write diagnostics |

The explicit 5000-cloud scheme (`mo_stoch_explicit`) stays out (scope vote of 2026-12-24). Not routines, hence no rows, and only needed if the scheme is ever wired: the average of temperature, humidity, pressure, wind and surface fluxes over
neighbouring cells that ICON puts in front of the whole convection scheme (`mo_nwp_conv_interface.f90:408-463`), the seed (:396-401), the moist static energy excess of cells that changed type (`mo_cumaster.f90:1241-1263`) and
the block that puts the perturbed flux in place of the bulk flux and switches off cells where it is zero (:1446-1462).

Repository search (RULE 4): `git grep -niE "sakrad|machulsk|weibull|shallow_stoch|stoch_sde|minstd|poisson_distr"` over `*.py *.f90 *.json *.md` at 20e33182ee finds no such closure: only the switch `lstoch_sde=False` of
`convection/_icon_cumastrn.py:191`, the stubs of the Tiedtke-Bechtold oracle, and TKESV (another scheme of an author with the same name). `turbulence/clubb_mf.py` has another Poisson sampler (CAM).

## The oracle

This directory: `stubs.f90` and `replay_rng.f90` (copies of the sister unit's: framework modules without arithmetic; a control, below), `oracle_wrapper.f90` (BIND(C) entries), `fixtures.py` (seeded inputs), `run_oracle.py` (`fixtures`,
`replay`, `single`, `planted`, `compare`, `coverage`); job file `scripts/cluster/icon_physics/build_run_stoch_shallow_oracle.sbatch`.

gfortran 10.2.0, `-O0 -ffp-contract=off`, glibc 2.28. `mo_stoch_sde`, `cloud_random_numbers`, `mo_random_util`, `mo_cuparameters`, `mo_physical_constants`, `mo_granules_phys` and what they need are compiled whole and unmodified.
The eight parameters are set by ICON's own `sucumf(..., lstoch_sde=.TRUE., ...)`: `k_wei` 0.8, `kinv` 1.25, `alpha_mf` 0.33, `beta_mf` 0.8, `m0` 3e-5, `C1` 0.13, `active_fraction` 0.6, `mavg1` 5e4.

**Random numbers.** The scheme's random input is one array u(cell, k), k = 1 ... 5120, the stream of the cell's seed (element k depends on the seed and k only, shown by the sister unit). u(1) decides the active births, u(50) the active deaths,
u(100) the passive births, u(150) the passive deaths. One number per cloud follows from u(201) on, in the order active born, active dying, passive born, passive dying. In a spin-up u(200) and u(201) decide the first active and
passive count and the clouds start at u(202). Numbers may be used twice: a negative count (possible after the cap, T9) moves the start of the next group back.
The oracle records u from the Fortran generator. The bank holds the numbers a cell reads, for a cell in front of a G3 or G4 cell also those which that one reads, the four decision numbers in every cell, and -999 for all others; `replay`
shows that the numbers marked -999 are not read.

## Fixtures

`banked/fixtures/*.npz` (`in_*` as passed, `out_*` as returned) and `meta.json` (constants; per case the parameters, the outputs that depend on the single-precision literal, the cells that read left-over numbers). 19 scheme cases with 1396 cells and one
case for `GAMMA`, 134 output arrays, 1.2 MB banked in total. `out_x3d` holds ICON's 20 extra diagnostics (`luse3d = .TRUE.`, :498-517): passive and active birth mean, passive and active number, passive born, passive dying, active born, active dying, total number,
total flux, flux of passive born, passive dying, active born, active dying, the scales of the two Weibull distributions, those of the dying passive and active clouds, passive and active death mean. Every call is repeated without them, as ICON makes
it, and must give the same results. -999 marks undefined output: `mfp` and `clnum` outside the range of cells.

| case (cells) | content |
|---|---|
| shallow_mixed (48) | cells of 1 to 20 km, bulk flux 2e-3 to 0.15 kg/m2/s, dt 300 s, types 0 to 3, a quarter without clouds, 15 % with a downward sensible or latent heat flux, seeds from the host's formula |
| shallow_evolve (480) | 16 cells x 30 steps with the state fed back, types switching, the seed advancing with the clock; stored as 480 independent cells |
| shallow_edges (118) | area 2^27 m2 so that ties are exact, dt 1 s: 0, -0.0, -0.5, 0.5, 1, 5 clouds, both sides of 0.1 and of the single-precision 0.9; flux 0, -0.0, 5e-324, 1e-30, 0.01, -0.001; for both kinds, shallow and not |
| shallow_literal (16) | cloud numbers just above the single-precision 0.9 up to the double 0.9 |
| shallow_fluxes (151) | sensible and latent heat flux from 0, -0.0, 5, -5e-324, -1e-10, -20, -200 W/m2 in all pairs with a finite Bowen ratio; moist static energy excess x g 9.81e-5, 118, 3e4 (in m/s2 J/kg, as `mo_cumaster` passes it), and -50 (never passed by ICON) to reach the floor 1e4 kg/s |
| shallow_edges_flushed (118), shallow_fluxes_flushed (151) | the cells of `shallow_edges` and `shallow_fluxes` with a zero of the same sign in place of every subnormal input: what the port computes for them, rule T14 (added in stage B) |
| shallow_bands (125), shallow_spinup_bands (5) | added in stage C: 0.3 and 0.7 of the way into the bands of the smooth default, so that its hard limit meets ICON there: 0.003 to 1 clouds with fluxes of 0, 3e-5, 7e-5, 0.003, 0.007 and 1 mean passive clouds, shallow and not; upward surface fluxes of 0.3 and 0.7 W/m2; 5 clouds at 0.3 % on either side of the floor 1e4 kg/s (negative `dh`) and of "all are due to die"; less than one cloud where `lspinup` is set |
| shallow_grayzone (24), shallow_gray_ensemble (5) | `lgrayzone = .TRUE.`: type 1 takes the shallow branch too; the second case has type 1 with a spin-up, a capped spin-up and a capped cell |
| shallow_spinup (52) | 21 spin-ups, each behind a cell with the same seed (G4), one of them with capped births; 10 cells where `lspinup` is set but nothing spins up |
| shallow_large (11), shallow_cap (8) | up to about 1e4 clouds born or dying: logarithmic start of the Poisson table, negative counts; drawn totals that need exactly 5120, 5121, 10240 and 12200 numbers, shallow and not |
| shallow_few_deaths (8) | capped cells whose last groups are negative, see G3 |
| shallow_seeds (12), shallow_dt0 (8), shallow_subrange (24), shallow_other_params (32) | special seeds (0, +-1, +-(2^31-1), 2^24+1, ...); dt = 0; only cells 5 to 19 computed; other values of all eight parameters, dt 450 s, cells of 1e9 to 1e10 m2 |
| gamma (24 arguments) | gfortran's `GAMMA` (glibc `tgamma`) at the arguments the scheme uses, for both parameter sets, and at their neighbours |

## Controls

Job 11946155 (log `/burg-archive/glab/users/pg2328/_icon2_build/nwp_stoch_shallow_sde/logs/oracle-11946155.out`, commit 33002d769a; harness and bank have not changed since), run against the committed bank, which job 11944866 made from the same files. The 16 files of the bank of stage A
(job 11942842) and the two cases of stage B (job 11943042) are unchanged in it, the two cases of stage C are new. Decisive lines:

| control | result |
|---|---|
| coverage build | `134/134 output arrays bitwise equal -> BITWISE` |
| check build: `-fcheck=bounds`, local variables preset to signalling NaN, -99999, `.TRUE.` | `134/134 ... -> BITWISE`: no index out of range, and these presets show no result that depends on an unset local variable |
| every computed cell alone in its own call, check build (1396 cells less the nine that `shallow_subrange` leaves outside the range) | `1387 cells called alone: BITWISE except exactly the listed cells`: the 23 spin-ups and the 4 capped cells of `few_deaths` read numbers left over from the cell before, no other cell does |
| r8 build: `-fdefault-real-8` | `130/134 output arrays bitwise equal; 4 differ, exactly the declared single-precision set -> SP SET MATCHES`: the fluxes, `mfp` and diagnostics of `shallow_literal` |
| r8k build: the same flags, `.9_4` on lines 167 and 346 of a copy (`banked/literal_r8k.txt`) | `134/134 ... -> BITWISE`: that literal explains every difference the fixtures can show |
| replay build: the generator module replaced by `replay_rng.f90`, which hands out the banked numbers, NaN for those marked as never read | `133/133 output arrays bitwise equal -> BITWISE` over the 19 scheme cases: the scheme sees the generator only through these numbers |
| planted failures | `the bitwise comparison rejects oracle vs r8`; halving one uniform (each of the four decision numbers, the first of each group of clouds, the last one) changes that cell only; with -7 active births the first death reads u(194), and u(193), marked as never read, may be 0.25 or 0.75 without any change; halving u(201) of a spin-up cell changes nothing, halving it in the cell before changes both |
| guard | the harness refuses to bank a cell that reads left-over numbers behind a cell with another seed or with too few numbers, and any index outside 1 to 5120 |
| cap | the counts after the cap agree in every cell with the formula of :405-412, :529-534 recomputed in Python from the counts ICON's Poisson routine draws |
| time sequence | `30 steps one after another vs all cells in one call: BITWISE` |
| cloud fluxes (information, not a control) | the 1825 born active clouds of `shallow_large` have 1.02 times the mean of their distribution (no acceptance limit; one standard deviation of the mean is 0.03) |

A normal run also requires the committed bank: fixtures bitwise, the four listings byte for byte, and the manifest (ICON files, harness files, flags, oracle library, list of fixtures). `FIRST_BANK=1` makes a new bank and ends with
`ORACLE_BANKING_RUN_DONE`, not `ORACLE_JOB_DONE`. Any edit of a harness file therefore needs a new bank.
The run makes its inputs anew with numpy, whose `log10`, `exp` and powers may differ in the last bit on another processor; the job would then stop with `STRUCTURE OR INPUT MISMATCH`. All runs so far were on Intel nodes with the same result. The port is to be compared with the
banked inputs, never with inputs made anew.

## Guards: where the port may be compared, and what ICON does outside

| id | condition | outside it |
|---|---|---|
| G1 | every Poisson mean is between -0.95 and 1.07e8, the seed is not -2^31, double precision | see G1 to G3 of the sister unit. The means of this scheme are never negative (births: bulk flux >= 0; deaths: only for a number above 0.9) |
| G2 | in the shallow branch: latent and sensible flux give a finite Bowen ratio; excess `dh` and temperature are not 0 | an upward latent flux below about 1e-307 W/m2 with a normal sensible flux gives infinity, then NaN; `dh` = 0 divides by zero. ICON passes `dh` >= 9.80665e-5 to shallow cells (`mo_cumaster.f90:1204, :1260`). Cells without convection get `dh` = 0 and a bulk flux of 0 (:700); they never evaluate T4, and the fixtures hold such cells with clouds: a port that divides for every cell must keep the result and the gradient finite |
| G3 | after the cap, no group of clouds reaches beyond the numbers generated for the cell | **ICON defect**, the same as in the deep scheme. After the cap (:405-412, :529-534) an empty group gets a negative count. ICON then generates fewer numbers than it reads when the last groups are negative; the last ones are left over from the cell before, or are uninitialised memory. It needs at least 4921 clouds (4920 in a spin-up) born and dying in one cell and step |
| G4 | no spin-up, or the number u(201) of the cell's own stream stands in memory | **ICON defect, on the ordinary spin-up path.** :376 uses u(200) for the first active count, :378 u(201) for the first passive count, but only u(1) to u(200) have been generated for this cell (:308-313). ICON reads what the cell before left there, or uninitialised memory in the first cell of a block. The same cell behind three different cells has 364, 293 and 360 passive clouds after its first step (job 11946155, `spin-up defect`). A spin-up needs `lstoch_spinup` and happens in the first call only |
| G5 | not: 4973 to 5017 active clouds born (4971 to 5018 in a spin-up) and nothing else drawn | ICON reads rn_u(5121) of 5120 (counts scanned with `index_bound.py`, log directory). Unlikely, not excluded: with ICON's parameters the passive mean is at least 0.0367 (about 1/27) of the active one, and a mean of 160 gives no birth only if u(100) is 0 or below exp(-160). The port ends every group of clouds at the last number of `u` and counts as many clouds as find one (E4) |
| G6 | the four counts drawn in a cell add up to at most 3.3e6 | the cap computes `CEILING(e*(n + offset))` as a 4-byte integer (:407-410, :531-532); with one group holding all, the product passes 2^31 near 3.32e6 clouds, with more groups later. The port gives NaN from the overflow itself on (one `CEILING` at or above 2^31, or the sum below -2^31), so four groups of 8.3e5 are still finite; 3.2e6 deaths alone give ICON's numbers (job 11943360) |

G3 and G4 cells are banked only directly behind a cell with the same seed that generated enough numbers. The left-over numbers are then the cell's own stream and the result is defined. A port that takes the complete array u gives that result for every order of cells:
u(201) of the cell's own stream decides the first passive count.

Source facts that are easy to misread:
- Surface fluxes are negative when they go into the atmosphere. If either is >= 0 the dependence on them is dropped and `mavg2 = m0*51200^2` = 78643 kg/s.
- Cells that are not shallow go on losing clouds (:258-286, :543-566), unlike in the deep scheme. After the cap their negative counts add clouds: `number - (negative count)`.
- The "expected value" `mean_m_a` in ICON's comments is a scale, not a mean: flux per cloud / GAMMA(3.25) x GAMMA(2) with ICON's parameters. Dying clouds take on average 0.44 of the mean flux per cloud.
- In a spin-up the clouds all get the mean flux (`count * mavg2`), not Weibull draws, and the births of the step are added on top. ICON's comment says "40%/60% passive/active"; the code does that.
- The spin-up test is `number_a + number_p == 0` on the sum.
- `clnum` is an absolute number, the four state fields are per m2. `z0`, `pi` and the import of `netcdf` are not used.

## Translation rules (gfortran's expression trees, `-fdump-tree-original`, and the object code)

The trees are in `/burg-archive/glab/users/pg2328/_icon2_build/nwp_stoch_shallow_sde/out/oracle_<job>/tree/`; `banked/minmax_sites.txt` and `banked/libm_calls.txt` come from the oracle objects. Products and sums below are evaluated as bracketed.
b1 = beta_mf + 1; G() = `tgamma`, called at run time with `kinv + 1`, `b1*kinv + 1`, `beta_mf*kinv + 1`: take the values from `banked/fixtures/gamma.npz`, Python's `math.gamma` differs in the last bits.

| id | Fortran | guard | what the compiler evaluates |
|---|---|---|---|
| T1 | `lambda1` (:145) | | `mavg1 / G(kinv + 1)` |
| T2 | `eps = .9*rdxy` (:167, :346) | | `rdxy = 1/area`; `eps = rdxy * 0.8999999761581421`: single-precision literal, the only one that matters (control r8k) |
| T3 | shallow branch (:172, :351) | | type 2, or type 1 with `lgrayzone` |
| T4 | Bowen ratio, `mavg2`, `lambda2` (:181-206) | G2 | `B = shfl/lhfl + 1e-13`, 0 if `shfl >= 0 .or. lhfl >= 0`; `mavg2 = ((((((B/(B + 1) + (T*c)/(B*alv + alv))*C1)*phi)*0.5)/(T*cpd))*(-shfl - lhfl))/dh + m0` with the folded constant c = 0.608*1004.64 = 610.8211199999999508, phi = `pgeoh(mbas_con)`; then `(mavg2*51200)*51200` and `max(1e4, mavg2)`; with `>= 0` instead `(m0*51200)*51200`; `lambda2 = mavg2/G(kinv + 1)` |
| T5 | birth rates (:211-214) | | active `((mfb*area)*af) / ((pow(lambda2, b1)*alpha)*G(b1*kinv + 1))`; passive `((1 - af)*(mfb*area)) / ((pow(lambda1, b1)*alpha)*G(b1*kinv + 1))` |
| T6 | death rates (:219-286), the same in both branches | | if `number > eps .and. flux > 0`: `m = ((flux*area)*G(beta*kinv + 1)) / max((number*area)*G(b1*kinv + 1), 1e-10)`; `rate = (number*area) / max((pow(m, beta)*alpha)*G(beta*kinv + 1), 1e-10)`; `min(rate, (number*area)/dt)`; else m = 0, rate = 0. dt = 0 gives an infinite limit and mean 0 |
| T7 | counts (:317-330) | G1 | `poisson_distr(rate*dt, u(k))`, k = 1, 50, 100, 150; rules T4 to T7 of the sister unit |
| T8 | spin-up (:362-388) | G4 | fluxes `mfb*af`, `(1 - af)*mfb`; numbers `flux_a/mavg2`, `flux_p/mavg1`; `n1 = poisson(number_a*area, u(200))`, `n2 = poisson(number_p*area, u(201))`; fluxes `(n1*mavg2)*rdxy`, `(n2*mavg1)*rdxy` with the count in double precision; numbers `float32(n1)*rdxy`, `float32(n2)*rdxy`: rounded above 2^24 = 16777216 clouds, which G1 allows; idx = 201 instead of 200 |
| T9 | cap (:395-412, :526-534) | G3, G5, G6 (which keeps the drawn counts below 2^24) | `total = idx + counts`; if above 5120: `e = total/5120 - 1`, each count `n - ceil((n + idx*0.25)*e)`, with `idx*0.5` where the cell is not shallow (there are no births there); the sum in single precision (exact); counts can become negative and are used as such |
| T10 | flux of each cloud (:419-459, :541-566) | | one by one from k = idx + 1 on: `flux = flux +- pow(-(log(1 - u(k))*pow(scale, k_wei)), kinv)*rdxy`, scale `lambda2` (active born), `m_a` (active dying), `lambda1`, `m_p`; the order of the sums matters. Where the cell is not shallow, :545 and :558 compute m again for every cloud from the same numbers: the value of T6. The diagnostics `mf_new`, `mf_die` are summed separately from 0 |
| T11 | numbers (:463, :467, :569, :571) | | with the counts after the cap: shallow `number + float32(born - dying)*rdxy`; otherwise `number - float32(dying)*rdxy`. The single precision rounds above 2^24 = 16777216, which a negative count after the cap can pass although G6 holds: 511801 dying clouds alone (cell not shallow, idx = 200) become -50166498, which ICON uses as -50166496 |
| T12 | clips (:464-469, :570-574) and removal (:474-487, :579-592) | no NaN | `max(x, 0)` is `0 > x ? 0 : x`, so -0.0 stays; flux = 0 where `number <= eps` (after `mf_die` has taken it up). All sites: `banked/minmax_sites.txt` |
| T13 | output (:489-494, :594-599) | | `mfp = flux_a + flux_p`; `clnum = (number_a + number_p)*area`, 0 below 0.1 |

| T14 | subnormal numbers | | found in stage B. XLA on x86 reads a subnormal number as a zero of the same sign, ICON (`-O0`) computes with it. That changes branches here: a cloud flux of 5e-324 kg/m2/s counts as none in T6 (no cloud dies, in ICON all are due to die), a surface flux of -5e-324 W/m2 as not upward in T4. See below |

Switches on traced state (smooth forms: "The smooth default"): the sign tests of the surface fluxes, the floor 1e4 of `mavg2`, `number > eps .and. flux > 0`, the two `max(..., 1e-10)`, the limit of the death rate, the counts, the spin-up test, the cap, the clips at 0, the removal
at `number <= eps`, `clnum < 0.1`. Not traced: the convection type, `lgrayzone`, `lspinup`, the seed, the cloud-base index, the range of cells.

## The port (stage B)

`packages/atmosphere/legoesm/atmosphere/physics/convection/icon_stoch_shallow.py`: `icon_shallow_stoch_sde`, `IconStochShallowConfig`, `IconStochShallowOutput`. The generator, the Poisson draw (`icon_poisson`) and `N_STREAMS` come from
`icon_stoch_deep.py` of the sister unit (merged from its branch, which is in main since #3116). Comparison `port/compare_port.py`, tests `tests/atmosphere/test_icon_stoch_shallow_oracle.py`.

Search before building (RULE 4), `git grep` over `packages/` and `src/`: `sakrad|machulsk|weibull|shallow_stoch` finds nothing outside the two stochastic modules; for `GAMMA` there are `jax.scipy.special.gamma` (used by `microphysics/p3.py`, used here) and calls
of glibc's `tgamma` for host-side constants in the ICON microphysics ports, which exclude traced parameters; `MAX`/`MIN` of gfortran 10.2: `icon_switches.fmax_gf10`, `fmin_gf10`, used; alv and cpd: `constants.L_v_icon`, `constants.c_pd`, equal to ICON's (checked by
`compare_port.py`).

Result, job 11947717 on 894258d654 (every width 0: `ICON_NWP_STOCH_SHALLOW_SDE_HARD_LIMIT`), x64, glibc's exp, log, pow and tgamma, `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`:
`20 cases, 267 arrays compared, 267 BITWISE, 0 differ, 0 wrong; 9 cells outside the range not compared, 70 cells with a subnormal input compared with ICON's result for a zero in its place, 24 cloud fluxes passed through as subnormal numbers`.
Every scheme case runs twice: with the banked random numbers, NaN in place of every number that is marked as never read; and with the 5120 numbers of the port's own generator for the banked seeds, NaN in place of the bulk flux, surface fluxes, temperature,
cloud-base geopotential and energy excess of cells that are not shallow. So neither may matter.

As shipped (XLA's default flags, XLA's own functions) the hard form is not bitwise: 181 of the 267 arrays differ in the last bits (job 11947718 on 894258d654). Largest differences over the 17 cases other than `shallow_edges` and `shallow_fluxes` (their `_flushed` twins are in), job
11947723: none in the four counts of any cell; relative 8.3e-15 in the cloud number, 4.2e-15 in the cloud flux, 2.5e-15 in `mfp` (at most 2e-16 kg/m2/s), 5.1e-15 in the expected births, 3.8e-15 in the expected deaths; `GAMMA` 2.5e-15.

Every rule with its evidence. "Seen by": a one-operation change of the port (`MUTANTS` in `compare_port.py`) that the bank catches; in brackets how many of the 14 arrays of its case change. All 26 are caught (jobs 11947725 to 11947728 on 894258d654, exit status 4); seven of them are tests. What the bank does not hold is guarded by unit tests; 18 one-place
changes of the module (the barrier, the bound and the overflow guard of the cap, `FLOAT`, the replaced arguments, the floor of the death rate, NaN, types, refusals, inputs that only shallow cells use) were each seen by the test named for them (job 11947724, `18 changes, 0 missed`).

| rule | in the port | seen by | known failure conditions |
|---|---|---|---|
| T1 scale of the passive clouds | `scale` | `scale_reciprocal` (2) | |
| T2 single-precision .9 | `_ONE_CLOUD` | `one_cloud_double` (8) | |
| T3 shallow branch | `shallow` | `deep_always` (12) | |
| T4 mean flux of an active cloud | `upward`, `bowen`, `mavg` | `bowen_no_minimum` (6), `zero_flux_upward` (14, both fluxes at once), `buoyancy_order` (2), `active_flux_floor` (12) | where the formula is not used its arguments are replaced by 1 and its weight by 0 (G2: `dh` = 0 in cells without convection), so that values and derivatives stay finite; in cells that are not shallow the bulk flux is read as 0, so that all but type, area and state may be undefined there |
| T5 birth rates | `birth_rate` | `birth_order` (2) | |
| T6 death rates, one code for both branches (at :267 and :282 the compiled `MIN` has its operands the other way round, which could only show with a NaN limit and a finite rate; both come from the same cloud number) | `alive`, `m`, `rate` | `death_tie` (8), `death_without_flux` (13), `death_limit` (14), `death_order` (2) | the floor 1e-10 of the rate binds only for time steps below 1e-10 s: `test_death_rate_floor` in both test files; that of the scale m never (UNCOVERED) |
| T7 counts | `icon_poisson` | `count_number` (14) | outside G1: NaN |
| T8 spin-up | `if spinup:` | `spinup_order` (8), `spinup_index` (14); beyond 2^24: below | the cell's own u(201) decides the first passive count (G4) |
| T9 cap | `_groups` | `cap_offset` (8), `cap_births_elsewhere` (8), `cap_no_negative` (14); counts recomputed in two tests | an `optimization_barrier` keeps the division by the length of `u`: without it XLA's default passes multiply by its reciprocal, and the ceiling turns that rounding into a whole cloud (test `test_cap_keeps_icons_division_under_any_flags`). G5: groups end at the last number. G6: NaN |
| T10 flux of each cloud | `_clouds_in_order`: a `lax.scan` over all numbers | `first_flux` (8), `flux_order` (6) | a masked sum would add in another order |
| T11 numbers | `_float` | `number_order` (8), `no_deaths_sign` (6); beyond 2^24: below | subtracting 0 deaths keeps -0.0, adding 0 births does not: hence the two forms |
| T12 clips, removal | `fmax_gf10(0.0, x)`, `gone` | `max_zero_sign` (6), `number_tie` (8), `rest_not_counted` (2) | |
| T13 output | `mass_flux`, `cell_clouds` | `diag_tie` (2) | |
| T14 subnormal numbers | none (E9) | the 70 cells of `shallow_edges` (36) and `shallow_fluxes` (34) with one | in these cells the port gives, bit for bit, what ICON gives for the zero (cases `*_flushed`; the script checks that their inputs are the same cells). A cloud flux that no operation touches comes out as it went in, 5e-324: 24 values. Physically these are cells without cloud flux or without surface flux |

T8 and T11 beyond 2^24 clouds, and G6 from inside (not in the bank): job 11948255 on 894258d654 (and 11943360 in stage B) runs ICON's compiled routine (library of oracle job 11946155) and the port on 13 cells: 511801 expected deaths where convection is off (seeds 1000 to 1007), 3.2e6 expected deaths (seed
5, convection off and shallow), and a spin-up of 1.75e7 active and 1.8e7 passive clouds (seeds 11 to 13, each behind a cell with the same seed). State, `mfp`, `clnum` and the 20 diagnostics are equal in all 13. The rounding matters there: for seed 1004 the exact count after the cap is
-50304586, ICON and the port continue with -50304584; for seed 11 both first counts are odd (17501405 and 18336985, job 11943158) and lose one cloud. Both cells are a test.

What the port does where ICON is undefined or has a host around it: one Poisson mean outside the range of the generator's table (G1 of the sister unit: -0.95 <= mean < 2^31/20 - 1 = 1.0737e8), those of a spin-up included, or an overflow in the cap (G6) gives NaN in the counts, the fluxes born and died, the state and the result of the cell, for both kinds of cloud; seed -2^31 is the generator's business (sister unit); G3, G4: the cell's own numbers are read; G5, G6 above; no column range; no
message at the cap. ICON's `mfp` and `clnum` exist for every cell in the range, so do the port's. Everything is computed in float64 except `FLOAT` of the counts; `icon_poisson` refuses to run without `jax_enable_x64`. Outputs come back in the type
`result_type(number, flux, 0.0)` of the state. An undefined (NaN) surface flux of a shallow cell gives NaN in every case (added in stage C; ICON would compare it). The whole counts of the hard form are constants for the gradient.

## The smooth default (stage C)

**The count** is that of the sister unit (`icon_poisson(mean, u, width)`, section "The smooth default" of its RULES.md): at a fixed uniform number ICON's count jumps from n to n + 1 where the distribution function passes u; here the jump is a C2 step over
`count_width` * min(P(n), P(n + 1)) in u, centred on it. Averaged over u, the count and its derivative with respect to the mean are those of a Poisson count for every width; so is the weight of every whole number.

**Between whole numbers** n + r clouds are the mean of ICON's results for n clouds (weight 1 - r) and n + 1 clouds (weight r). Here this holds for six numbers at once: the clouds in the cell at the start of the step, x = number * area (both neighbours with the cell's flux per cloud), the births and the
deaths, each for active and passive clouds. The default evaluates ICON's step for the 64 choices of a neighbour, on one array axis, and takes their mean; the deaths are drawn for each neighbour of x with its own mean. Everything ICON tests on a number of clouds (T2, T6, T8, T9, T11, T12) is therefore evaluated at whole numbers.
In a spin-up the choice "no cloud of either kind" starts an ensemble as in ICON, whose first clouds are smooth counts read in the same way (64 more choices). The flux of a group of clouds is the Weibull scale times a difference of cumulative sums of (-log(1 - u))^(1/k): ICON's sum in another order, and `pow(scale, k_wei*kinv)` taken as the scale.

| switch (ICON lines) | ICON | default | width field, default | largest recorded gap, this width alone |
|---|---|---|---|---|
| births, deaths (:317-330; T7) | whole counts | n + r | `count_width` 1.0 | from whole numbers of clouds, below the cap: births and deaths 0.50 clouds (`fluxes`, `mixed`), number of clouds of a kind 0.97 (`fluxes`), flux 16 mean passive clouds (`spinup` cell 40, which does not spin up: 40 active and 50 passive clouds); from cells that hold parts of clouds, below the cap 1.76 deaths (`edges` cell 86: 0.9 clouds of each kind, which ICON lets live; with all widths at their defaults the gap is 0, because these active clouds have nearly no flux), behind it 1.24 deaths and 1.49 clouds in the cell (`cap` cell 3), 0.94 births (`large` cell 5) |
| first clouds of a spin-up (:376-380; T8) | whole counts | n + r | `count_width` | 0.70 clouds, flux 1.5 mean passive clouds (`spinup` cell 7) |
| no cloud of either kind: spin-up (:362; T8) | sum of the numbers = 0 | the part (1 - x_a)(1 - x_p) of a cell with less than one cloud of each kind spins up | `count_width` | 78 clouds, 45 active and 33 passive ones with the flux of 84 and 33 mean passive clouds: the whole new ensemble (`spinup_bands` cell 4: 0.001 clouds given) |
| cap, CEILING, negative counts, choice of the numbers of u, FLOAT (:395-412, :526-534; T9 to T11) | on whole counts | mean of ICON's results at the neighbouring whole counts | `count_width` | in the first row |
| clouds can die (:219-286; T6): number > 0.9 | all or none | tested at whole numbers. With whole counts: C1 step over 0.9 to 0.91 clouds | `count_width`; `comparison_rel_width` 0.01 | 0.9 expected deaths (`edges`: 0.9 clouds given), 1.76 in the draw of cell 86; with whole counts 0.076 (`bands` cell 39: 0.903 clouds), 0.85 where the flux is inside its own band too (cell 37) |
| the same: flux > 0 | at 0 none dies, just above it all are due to die | C1 step over 0 to 5 kg/s per cloud (0.01 * 0.01 * flux of a passive cloud) | `comparison_rel_width` | 5 expected deaths of 5 clouds (`edges` cell 51, flux 1e-30), 8652 of 9656 (`cap` cell 7, whose passive clouds have 1 kg/s); after the cap 4784 deaths and 8273 of 24831 clouds there, 2123 births in cell 3, a flux of 1722 mean passive clouds in cell 6 |
| flux removed at or below 0.9 clouds (:474-487, :579-592; T12) | 0 or all | at whole numbers; the flux of x < 0.01 clouds fades with a C1 step over 0 to 0.01 clouds. With whole counts: step over 0.9 to 0.91 | `count_width`; `comparison_rel_width` | the whole flux of the cell, for either width: 27 mean passive clouds (`edges`) |
| number below 0.1 clouds is not counted in `clnum` (:494; T13) | 0 or the number | the number. With whole counts: C1 step over 0.09 to 0.1 | `count_width`; `comparison_rel_width` | 0.1 clouds |
| surface fluxes upward (:181-206; T4) | formula if both are < 0, else 78643 kg/s | formula * w + 78643 * (1 - w), w = product of two C1 steps over 0 to 1 W/m2 of upward flux; where w is below 1e-100 it is 0 and the formula is not evaluated (its derivative would overflow); exactly ICON outside the bands | `comparison_rel_width`, times 100 W/m2 | 1.07 mean passive clouds in the Weibull scale (`bands` cell 116: -0.3 W/m2); without bound where the formula gives huge fluxes: 1.9e8 (`fluxes` cell 129, -1e-10 W/m2 with the smallest `dh`); where it gives the floor (-1e-10 W/m2, `dh` = -50) 88 births (`fluxes` cell 148) and a flux of 16 mean passive clouds (cell 145) |
| max(1e4, mean flux of an active cloud) (:202; T4) | hard | `max_rel`, band 1 -+ 0.01 | `limiter_rel_width` 0.01; 2 and more are refused, because the smooth minimum of the deaths would turn negative | 12 kg/s (`bands` cell 120; the table holds the Weibull scale, 11 kg/s); 25 kg/s at the floor itself |
| not more than all clouds die: min(rate, number/dt)*dt (:247; T6) | hard | `min_rel(rate*dt, number)`, band 1 -+ 0.01; finite for dt = 0 | `limiter_rel_width` | 0.0061 of 5 clouds (`bands`) |
| the two floors 1e-10 (:221, :228; T6) | hard | `max_rel` | `limiter_rel_width` | none in the bank: the first is never reached (UNCOVERED), the second only for dt < 1e-10 s: `test_death_rate_floor` in both test files, 0.25 % at the floor |
| max(flux, 0) (:464-469, :570-574; T12) | hard | C1, exact from 0.01 mean passive clouds on, never above ICON | `positive_part_rel_width` 0.01 | 0.00147 mean passive clouds |
| max(number, 0) (the same lines) | hard | at whole numbers. With whole counts: C1, exact from 0.01 clouds on | `count_width`; `positive_part_rel_width` | 0.00147 clouds; 0.1 in `clnum` in ten cells (`bands` 6 to 10 and 63 to 67), where the clip takes a sum of 0.1 to 0.09937 and so below ICON's threshold of 0.1, which exists with whole counts only |

Gaps are per banked cell in clouds and in units of a mean passive cloud (5e4 kg/s, or 5e4 kg/s / area), each width alone and all together, for 14 outputs, in `tests/atmosphere/icon_stoch_shallow_smooth_gaps.json` (`port/smooth_gaps.py`, job 11947719). The numbers of the table: largest entry per width, output and kind of cell, and the cause of the 0.1, job 11949062 (`gapmax.py` in the log directory: `TIPPED 10 of 10 cells`); both forms in single cells, job 11949093 (`cells3.py`). The two `*_flushed` cases are left out: XLA sees them as their twins. The largest numbers of clouds and fluxes belong to
`shallow_cap`: its passive clouds were given 1 kg/s each to make all of them die, which the default takes as "nearly without flux", so that thousands live on.

Not smooth at the default, or no switch on state: (1) at a whole number of clouds the result is continuous, but its derivative with respect to the cloud number is the slope towards one of the two neighbours (which one: round-off). (2) `floor` and `ceil` of counts pick neighbours; their jumps have the weight 0. (3) G1, G6 and undefined input give NaN, G6 also where only
the upper neighbour of the clouds in the cell is beyond it. (4) Without a bulk flux the expected births are 0 and so is their derivative in every draw. (5) With `count_width` 0 the test for a spin-up stays hard. (6) The convection type, `spinup`, `grayzone` and the seed are not traced state.
The invariants of ICON's step hold: both numbers and both fluxes stay >= 0, and state = old state + born - died up to the clips. Lost with whole counts: a cell can hold a part of a cloud.

In this section "ICON" is the port's hard form with XLA's own functions, not a run of the Fortran (it is ICON bit for bit under the conditions of stage B).

**One step.** From whole numbers of clouds, below the cap (behind it ICON can use a number that decides a count again, as a cloud's flux), averaged over 400000 points of a lattice in the four numbers that decide the counts, against ICON's expected value (the sum over all counts below 14 with their probabilities), job 11947350: the ten outputs (numbers, fluxes, births, deaths, flux died, for both kinds) of four cells
agree to 3.7e-04 (clouds, or units of the bulk flux), their derivatives with respect to the logarithm of the bulk flux to 1.8e-04; with `count_width` 0.1 to 3.7e-04 and 7.8e-04. This is the error of the average: the widths other than `count_width` play no part in these cells. ICON's own derivative is 0 in every draw.

**State fed back** (`port/ensemble_statistics.py loop`; bulk flux 0.05 kg/m2/s, dt 300 s, 4000 cells, steps 201 to 1000, the same random numbers for every arm; jobs 11947342, 11947344, 11947346, 11947348; the ensemble statistics, those of the step above and of the derivative below included, ran on 6e4d08c747, which has the same code as 894258d654). Clouds in units of the number that would carry the bulk flux if every cloud had its kind's mean flux, mass flux in units of the bulk flux:

| active, passive clouds expected (cell) | form | active clouds | passive clouds | mass flux | std of the mass flux |
|---|---|---|---|---|---|
| 0.32, 0.40 (1 km) | ICON | 0.2535 | 0.2807 | 0.5437 | 1.8690 |
|  | default (`count_width` 1.0) | 0.2554 | 0.2807 | 0.5302 | 1.6505 |
|  | `count_width` 1.0, other widths 0 | 0.2503 | 0.2745 | 0.5307 | 1.6507 |
|  | `count_width` 0.5 | 0.2583 | 0.2843 | 0.5396 | 1.7644 |
|  | `count_width` 0.3 | 0.2596 | 0.2861 | 0.5421 | 1.8054 |
|  | `count_width` 0.1 | 0.2613 | 0.2891 | 0.5438 | 1.8479 |
| 1.98, 2.50 (2.5 km) | ICON | 0.3047 | 0.3314 | 0.7573 | 0.9530 |
|  | default (`count_width` 1.0) | 0.3000 | 0.3250 | 0.6939 | 0.8207 |
|  | `count_width` 1.0, other widths 0 | 0.2995 | 0.3248 | 0.6941 | 0.8208 |
|  | `count_width` 0.5 | 0.3018 | 0.3272 | 0.7210 | 0.8734 |
|  | `count_width` 0.3 | 0.3030 | 0.3287 | 0.7345 | 0.9013 |
|  | `count_width` 0.1 | 0.3047 | 0.3306 | 0.7495 | 0.9351 |
| 7.93, 10.00 (5 km) | ICON | 0.4197 | 0.4288 | 1.0911 | 0.5458 |
|  | default (`count_width` 1.0) | 0.4207 | 0.4304 | 1.0646 | 0.4944 |
|  | `count_width` 1.0, other widths 0 | 0.4207 | 0.4304 | 1.0646 | 0.4944 |
|  | `count_width` 0.5 | 0.4201 | 0.4297 | 1.0757 | 0.5166 |
|  | `count_width` 0.3 | 0.4200 | 0.4292 | 1.0807 | 0.5267 |
|  | `count_width` 0.1 | 0.4197 | 0.4290 | 1.0870 | 0.5387 |
| 31.72, 40.00 (10 km) | ICON | 0.4423 | 0.4432 | 1.0363 | 0.2511 |
|  | default (`count_width` 1.0) | 0.4426 | 0.4435 | 1.0321 | 0.2333 |
|  | `count_width` 1.0, other widths 0 | 0.4426 | 0.4435 | 1.0321 | 0.2333 |
|  | `count_width` 0.5 | 0.4425 | 0.4434 | 1.0341 | 0.2416 |
|  | `count_width` 0.3 | 0.4424 | 0.4433 | 1.0348 | 0.2450 |
|  | `count_width` 0.1 | 0.4423 | 0.4432 | 1.0356 | 0.2487 |

ICON itself does not return the bulk flux in small ensembles. A wider step makes the mean flux smaller, by up to 8 % at 1.0: the lifetime grows with the flux per cloud, and the mean of several cells keeps only one flux per cloud.

**Derivative with the state fed back** (`ensemble_statistics.py path`): with respect to the logarithm of the constant bulk flux, `jax.jvp` through all steps from cells without clouds, 32000 cells (4000 cells, eight keys); for ICON the quotient of two ensembles with 0.9 and 1.1 of the bulk flux. Flux of the passive clouds in units of the bulk flux: mean over the cells with its standard error (for ICON that of the eight quotients, one per key: their standard deviation / sqrt(8)), and in brackets the rms of the derivative
of one cell (jobs 11947343, 11947345, 11947347, 11947349):

| cell, steps | ICON | 1.0 (default) | 0.5 | 0.3 | 0.1 |
|---|---|---|---|---|---|
| 1 km, 40 | 0.225 +- 0.012 | 0.221 +- 0.008 (1.5) | 0.227 +- 0.011 (1.9) | 0.232 +- 0.016 (2.9) | 0.211 +- 0.021 (3.8) |
| 2.5 km, 40 | 0.354 +- 0.009 | 0.331 +- 0.006 (1.1) | 0.324 +- 0.014 (2.5) | 0.353 +- 0.017 (3.1) | 0.663 +- 0.303 (54) |
| 5 km, 40 | 0.410 +- 0.003 | 0.413 +- 0.005 (1.0) | 0.420 +- 0.017 (3.0) | 0.598 +- 0.159 (28) | 0.375 +- 0.232 (42) |
| 10 km, 40 | 0.358 +- 0.004 | 0.357 +- 0.003 (0.7) | 0.356 +- 0.005 (1.0) | 0.357 +- 0.010 (1.9) | 0.383 +- 0.051 (9.1) |
| 1 km, 160 | 0.254 +- 0.012 | 0.231 +- 0.007 (1.4) | 0.248 +- 0.012 (2.1) | 0.251 +- 0.015 (2.6) | 0.231 +- 0.025 (4.5) |
| 2.5 km, 160 | 0.421 +- 0.007 | 0.372 +- 0.008 (1.5) | 0.427 +- 0.017 (3.1) | 0.425 +- 0.041 (7.3) | -1.973 +- 2.616 (468) |
| 5 km, 160 | 0.441 +- 0.004 | 0.466 +- 0.019 (3.4) | 0.453 +- 0.031 (5.6) | 0.459 +- 0.139 (25) | 0.910 +- 0.489 (88) |
| 10 km, 160 | 0.399 +- 0.003 | 0.404 +- 0.004 (0.8) | 0.400 +- 0.006 (1.1) | 0.402 +- 0.009 (1.6) | 0.448 +- 0.127 (23) |

At narrow steps the rms grows with the number of steps and a few cells dominate it (at 0.1 after 40 steps the ten largest of 32000 cells carry 44 to 99 % of the sum of squares): in few draws a count multiplies the perturbation that is already there by a large factor. The three other widths add rare large values too: after 160 steps
in 5 km cells the rms for the number of passive clouds is 29.56 with all widths and 8.18 with `count_width` 1.0 alone. So the default is 1.0, as in the sister unit (vote D10). Stage C had chosen 0.1 for its small bias, from the derivative of a single step
(vote C2): one draw at an expected count of 3 has a derivative in 78 % of the draws, rms 1.4, at 0.1 in 8 %, rms 4.5 (sister unit, job 11943838). Who wants a mean flux within about 1 % of ICON's and no derivative through many steps sets 0.1, or 0. `test_derivative_with_the_state_fed_back` keeps this property.

With the step "flux > 0" over 0 to 500 kg/s per cloud, 100 times wider than now, clouds with little flux lived on, and in cells of 1 km there were 7 % (`count_width` 1, job 11944459) to 11 % (`count_width` 0.1, same job) more clouds than in ICON. Whether the parts of clouds below 0.01 lose their number with their flux, or do so below 0.0001, changes nothing measurable (jobs 11944566 to 11944575).

**Random cells** (`probeD1.py` in the log directory, job 11947781): forward and reverse derivatives of all 22 outputs with respect to twelve inputs and the seven constants against central differences, in 1500 random cells for each of `count_width` 0.1 and 1.0, with and without `spinup`: for all 2508000 entries |quotient - derivative| / (|derivative| + 0.001 (1 + |output|)) is at most 4e-05 (best of five difference steps, 1e-5 to 1e-9),
forward and reverse derivatives agree to 5e-13 of the cell's largest entry, and all are finite.

Tests, on 894258d654: `tests/atmosphere/test_icon_stoch_shallow_smooth.py` (job 11947715: `65 passed`), the hard limit in `test_icon_stoch_shallow_oracle.py` (job 11947716: `25 passed`); both with numpy's AVX-512 loops off: job 11947721, `90 passed`. Rule checks of brief section 4 and `tests/unit/test_param_collector.py`: job 11947720, `1 failed, 15742 passed, 4 skipped`; the one failure is
`test_no_canonical_formula_reimpl[exner_potential_temperature]`, from the branch's old base 20e33182ee and green on main (02d0f971c6 corrected the two DCMIP files it names, which this branch does not touch). In a throwaway merge of 033cca05f9 (the same code) with origin/main d0fafe8865 (6d409ef354, not pushed) everything passes: rule checks with main's newest one, `tests/test_no_bare_latent_heat.py`, job 11947965 `19228 passed, 3238 skipped`, `tests/test_no_undefined_names.py` job 11948158 `2 passed`, tests of this scheme job 11947966 `90 passed`, comparison job 11947967 `267 BITWISE`.

| requirement | test |
|---|---|
| hard limit bitwise (glibc's functions, fixed XLA flags), on the band cells too | `test_hard_form_bitwise` |
| recorded gap of every switch, cell by cell | `test_default_gap_per_cell_is_the_recorded_one`, `test_every_switch_has_a_recorded_gap` |
| derivative through every switch | `test_check_grads` (cell by cell, 21 outputs by twelve inputs and the seven constants), `test_every_switch_carries_a_derivative` (it changes when that width is 0), `test_default_gradient_is_finite_in_every_banked_cell_and_jit_equals_eager` |
| between whole numbers | `test_between_whole_numbers_the_step_is_the_mean_of_icons_steps` (ten cells, each choice of a neighbour run through the hard form and weighted by hand), `test_whole_counts_through_the_smooth_code_are_icons` (more than 700 banked cells), `test_whole_number_of_clouds` |
| from whole numbers | `test_averaged_step_is_icons_expected_step`, `test_derivative_of_an_empty_cell_in_a_spin_up_is_the_slope_towards_one_cloud` |
| state fed back | `test_derivative_with_the_state_fed_back`: the mean derivative through 40 steps is within 25 % of ICON's quotient, the rms of one cell's below 5 (numbers) and 2.5 (fluxes) |
| flux budget | `test_budget_of_the_mass_flux`: new = old + born - died, and more only by the clip at 0 |
| tiny numbers | `test_derivatives_are_finite_down_to_the_smallest_numbers`: 1e-1 to 1e-307; `test_surface_flux_formula_left_out_has_no_derivative` |
| inputs of cells that are not shallow | `test_cells_without_convection`: 0 or undefined, hard form and default |
| undefined input | `test_undefined_input_gives_nan_in_its_cell_only`, `test_cap_beyond_4_byte_integers_gives_nan` |

One changed operation at a time in a private copy, whole smooth test file (`mutsm_job.sh` in the log directory; in brackets how many cases of a test fail), jobs 11947729 to 11947737 on 894258d654: all 26 are caught. `count_width_0.1` is the default of stage C.

| change | failing tests |
|---|---|
| `flux_not_shared_by_the_clouds` | `test_default_gap_per_cell_is_the_recorded_one` (2), `test_between_whole_numbers_the_step_is_the_mean_of_icons_steps` (8), `test_whole_counts_through_the_smooth_code_are_icons`, `test_budget_of_the_mass_flux`, `test_averaged_step_is_icons_expected_step` (4), `test_derivative_with_the_state_fed_back`, `test_every_switch_carries_a_derivative` |
| `weight_of_the_wrong_neighbour` | `test_default_gap_per_cell_is_the_recorded_one` (2), `test_between_whole_numbers_the_step_is_the_mean_of_icons_steps` (9), `test_averaged_step_is_icons_expected_step` (4), `test_derivative_with_the_state_fed_back` |
| `deaths_of_the_other_neighbour` | `test_default_gap_per_cell_is_the_recorded_one` (2), `test_between_whole_numbers_the_step_is_the_mean_of_icons_steps` (4), `test_whole_counts_through_the_smooth_code_are_icons`, `test_derivative_with_the_state_fed_back`, `test_whole_number_of_clouds`, `test_cap_beyond_4_byte_integers_gives_nan` |
| `negative_groups_counted` | `test_default_gap_per_cell_is_the_recorded_one` (2), `test_between_whole_numbers_the_step_is_the_mean_of_icons_steps` (2), `test_budget_of_the_mass_flux` |
| `first_cloud_of_a_group` | `test_default_gap_per_cell_is_the_recorded_one` (2), `test_between_whole_numbers_the_step_is_the_mean_of_icons_steps` (10), `test_whole_counts_through_the_smooth_code_are_icons`, `test_budget_of_the_mass_flux`, `test_averaged_step_is_icons_expected_step` (4), `test_derivative_with_the_state_fed_back`, `test_every_switch_carries_a_derivative` |
| `spin_up_not_removed` | `test_default_gap_per_cell_is_the_recorded_one` (2), `test_between_whole_numbers_the_step_is_the_mean_of_icons_steps` (2), `test_whole_counts_through_the_smooth_code_are_icons`, `test_averaged_step_is_icons_expected_step` |
| `spin_up_index` | `test_default_gap_per_cell_is_the_recorded_one` (2), `test_between_whole_numbers_the_step_is_the_mean_of_icons_steps` (2), `test_whole_counts_through_the_smooth_code_are_icons`, `test_averaged_step_is_icons_expected_step` |
| `fade_width` | `test_default_gap_per_cell_is_the_recorded_one` |
| `little_flux_width` | `test_default_gap_per_cell_is_the_recorded_one` (2) |
| `surface_flux_width` | `test_default_gap_per_cell_is_the_recorded_one` (2), `test_surface_flux_formula_left_out_has_no_derivative` |
| `one_surface_flux_only` | `test_default_gap_per_cell_is_the_recorded_one` (5), `test_budget_of_the_mass_flux`, `test_every_switch_carries_a_derivative`, `test_default_gradient_is_finite_in_every_banked_cell_and_jit_equals_eager`, `test_derivatives_are_finite_down_to_the_smallest_numbers` (2), `test_surface_flux_formula_left_out_has_no_derivative` |
| `limit_of_the_deaths` | `test_default_gap_per_cell_is_the_recorded_one` (2), `test_every_switch_carries_a_derivative` |
| `scale_of_the_flux_clip` | `test_default_gap_per_cell_is_the_recorded_one` (2) |
| `gradient_of_u` | `test_uniform_numbers_are_constants` |
| `diagnosed_below_0.1` | `test_default_gap_per_cell_is_the_recorded_one` (2) |
| `guard_of_the_power` | `test_check_grads` (2), `test_every_switch_carries_a_derivative` (6), `test_default_gradient_is_finite_in_every_banked_cell_and_jit_equals_eager`, `test_derivatives_are_finite_down_to_the_smallest_numbers` (2) |
| `gradient_of_dt` | `test_check_grads` (2) |
| `nan_of_weight_0_hidden` | `test_derivative_of_an_empty_cell_in_a_spin_up_is_the_slope_towards_one_cloud`, `test_cap_beyond_4_byte_integers_gives_nan` |
| `undefined_surface_flux_hidden` | `test_undefined_input_gives_nan_in_its_cell_only` |
| `plain_division_by_the_clouds` | `test_derivatives_are_finite_down_to_the_smallest_numbers` (2) |
| `formula_down_to_weight_0` | `test_derivatives_are_finite_down_to_the_smallest_numbers` (2), `test_surface_flux_formula_left_out_has_no_derivative` |
| `formula_weight_not_masked` | `test_surface_flux_formula_left_out_has_no_derivative` |
| `floor_of_the_death_rate` | `test_death_rate_floor` |
| `limiter_width_2_accepted` | `test_defaults_and_refused_widths` |
| `count_width_0.1` | `test_defaults_and_refused_widths`, `test_default_gap_per_cell_is_the_recorded_one` (2), `test_derivative_with_the_state_fed_back` |
| `rest_not_counted` | `test_budget_of_the_mass_flux` |

## UNCOVERED

`banked/coverage.txt` (gcov, lines and branches). Every line of `shallow_stoch_sde` runs (232 of 232). The only branch never taken is in the compiler's code for the argument list (:66, an `extra_3d` with a zero stride). Never reached although the line runs:
- the `1e-10` under the death rate (:228, :245, :263, :278) is the larger value only for lifetimes, and so time steps, below 1e-10 s: `test_death_rate_floor` in both test files, hard and smooth form.
- the `1e-10` in the scale m of the dying clouds (:221, :238, :260, :275, :545, :558) is never the larger value: the number is above 0.9 clouds there. Unreachable.
- `shallow_stoch_sde_passive` is compiled and never called (not applicable).
- The single precision of ICON's `float` never rounds in the fixtures: no count above 2^24 in T8 or T11. (A case for it would need about 3e5 dying clouds in one cell and step for T11, or a spin-up
with more than 1.7e7 clouds for T8, and would make `-fdefault-real-8` differ for a second reason. One cell of each kind is a unit test of the port, with the numbers of ICON's compiled routine.)

## Votes

Stage A design (prompts `voteA_codex.md`, `voteA_glm.md` and answers in the log directory named under HANDOFF; codex job 11942394, GLM `voteA_glm.answer.txt`). A = the proposal.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| A1 two rows; the passive routine "not applicable - dead code" | A | A | A | A |
| A2 whole, unmodified files, the sister unit's five stub modules without arithmetic | A | A | A, with the complete chain of real modules | A |
| A3 the eight parameters from ICON's `sucumf`, one case with other values for all eight (0.7, 1/0.7, 0.4, 1.1, 4e-5, 0.2, 0.5, 4e4) | A | A | A | A |
| A4 bank the uniforms that are read, -999 for the others | A | A, marked per index | A, and keep the numbers of the cell before that the next cell reads; the filler alone does not prove that no marked number is read | A with codex's additions: those numbers are kept, and the replay hands out NaN for the marked ones |
| A5 bank the 20 extra diagnostics; same results without them | A | A | A, 20 columns whatever the number of levels | A |
| A6 controls: coverage, bounds and preset locals, r8, r8 with `.9_4`, replay, every cell alone | A | A | A, literal-sensitive inputs only in `literal` | A |
| A7 spin-up and capped cells that read left-over numbers only behind a cell with the same seed that generated enough; the port uses the cell's own stream | A | A, record the partner's seed | A, say that ICON itself stays defective for other orders | A (seeds are in `in_lseed`, the cells in `meta.json`) |
| A8 list of cases | A | A | A; the smallest `dh` is 9.80665e-5; dt = 0 is a pure IEEE case | A |
| A9 bank `GAMMA` values and neighbours | A | A | A | A |
| A10 inputs left out | A | A | A, tell guards from undefined behaviour | A, see the table of guards |
| A11 filler -999 for undefined output | A | A | A, only `mfp` and `clnum`, and check that the rest is untouched | A with codex's check |
| A12 file names, about 2 MB | A | A | A | A |

Cases asked for: capped spin-up, exact ties at 0.9 and 0.1 clouds, the same call twice in one process (GLM); a check of every index, overlapping groups after negative counts, a wrong and a short cell before (codex). The last two of codex were
added (`uniforms`, control "guard"); the others were in the design (`shallow_spinup`, `shallow_edges`, the repeated call, `shallow_large`). codex corrected the statement on the index bound: it has its own range in a spin-up (G5).

Input values of the fixtures that no item of this vote named were accepted in stage D (item D9): the nine half-level geopotentials and their stretching by 0.8 to 1.2, low-level temperature 278 to 303 K, cloud base at levels 5 to 7, upward
fluxes of 2 to 60 and 20 to 250 W/m2, the initial number and flux of the clouds in the mixed cells, and the lists `LARGE`, `FEW` and `PRIMER` of expected births and deaths. They choose where ICON is sampled and do not enter any acceptance.
There is no tolerance in this stage: every comparison is bitwise.

Stage B, hard port (prompts `voteB_codex.md`, `voteB_glm.md`; codex job 11943049 `voteB_codex.out`, GLM `voteB_glm.answer.txt`; items B1 to B15 of the prompts):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| E1 module `icon_stoch_shallow.py`; generator and Poisson draw imported from `icon_stoch_deep.py` | A | A | A | A |
| E2 the state as two arrays `[2, ...]`, axis 0 = (active, passive) | A | A | A with the exact shape required | A, with codex's stricter shape (F1) |
| E3 `u[..., K]` with K from 201 to 5120, the cap follows K | A | A | A | A |
| E4 G5: a group of clouds ends at the last number of `u`, a cloud without a number is not counted | A | A | A | A |
| E5 the cloud-base geopotential is an input, not profile and level index | A | A | A | A |
| E6 seven config fields, `kinv` = 1/`weibull_shape`, the other numbers module constants | A | A | A | A |
| E7 `jax.scipy.special.gamma`, glibc's `tgamma` in the comparison | A | A | A | A |
| E8 `spinup`, `grayzone` static keywords, default False | A | A | A | A |
| E9 no code against XLA's flush of subnormal numbers; two banked cases with zeros in their place | A | A | A, outputs compared exactly | A with F3 |
| E10 surface fluxes with ICON's sign | A | A | A | A |
| E11 as in the deep scheme: no column range, NaN where a Poisson mean or the cap is undefined in ICON (G1, G6), the cell's own u(201), float64, types, counts constant for the gradient, no message | A | A | A | A |
| E12 one scan over all K numbers, fluxes computed inside | A | A | A | A |
| E13 arguments replaced by 1 where the formula for the active flux is not used | A | A | A | A |
| E14 tests as listed in the prompt, all comparisons exact | A | A | A, plus a test of the state's axis | A with the test |
| E15 a mutant for every rule, none for the floors 1e-10 | A | A, both floors change nothing for dt > 1e-10 s | the floor of the rate can be seen with dt < 1e-10 s | A, and a unit test for the floor of the rate (F2) |

Settled after the first round of the check (items C1 to C6 of the prompts `reviewB1_codex.md`, `reviewB1_glm.md`; codex job 11943304, GLM `reviewB1_glm.answer.txt`):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| F1 the state must have exactly the shape (2, *cells) | A | A | A | A |
| F2 the floor 1e-10 of the death rate: unit test with dt = 1e-11 s in place of a bank case | A | A | A | A |
| F3 a subnormal cloud flux that no operation touches is counted, must equal the input of its cell, and is then read as 0; the inputs of the `*_flushed` cases except `u` are checked (such a cell runs on the numbers of its `*_flushed` twin) | A | A, the inputs except `u` | A | A |
| F4 one undefined count makes every output of the cell that depends on the counts NaN | A | not A as written: the fluxes born and died were left out | A, but the fluxes born and died and a spin-up were left out | A, completed |
| F5 two guards without effect deleted | A | A | bring them back for the derivative at dt = 0 | A: they do not make that derivative finite (review record) |
| F6 numbers in the tests, all comparisons exact: seeds 1 to 7, 1004, 11; `u` of 201, 330, 1000, 5120 numbers; the drawn counts listed in the test file; dt 1e-11, 0.01, 300 s and 0; cells of 1, 1e8, 1e9, 1e12 m2; ICON's numbers for counts beyond 2^24; how many arrays each of the seven tested mutants changes | A | A | A | A |

Input values of the unit tests that no item of this vote named were accepted in stage D (item D9): the standard cell of `_run` (0.05 kg/m2/s, 20 and 150 W/m2 upward, 295 K, 9e3 m2/s2, 1e4, 2e-7 clouds per m2, 0.01 kg/m2/s), the cells of
`test_cells_without_convection`, the config of the type test, the bulk fluxes of 1.4e5 and 1.4e2 kg/m2/s of the undefined spin-up. They choose where the port is sampled and enter no acceptance. There is no tolerance: every comparison is exact.

Stage C, smooth default (prompts `voteC_codex.md`, `voteC_glm.md` on 2546b8c59e; codex job 11944732 `voteC_codex.out`; GLM `voteC_glm.answer.txt`):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| C1 the sister unit's count and its reading of parts of clouds, over 64 choices of a neighbour; kink of the derivative at whole numbers | A | A | A | A |
| C2 default `count_width`: 0.1. Not 1.0 as in the sister unit, not 0.3 | A | A, the closed loop decides | A, the bias justifies the noisier derivative | A |
| C3 a spin-up in part, not a hard test | A | A | A, for numbers not below 0 | A |
| C4 the flux of less than 0.01 clouds fades, the number stays | A | A | A | A |
| C5 "flux > 0" over 0 to 5 kg/s per cloud, not 500 | A | A, repeat the 3 % with a second seed | A | A, repeated with two more keys |
| C6 surface fluxes: product of two steps over 1 W/m2 of upward flux | A | A | A | A |
| C7 `max_rel`, `min_rel`; the limit of the deaths written so that dt = 0 is finite | A | A, wants a cell with dt = 0 | A | A (`shallow_dt0` has eight) |
| C8 clips of number and flux at 0 | A | A | A | A |
| C9 with `count_width` 0: spin-up hard, 0.9 and 0.1 clouds as steps; parts are counted in `cell_clouds` | A | A | A | A |
| C10 names, module constants, all fields "excluded" in `__param_spec__` | A | A | A | A |
| C11 two more banked cases | A | A | A, with cells for the band of C5 | A with those cells |
| C12 gap table: 14 outputs, each width alone and all | A | A | A | A |
| C13 committed script for the averages and the closed loop | A | A | A, with every width that is quoted | A with it |
| C14 undefined counts give NaN | A | mask choices of weight 0 | A, only choices with a positive weight should give NaN | asked again as D1 |

Second vote, on what came after it, and a check of code and tests (`voteC2_codex.md` on b502d9ada6, codex job 11945176 `voteC2_codex.out`; `voteC2_glm.md` on c2a7675af6, GLM `voteC2_glm.answer.txt`; D2k, D2l, D5, D6: `voteC4.md`, `voteC5.md`, `voteC8.md`, see the review record):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| D1 a cell whose upper neighbour alone is beyond G6 gives NaN, also with the weight 0 (documented); hiding it would give a wrong derivative | A | A | A | A |
| D2a gaps: shared fixture (1e-6 relative, 1e-12 absolute), entries above 1e-12 with ten digits; each band cell of a switch, at least 2, above 1e-6 | A | A | A | A |
| D2b step against the hard form weighted by hand: 1e-9 relative, weights 1e-12, ten cells | A | A | A | A |
| D2c ICON's whole counts through the smooth code: 1e-9 relative and absolute, more than 700 cells | A | A | A | A |
| D2d averaged step: 100000 points, 3e-3 in clouds, bulk fluxes and derivatives with respect to the logarithm of the bulk flux | A | A, below the cap | A, for the four uncapped cases | A |
| D2e continuity at 3 clouds: 1e-7 for 1e-9 clouds | A | A | A | A |
| D2f check_grads cell by cell: step 1e-8, 1e-5 absolute, 1e-4 relative; 300 numbers, the deciding ones 0.2 of a step's width before ICON's jump where the expected count is above 0.1 | A | A | A, with the time step and the slope at 0 clouds | A with both |
| D2g the derivative changes by more than 1e-3 of its size without the width | A | A | A | A |
| D2h jit against eager: 1e-11 relative, 1e-14 absolute; finite gradients of each output in every banked cell | A | A | A | A |
| D2i a cell beside undefined ones: 1e-12 relative | A | A | A | A |
| D2j budget of the mass flux: >= 0 up to 1e-11, more than 1000 closed, more than 50 removed | A | A | A, only for a flux >= 0 and with a cloud | A, numbers as measured (D2l) |
| D3 the 17 one-operation changes | A | A | A, all must fail | A, all fail, see the table |
| D4 values of the two new fixture cases | A | A | A | A |
| D2l the budget is bounded on both sides, 0 <= rest <= died; more than 500 cells and kinds with births or deaths closed (729), more than 10 removed (15). Before it D2k: 1000 and 10 without the upper bound, A of all three | A | A | A | A |
| D5 what the budget leaves out is said in the contract, not coded | A | A | A, with the smooth clip named | A with it |
| D6 the flux formula is left out where its weight is below 1e-100 | A | A | A | A |

Input values of tests and scripts that no item of this vote named were accepted in stage D (item D9): the standard cell of `test_check_grads` and its variants, the tiny numbers 1e-1 to 1e-307 in steps of 1000 with the cells they are put in, the random keys, and the sampling of `ensemble_statistics.py loop` (bulk flux 0.05 kg/m2/s, 300 s, 4000
cells, steps 201 to 1000, four grid spacings). They change no result of the port.

Stage D (`voteD1_q.md` inside `reviewD1_codex.md` and `reviewD1_glm.md`, `voteD2.md`, `voteD3.md`, `voteD4.md`, `voteD5.md`; codex jobs 11946158, 11947322, 11947824, 11948402, 11949099; GLM `reviewD1_glm.answer.txt`, `voteD2_glm.answer.txt`, `voteD3_glm.answer.txt`, `voteD4_glm.answer.txt`, `voteD5_glm.answer.txt`):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| D7 `limiter_rel_width` of 2 and more is refused, as in `icon_tmx.py` and `icon_radheat.py` | A | A | A | A |
| D8 numbers of the tests that no vote had named: band cells found to 1e-4 relative; `cell_clouds` is the sum of the numbers to 1e-15 relative, floor 1e-300; slope at 0 clouds in a spin-up against a one-sided difference over 1e-6 clouds, 1e-6 relative and absolute; a whole number of clouds is within 1e-9 of one and above -0.5; the budget test counts cells and kinds with born + died > 0.01 mean passive clouds, as removed those with an old flux > 0.01 | A | A | A | A |
| D9 input values of fixtures, tests and scripts that stages A to C had listed without a vote | A | A | A | A |
| D10 default `count_width` 1.0 in place of 0.1 (C2), after the derivative with the state fed back had been measured; 0.5 and 0.1 were the alternatives | A | A | A | A |
| D11 `ensemble_statistics.py path` makes the table of that derivative: 4000 cells, keys 0 to 7, 40 and 160 steps, bulk flux 0.05 kg/m2/s | A | A | A | A |
| D12 `test_derivative_with_the_state_fed_back`: 40 steps, 4000 cells of 2.5 km, rms of the derivative of one cell below 5 (numbers) and 2.5 (fluxes; measured 1.5, 2.5, 1.1, 1.0), mean within 25 % of ICON's quotient (13 % measured) | A | A | A | A |
| D13 `test_budget_of_the_mass_flux` asks for more than 5 cells and kinds whose whole flux is removed (7 at the new default) | A | A | A | A |
| D14 `test_death_rate_floor` with `limiter_rel_width` alone: lifetime 1e-10 s, dt 5e-11 s, values to 1e-12, derivative to 1e-9 relative against the closed form | A | A | A | A |
| D15 `ensemble_statistics.py path` draws 400 uniform numbers per cell and step, as `loop` does, not the 330 named in D11. So its random numbers differ from those of the first measurement (rms at 0.1 after 40 steps in 2.5 km cells 54 in place of 13; the ten largest of 32000 cells carry 99 and 81 % of the sum of squares); the choice of D10 stands | A | A | A | A |
| D16a (asked after the audit, as D16b to D16d) `test_surface_flux_formula_left_out_has_no_derivative`: latent heat fluxes of -1e-60, -5.7e-51, -5.9e-51 (either side of the cut-off of D6) and -0.4 W/m2; 3.4 active and 4.4 passive clouds with 0.002 kg/m2/s each; the derivative is exactly 0 for the first two and negative for the others | A | A | A | A |
| D16b `test_cells_without_convection`: in the three cells that are not shallow the six inputs that only shallow cells use hold what ICON passes (290 K, `dh` 0, the others 0 or as in a shallow cell; the text of the vote said "0") or NaN; hard form and default, derivatives also with respect to the cell area of 1e8 m2 | A | A | A | A |
| D16c `test_derivative_with_the_state_fed_back`: the "one key" of D12 is `PRNGKey(0)`, with the surface values of `ensemble_statistics.py` (20 and 150 W/m2 upward, 295 K, 9e3 m2/s2, 1e4) | A | A | A | A |
| D16d `ensemble_statistics.py`: `loop` and `path` with `count_width` 0.5, 0.3 and 0.1 besides the default, `step` with 0.1; the four cells of `step` (1 or 4 km2; 1 and 2, 0 and 3, 5 and 4, no clouds; 1.5e4 to 9e4 kg/s per cloud; bulk flux 0.05 or 0.02 kg/m2/s) | A | A | A | A |

UNASKED: none.

## Review record

Check of the harness at the end of stage A (prompts and answers in the log directory named under HANDOFF).

First round, both on e5f7d8eb18.

codex (job 11942504, `reviewA_codex.out`): FIX. All findings held:

| finding | what was done |
|---|---|
| BUG: the control "halving u(193) changes nothing" halved a NaN and could not fail | a number marked as never read is now replaced by 0.25 and by 0.75 |
| BUG: G6 bounded each kind of cloud, not their sum | G6 rewritten |
| BUG: T8 did not say that the spin-up numbers pass through single precision | T8 corrected |
| RISK: cells without convection get `dh` = 0 from ICON; no fixture had that | type 0 cells now have `dh` = 0 and a bulk flux of 0; G2 says so |
| RISK: G5 and the item for the coordinator called their cases unreachable without proof | wording |
| NIT: the marked numbers are not an exact list of what is read | wording |

GLM, two requests: RULES.md against the ICON source, SHIP (`reviewA_glm1.answer.txt`); harness code, FIX (`reviewA_glm2.answer.txt`):

| finding | what was done |
|---|---|
| RISK: no cell of type 1 with `lgrayzone` has a spin-up or reaches the cap | case `shallow_gray_ensemble` |
| RISK: the lines `reach` are missing in the log | refuted: they are in the log (`grep reach`); the extract given to GLM left them out |
| NIT: G3 needs 4921 clouds, not 4920; T9 needs counts below 2^24; T10 should say that m is computed again; T11 and T8 | corrected |
| NIT: `in_u` is not what the call received | documented in `run_oracle.py` |
| NIT: an expected "no change" could hide in the same Poisson count | refuted for the only such case with a number that is read elsewhere: the same change of the same value in the cell before changes the count |
| NIT: the day of the month enters the seed as minutes | refuted: ICON adds the day number itself (`mo_nwp_conv_interface.f90:398-399`) |
| NIT: "cloud fluxes" is no control | labelled as information |

Settled in the same round:

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| B1 settings: numpy seeds 201 to 211; dt 300 s (1 s in edges and literal, 450 s in other_params, 0 in dt0); numbers of cells as in the table; `other_params` on cells of 1e9 to 1e10 m2; `cap` takes the middle one of the passive cloud numbers on a grid of 2401 points within 6 sqrt(n) that give the wanted count, 1 kg/s per passive cloud; planted factor 0.5 | A | A | A, with finite values where the number is marked as never read | A with codex's change |
| B2 mean flux of the born clouds printed without a limit | A | A | A | A |
| B3 G5 and G6 recorded, not run | A | A | A, with the right G6 | A |
| B4 seed -2^31, `dh` = 0 and an infinite Bowen ratio stay out | A | A | only in the shallow branch; `dh` = 0 in cells without convection is in | A for the shallow branch; `dh` = 0 in cells without convection was added, put to the vote as C1 |

Second round, both on c6d1010ecb. GLM (`reviewA2_glm.answer.txt`): SHIP. codex (job 11942732, `reviewA2_codex.out`): FIX. Both confirmed the other settlements and the three refutations; all findings held:

| finding | by | what was done |
|---|---|---|
| RISK: T11 called the single-precision conversion exact; after the cap a count can pass 2^24 (511801 dying clouds become -50166498) | codex | T9, T11 rewritten, listed under UNCOVERED |
| NIT: the passive birth mean is 0.0368 of the active one at the floor, slightly less than 1/27 | codex | corrected in G5 |
| NIT: the log called the kept uniforms "read" | codex | "kept"; new bank (only its manifest changed) |
| NIT: 988 cells are called alone, the bank has 997 | GLM | the nine cells outside the range of `shallow_subrange` are named |

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| C1 cells of type 0 get `dh` = 0 and a bulk flux of 0; types 1 and 3 keep theirs | A | A | A | A |
| C2 a number marked as never read is tested with 0.25 and 0.75 | A | A | A | A |
| C3 case `shallow_gray_ensemble` (numpy seed 212, five cells of type 1) | A | A | A | A |

Third round, on the difference since the second, both on 6ddebca372: codex SHIP (job 11942850, `reviewA3_codex.out`), GLM SHIP (`reviewA3_glm.answer.txt`). One NIT each, corrected afterwards in this file: the example in T11 holds for idx = 200 (GLM); counts
above 2^24 can also come from a spin-up, not only from dying clouds (codex, UNCOVERED).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| D1 no fixture for counts above 2^24, where ICON's `float` rounds; listed under UNCOVERED, written into T8 and T11 | A | A | A | A |

Check of the hard port, stage B, first draft (3d7dab1027), together with the vote.

codex (job 11943049, `voteB_codex.out`): FIX.

| finding | what was done |
|---|---|
| BUG: a state without the axis (active, passive) was broadcast silently; with two cells `[1, 2]` gave both kinds the same numbers | exact shape required, test (F1) |
| BUG: the comparison read a subnormal output as 0 without saying so | such values are counted, and each must be the untouched input of its cell (F3) |
| BUG: the two new cases were not in the bank yet, no tests yet | they came with 97ca28fbee |
| RISK: the floor 1e-10 of the death rate can be seen for dt < 1e-10 s | unit test (F2) |
| RISK: with dt = -0.0 the expected births of a cell that is not shallow were -0.0 | the product with dt moved inside the selection, as in ICON |
| RISK: the comparison trusted that the `*_flushed` cases hold the same cells | checked |
| NIT: T14 was named and not yet written | this file |

GLM (`voteB_glm.answer.txt`): SHIP. It re-derived T4, the cap, the signs of zero and the MAX/MIN order from the source. Its remarks:

| finding | what was done |
|---|---|
| RISK: the first passive count of a spin-up comes from the cell's own u(201), ICON's from the cell before | known, G4: banked only behind a cell with the same seed |
| RISK: the diagnostics of cells that are not shallow are definitions (ICON's `lambda2` is not set there) | refuted: ICON stores 0 for them (:602-616), and all 20 diagnostics of these cells are in the bank and bitwise |
| NIT: an integer state would give float32 output | refuted: float64 with x64 on, `test_state_type_and_float32_parameters` checks it with an int32 state |
| NIT: without x64 the refusal comes from `icon_poisson`, after JAX has warned about the types | left so, `test_refusals` checks it |

Second round.

codex on f0546c597e (job 11943304, `reviewB1_codex.out`): FIX. It confirms that its seven findings on the draft are settled; six new ones:

| finding | what was done |
|---|---|
| BUG: with an undefined count the fluxes born and died were 0, not NaN | NaN, tested |
| BUG: an undefined first count of a spin-up reached only its own kind of cloud | makes the cell NaN, tested with 1.12e8 expected passive clouds |
| RISK: `clouds` and `m` without their guards: 0/0 in the derivative at dt = 0 | measured (job 11943361, 204 Jacobians of all outputs by all real inputs except `u`, by dt and by the seven parameters, six cells with and without clouds): for dt = 300 s identical with and without the two guards, reverse and forward, no entry NaN. For dt = 0 reverse mode gives NaN with the guards too (1584 entries; 2508 without), because ICON divides by dt. Not brought back; the docstring says that reverse-mode derivatives need dt > 0 |
| RISK: the two `MAX(..., 1.E-10)` have their operands reversed, a NaN would pass | refuted: `banked/minmax_sites.txt` has the product in xmm1 and `maxsd xmm0, xmm1`, i.e. value > 1e-10 ? value : 1e-10, which is `fmax_gf10(value, 1e-10)`; both give 1e-10 for a NaN |
| RISK: the `MIN` of the cells that are not shallow has its operands reversed | true and without effect, see T6 |
| NIT: the mutant `death_no_limit` doubles the limit | now `death_limit` |

GLM on f0546c597e (`reviewB1_glm.answer.txt`): FIX.

| finding | what was done |
|---|---|
| BUG: with an undefined count the fluxes born and died were 0, and the tests left them out | the same as codex's first finding, settled above |
| RISK: the test pinned the last line of the comparison only up to "9 cells outside the range" | everything after the settings is pinned, with the 70 cells and 24 values |
| NIT: dt = -0.0 | not a time step |

codex on dfd970b663 (job 11943692, `reviewB2_codex.out`): SHIP. It retracts the finding on `MAX`. Three NITs on this file (Jacobians without `u`, where exactly NaN begins, which findings are meant), corrected.

Third round. codex on 2585624587 (job 11943715, `reviewB3_codex.out`): SHIP, three NITs on this file, corrected (GLM's vote on F4, how much of the result line is pinned, the open upper end of the Poisson range).

GLM on 2585624587 (`reviewB2_glm.answer.txt`): FIX. It finds its own bug and the spin-up settled in the module; its new findings do not hold:

| finding | what was done |
|---|---|
| BUG: the spin-up part of `test_undefined_poisson_mean_gives_nan` asks for cell 2 of two cells, so the test cannot pass | refuted: that index belongs to the first part, which has three cells; the spin-up part reads cells 0 and 1 (:210-211). The test passes in jobs 11943352, 11943362 and 11943712 (`22 passed`), and fails in each of the three changed modules of job 11943357 |
| RISK: a later change could make the first count of a spin-up per cell and `.any(0)` wrong | not the code under review: `first` has the axis (active, passive) by construction, like `share` and `mavg`, and the test asks for a finite second cell |

Fourth round, both on 28dd031e71: codex SHIP (job 11943934, `reviewB4_codex.out`), GLM SHIP (`reviewB3_glm.answer.txt`; it withdraws both findings of its last round). One NIT of codex, on the exit status of the rule-check job, corrected below.

Stage C, draft 2546b8c59e, together with the first vote.

codex (job 11944732): FIX.

| finding | what was done |
|---|---|
| BUG: the default was still 1.0 | 0.1 after the vote, gaps measured again |
| BUG: a choice of weight 0 beyond G6 makes a valid cell NaN | documented, voted as D1 |
| BUG: with (-0.5, 0) clouds half the weight disappeared in a spin-up | the weight is now that of the choices left out |
| BUG: `ensemble_statistics.py` had no arm 0.3 and would lose the arm 1 | explicit widths |
| RISK: the fixtures missed the band of C5 | cells added, new bank |
| RISK: the claim on the averaged step is too wide, the script stopped at 13 counts and left out references of 0 | claim for `count_width` alone; differences in clouds and bulk fluxes. 13 is the largest count, which leaves less than 1e-4 of the probability at the largest mean, 3.5 |
| BUG: docstring, smooth tests and gap table missing | written |

GLM: FIX.

| finding | what was done |
|---|---|
| BUG: the hard form takes `scale**kinv`, the smooth one `scale` | refuted: the code passes `_pow(scale, k_wei)`, the hard form is bitwise ICON, and `test_whole_counts_through_the_smooth_code_are_icons` compares the two |
| RISK: choices of weight 0, as codex | D1 |
| RISK: a step of scale 0 | refuted: `_unit_ramp` divides only inside the band; the banked cells without clouds have finite results and derivatives |
| RISK: at `count_width` 0.1 the derivative is 0 in 92 % of the draws | in the docstring |

codex on b502d9ada6 (job 11945176, with the second vote): FIX.

| finding | what was done |
|---|---|
| BUG: with (-1, 1) clouds ICON spins up and also lets the deaths drawn before happen; the default does not | numbers below 0 never occur (T12); the docstring excludes them |
| BUG: behind the cap a group of clouds can start before u(201), so a number that decides a count is also a cloud's flux, and the average over it is not ICON's expected step | claim restricted to cells below the cap |
| RISK: the gradient tests left out the time step and the slope at 0 clouds in a spin-up | added |
| RISK: D1 had no control | added: five clouds, a whole number, whose upper neighbour alone is beyond G6; hiding that NaN fails the test |
| NIT: the lifetime belongs to 0.39 of the flux per cloud | corrected in the docstring and above |

codex on ca02cc1484 (job 11945396, `voteC3_codex.out`): SHIP. One RISK and two NITs: the budget leaves out a given flux without a cloud (said in the contract and in the test), the contract promised an equality (corrected), the head of the test file did not name the cap (corrected).

Budget test (`voteC4.md` on f945a6585d, `voteC5.md` on 54e84efad6; codex jobs 11945594, 11945634; GLM `voteC4_glm.answer.txt`, `voteC5_glm.answer.txt`):

| finding | what was done |
|---|---|
| codex: the smooth clip also takes a little flux away, the contract has to say so | said |
| GLM: the check was one-sided; `rest = 0 or new = 0` would close it | the upper bound is `rest <= died`: each choice of whole numbers has new = max(old + born - died, 0). GLM's condition fails for a mean of which only some choices are clipped |

GLM on c2a7675af6 (`voteC2_glm.answer.txt`, with the second vote): SHIP.

| finding | what was done |
|---|---|
| RISK: a NaN count becomes an undefined index of `take_along_axis` on an accelerator | refuted: its default mode is "fill" (jax 0.9.1, `jax/_src/numpy/indexing.py:782`): an index outside the array gives NaN, nothing is read there, and the weight of the choice is NaN too |
| NIT: hard operations not named (integer cast of whole counts, the replaced divisor of a cell without clouds, `none > 0`) | without effect, as GLM shows itself |

Then the deep scheme's first review round of stage D found that derivatives of `icon_poisson` overflow for means below 1e-154. Its branch was merged in again; `flux / clouds` here had the same defect (job 11945770: with the plain division `test_derivatives_are_finite_down_to_the_smallest_numbers` fails) and now uses `core.smooth.stable_div`.

codex on 36984d7a82 (job 11945685, `voteC6_codex.out`): FIX. The derivative of the Bowen ratio overflows for a tiny latent heat flux. Confirmed: in forward mode not finite from 1e-102 W/m2 down to about 1e-153 (jobs 11945704, 11945756). Two wrong turns on the way: the listing of job 11945704 was cut after six fluxes, so the message of commit
557d6388fb names 1e-107 as the lower end; and `stable_div` in one quotient, which codex passed by reading (`voteC7_codex.out`), only moved the limit to 1e-147, which the test showed (job 11945725). Now the formula is left out where its weight is below 1e-100 (`_WEIGHT_MIN`, D6): finite from 1e-1 to 1e-307 W/m2 in both modes (job 11945761); with the limit at
0 the test fails (job 11945770).

GLM on 54e84efad6 (`voteC5_glm.answer.txt`): SHIP, two remarks on the budget test, not followed: its round-off bound could grow with what died (every banked cell meets the narrower one), and the contract allows the smooth clip 0.0015 clouds' flux while the test does not (the test runs `count_width` alone, where the clip is hard).

codex and GLM on 3c0e0ce15c (job 11945798 `voteC8_codex.out`; `voteC8_glm.answer.txt`): SHIP, both with D6 = A. Both corrected a number of the prompt: the smallest latent flux for which the formula is evaluated is 5.8e-51 W/m2.

### Stage D

Before the first round the sister branch was merged in at 5d1cf58377 (merge 33002d769a), and everything was run again on that head: comparison job 11946148 `267 BITWISE`, tests jobs 11946146 `62 passed`, 11946147 `22 passed`, without numpy's AVX-512 loops 11946151 `84 passed`, rule checks 11946150 `1 failed, 15742 passed, 4 skipped`, oracle job 11946155 `ORACLE_JOB_DONE`. Later the
sister branch was merged once more (c04cbf4927).

Found by the author of this stage, who had not written the code:

| finding | what was done |
|---|---|
| docstring and switch table said "flux up to 6.3 mean passive clouds in a spin-up"; that cell of the case `shallow_spinup` does not spin up | corrected, every entry of the table read again from the gap file, cells sorted into whole numbers, parts of clouds, spin-up, cap (`gapstat.py`) |
| the tables call the port's hard form "ICON" | said |
| a wide `limiter_rel_width` would give negative expected deaths | refused (D7) |
| the default `count_width` 0.1 had been chosen from the derivative of one step; with the state fed back the derivative of a cell's flux grows from step to step (flux of the passive clouds after 40 steps: rms 13 to 39, mean 0.2 to 0.4, in units of the bulk flux; jobs 11946167, 11946168, 11946246, 11946247, 11946404 to 11946406) | default 1.0 (D10), the bias of the mean flux recorded, a test for it |
| 2508000 derivatives in random cells against central differences | no error found |

First round, both on 33002d769a. codex (job 11946158, `reviewD1_codex.out`): FIX. It confirmed the first two errors above.

| finding | what was done |
|---|---|
| BUG: below the weight 1e-100 the formula was left out, but the derivative of its weight was not (1e-55 with the wrong sign) | the weight is 0 there, `test_surface_flux_formula_left_out_has_no_derivative` |
| BUG: an undefined bulk flux of a cell that is not shallow reached the derivative with respect to the cell area | read as 0 there; `test_cells_without_convection` now also with undefined inputs, for both forms, with respect to the area too |
| RISK: the floor of the death rate had a test for the hard form only | `test_death_rate_floor` in the smooth file: value and derivative of the smooth floor |
| NIT: the handoff said that the last changes of the sister unit are missing | rewritten |

GLM (`reviewD1_glm.answer.txt`): SHIP. It went through the hard form term by term.

| finding | what was done |
|---|---|
| RISK: ICON takes 78643 kg/s where one surface flux is >= 0 and the other undefined, the port gives NaN at every width | named in the docstring |
| NIT: the smooth minimum turns negative above a width of 4, not 2 | refuted: 4 holds for two equal numbers; for 0 and a > 0 it is negative above 2 (`max_rel` with u = a (w / 2 - 1) > 0). The comment names that case |
| NIT: that `count_width` is at most 1 is not enforced | refuted: `icon_poisson` refuses it, `test_defaults_and_refused_widths` has 1.5 |
| NIT: "drawn births" is wrong at the default | reworded |

Second round, both on 665e47572c, with the draft of the pull request. codex (job 11948264, `reviewD2_codex.out`): FIX, no finding in the code, both earlier bugs settled.

| finding | what was done |
|---|---|
| BUG: the pull request gave the bounds and the averaged step of `count_width` alone as those of the default; `shallow_fluxes` cell 148 (surface flux inside its band) has 88 more births | text |
| RISK: the accuracy of the averaged derivative is that of the logarithm of the bulk flux | text of the pull request (this file had it) |
| RISK: `path` draws 400 numbers, the vote said 330 | D15 |
| NIT: the ensemble statistics ran on 6e4d08c747 | said in both texts |
| NIT: the second floor 1e-10 is missing under UNCOVERED | added |

GLM (`reviewD2_glm.answer.txt`): SHIP. It confirmed the refutation above and the closed form of `test_death_rate_floor`.

| finding | what was done |
|---|---|
| NIT: a wrong job number in the pull request | refuted: the number it quotes is not in the text |
| NIT: "four cells" and the full measure of the random-cell check are missing in the pull request | added |
| NIT: the budget test counts more than 5 instead of 10 removed fluxes | vote D13 |
| NIT: rms 13 in a docstring of the tests, 54 here | both named there, D15 |

Third round, both on 4d34cd2552: codex SHIP (job 11948526, `reviewD3_codex.out`), GLM SHIP (`reviewD3_glm.answer.txt`). codex asked for the formula behind "agree to 4e-05" of the random cells, GLM how the standard error of ICON's quotient is made (in the pull request; the same sentence was here): both are written out now.

Fourth round, both on feb80e5e98: codex SHIP (job 11948630, `reviewD4_codex.out`), GLM SHIP (`reviewD4_glm.answer.txt`). codex: "to about 1 % of ICON's" can be misread; now "within about 1 %", in the docstring of the module too. The other remarks concern the pull request.

Fifth round, on that wording, both on f29da6b567: codex SHIP (job 11948747, `reviewD5_codex.out`), GLM SHIP (`reviewD5_glm.answer.txt`), no finding.

### Stage E, first audit

On f29da6b567 (jobs 11948910 to 11948916, 11948933, 11948937, 11948995). Code, oracle comparison, tests and bank passed; the records did not:

| finding | what was done |
|---|---|
| the docstring gives no size for `comparison_rel_width` and for parts of clouds | given, and those of the other widths completed: 1.5 clouds behind the cap, the largest banked gaps of `limiter_rel_width`, the clip of the number |
| the switch table misses 1.76 deaths below the cap and 0.1 in `clnum` under `positive_part_rel_width` | all rows read again from the gap file, by width, output and kind of cell (job 11949062). Also missing were 78 clouds of a spin-up in part (the table had 45, one kind), 88 births and the numbers after the cap. The cause the audit suspected for the 0.1 holds: in all ten cells the sum is 0.1 without the clip and 0.09937 with it |
| `max(1e4, ...)`: 11 kg/s was the gap of the Weibull scale, not of the mean flux | 12 kg/s (found here, not by the audit) |
| input values of a test that no vote names | D16a. The changes of tests and scripts since vote D9 were read again (`git diff 33002d769a f29da6b567`): D16b to D16d |
| "bitwise" without its condition in the contract, the head of the smooth tests and `smooth_gaps.py` | named, here in the status line too |
| pull request: sizes for two widths, #3116 is merged | text of the pull request |

Sixth round, on these changes, both on a38dcc246a: codex FIX (job 11949123, `reviewD6_codex.out`), GLM FIX (`reviewD6_glm.answer.txt`). Both checked the new numbers against the measured entries.

| finding | what was done |
|---|---|
| codex: the 1.76 deaths belong to `count_width` alone; with all widths at their defaults that cell has no gap | said, here, in the docstring and in the pull request |
| codex, GLM: the cell with a gap of 8273 clouds has 24831 of them, not "all" | said |
| codex, GLM: 1.2449 deaths behind the cap were written as 1.25 and as 1.3 | 1.24 |
| GLM: the docstring leaves out the 0.94 births behind the cap | added |
| codex: D16b, the first variant is not 0 in all six inputs | reworded |
| both: the pull request says "both answered SHIP" too early | it is filled in only after both have |

The last review round is named in the pull request, so that this file is part of what was reviewed.

## HANDOFF

Branch `feat/icon2-nwp_stoch_shallow_sde`, from origin/main 20e33182ee, with `feat/icon2-nwp_stoch_deep_sde` merged in, last at c04cbf4927; that branch is in main since 2026-12-25 (#3116). Edit tree `/burg-archive/glab/users/pg2328/_icon2_nwp_stoch_shallow_sde_edit`, job tree `..._job`; logs, prompts and small scripts in
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_stoch_shallow_sde/`: `push.sh` (commit, push, move the job tree), `setD.sh` (starts every job below on the head of a tree), `cmp.sh` (comparison), `tst.sh` (tests), `rules.sh` (rule checks), `gap.sh` (gap table), `stat.sh` (ensemble statistics), `mut.sh` (mutants of the hard form), `unit_mut.sh` (changes seen by the unit
tests), `mutsm_job.sh` (changes of the smooth form), `shipped.py`, `probe_big.py`, `probeD1.py`, `rulesD.py` (writes the numbers of this file from the logs), `oracle.sh`, `bank.sh` (oracle job, new bank).

Done, all on 894258d654: comparison job 11947717 `267 arrays compared, 267 BITWISE, 0 differ, 0 wrong`; tests jobs 11947715 and 11947716, without numpy's AVX-512 loops job 11947721; rule checks job 11947720; gap table job 11947719, the same bytes as committed; `pytest --collect-only tests/atmosphere` job 11947722, 0 errors. Oracle job 11946155 `ORACLE_JOB_DONE` (33002d769a). The ensemble statistics (jobs 11947342 to 11947350) ran on 6e4d08c747, which has the same code. Commits after 894258d654 change only docstrings, the text of the contract, this file and the RULES.md of the sister unit; comparison, tests, rule checks and `tests/test_no_undefined_names.py` were repeated on 665e47572c (jobs 11948265 to 11948269) and on f29da6b567 (jobs 11948748 to 11948751), same results, and are repeated on the final head: job numbers in the pull request and in `verdicts.txt` of the log directory.

Next: the second audit (stage E). The answers of codex and GLM to the final head are named in `verdicts.txt`.

Good to know: the default evaluates 64 choices per cell (128 with `spinup`), each with eight look-ups in one cumulative sum over the numbers of `u`; the hard form scans over them. A `u` of a few hundred numbers is enough for cells of a few kilometres. For the derivatives every element of `u` must be a number below 1.

OPEN FOR COORDINATOR
- Default `count_width`: now 1.0 in both stochastic schemes (votes). Here the price is a mean mass flux up to 8 % too small in small ensembles (cells of 2.5 km), the gain a derivative that survives many steps. 0.1 gives a mean within about 1 % of ICON's and a derivative that is lost in noise after 40 steps in cells of 2.5 and 5 km. If the scheme is ever wired, the user may want to see this table.
- ICON defect G4: every spin-up draws the first passive count from memory of another cell, so ICON's result depends on the block length and the order of cells. The port cannot reproduce that; it uses the cell's own stream. Worth reporting to the ICON developers.
- ICON defects G3 and G5 need thousands of clouds born or dying per cell and step. For scale: with `mavg2` = 78643 kg/s a 20 km cell with 0.15 kg/m2/s has about 60 births in 300 s. The switch at 20 km looks at the mean grid spacing; it is no bound on the counts. In the same regime the cap creates clouds from nothing: with 511801 expected active deaths
  where convection is off, a cell without passive clouds has 9914 of them afterwards, without flux (job 11943360, seed 1004). The port follows ICON.
- ICON's closure does not return the bulk mass flux in small ensembles: 0.54 of it in 1 km cells, 0.76 at 2.5 km, 1.09 at 5 km, 1.04 at 10 km (hard form, bulk flux 0.05 kg/m2/s, the table in "The smooth default").
- If the scheme is ever wired: it expects bulk fluxes from profiles averaged over neighbouring cells, four more prognostic fields and the host's switches (`lrestune_off`, `lmflimiter_off`, `lvvcouple`, `lvv_shallow_deep`), see SCOUT.json. The default leaves parts of clouds in the four ensemble fields.
