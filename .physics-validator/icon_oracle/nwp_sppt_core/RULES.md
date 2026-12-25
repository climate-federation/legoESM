# ICON SPPT core (nwp_sppt_core) - ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_sppt_core`. Source: ICON release-2026.10-public, commit 7de853356c97db40d9f57105c58e72c3bf822cb0, `src/sppt/`.

Status: **stages A and B done** (compiled oracle and bank; hard form in JAX, bitwise). The smooth default, contract, parameter spec and rule checks are stage C. `## HANDOFF` at the end is what the next stage reads first.

SPPT (stochastic perturbation of physics tendencies) represents model error in an ensemble: the physics tendencies of a step are multiplied
by 1 + r, with r a random pattern. ICON uses it only when `lsppt` is set (default off, `mo_sppt_nml.f90:73`), refuses it on global runs, together with
large-scale forcing, and with `inwp_gscp` above 2 or equal to -1 (`mo_sppt_config.f90:318-353`).

## Scope (scope vote Z1 of 2026-12-25, `scope2/VOTE.md`: Claude core only, GLM everything but the generator, codex core only)

The perturbation r is a plain INPUT of the port. The routine table is `docs/icon_port/schemes/nwp_sppt_core.json`.

| ICON routine | what it computes | decision |
|---|---|---|
| `calc_tend` (mo_sppt_core.f90:152) | fast tendency `(x_new - x_old)/dt` of T and of each water species | port |
| `pert_tend` (:193) | T, u, v: `(1 + r) ddt + fast r`; qv, qc, qi: `(conv/rho + fast) r`; qr, qs: the same with `ldetrain_conv_prec`, else `fast r`; qg: `fast r`, only with graupel | port |
| `apply_tend` (:307) | `q = incr dt + q` at levels `>= kstart_moist` in the columns of the index range, then `negative2zero` on the whole tracer array | port |
| `negative2zero` (fortran-support mo_fortran_tools.F90:2135) | `(ABS(q) + q) 0.5` for every tracer, water or not, every level, every column | port, inside `apply_tend` |
| `configure_sppt` (mo_sppt_config.f90:96), lines 158-214 | the vertical taper of r, from the height table of the half levels | port |
| `time_interpol_rn` (mo_sppt_core.f90:46), line 130 | `r(level) = r taper(level)` | port |
| `time_interpol_rn`, lines 91-116 | interpolation of the pattern in time | not applicable: r is an input |
| the rest of `configure_sppt`, `setup_sppt_events`, `crosscheck_sppt`, `save_state`; all of mo_sppt_util, mo_sppt_state, mo_sppt_nml | events, allocation, refusals, copies, random numbers and their seed, bounding box, bilinear interpolation, output lists, namelist | not applicable |

RULE 4 search (2026-12-25, `packages` and `src/legoesm`, `*.py`): `sppt|taper` finds ocean basins and sponge code only; `perturb.*tend|tend.*perturb` finds ocean dynamics and
one line of prose in `physics/icon_stoch_pattern.py`; `stochastic|multiplier|perturb` finds the pattern generator `icon_stoch_pattern.py` (another ICON scheme: it makes a pattern and does not
apply it) and stochastic convection. No code perturbs physics tendencies. To be reused in stage B and C: `constants.g_icon`, `R_d_icon`, `p0ref_icon`; `core.smooth.positive_part_rel` and `step_rel`;
the glibc hooks of `aes_muphys/port/compare_port.py`; the clip of `icon_upatmo_drag_diffusion.icon_vapour_update` as the model for the smooth form.

## Harness

| file | role |
|---|---|
| `icon_sources.sha256`, `fortran_support_sources.sha256` | the ICON files that are compiled; checked before anything is built |
| `stubs.f90` | the framework modules under ICON's names: types with the components the SPPT files touch, switches, index lists. Storage only; a date is a number of seconds |
| `oracle_wrapper.f90` | BIND(C) entries, one per ICON routine; points ICON's types at the caller's arrays; no arithmetic |
| `run_oracle.py` | fixture generator and the modes fixtures, compare, selftest, census, coverage, uninit |
| `scripts/cluster/icon_physics/build_run_sppt_core_oracle.sbatch` | builds and runs everything; `SPPT_CORE_ORACLE_JOB_DONE` only if no gate failed |
| `banked/` | `fixtures/<case>.npz`, `manifest.txt`, `coverage.txt`, `census.txt`, `uninit.txt` |

O1. `mo_sppt_core.f90`, `mo_sppt_config.f90`, `mo_sppt_types.f90`, `mo_fortran_tools.F90` and the constant modules are compiled WHOLE and unchanged (vote A1). Nothing is extracted or retyped.
O2. The taper is read from `configure_sppt` run on one domain with one cell. The product `r taper` is read from `time_interpol_rn` at the moment when its time weight is exactly 1 (elapsed time = `hinc_rn`, both patterns
equal to r), so that the interpolation in time, which is not ported, changes nothing: `1 r + 0 r = r` for every finite r, minus zero included (rule T3).
O3. Builds, gfortran 10.2: `oracle` (`-O0 -ffp-contract=off`, banked); controls that must give identical bytes on the same inputs: `r8` (`-fdefault-real-8`), `cov` (`--coverage`), `chk` (`-fcheck=all`),
`ini0` and `ini999` (local variables preset to 0, or to 999 and infinity: no dependence
of a banked result on a variable that ICON never set was observed). The `r8` library is the same file as the `oracle` library: the generated code does not depend on the default real kind, and the control says that and no more; a planted
double-precision function with one literal without a kind shows that the flag changes code.

    sbatch -o <log> --export=ALL,WT=<job worktree>,EXPECT_SHA=$(git -C <job worktree> rev-parse HEAD) scripts/cluster/icon_physics/build_run_sppt_core_oracle.sbatch

## Fixtures (vote A9)

Arrays are [column, level(, field)], level 0 = model top. `in_*` inputs, `set_*` settings, `out_*` ICON's results. 24 columns = 3 blocks of 8 with the index ranges 4-8, 1-8, 1-5: `set_active` marks the
18 columns ICON treats; the 6 others stand for its lateral boundary zone. Outputs start as NaN; the writer refuses a value that is not finite where ICON writes, and any value where ICON writes nothing (outside the index range;
the graupel fields without graupel). Order of the last axis: `fast` T u v qv qc qi qr qs qg; `conv` qv qc qi qr qs; `incr` qv qc qi qr qs qg; `tracer` qv qc qi qr qs (qg) and two tracers that are not water.

| case | content |
|---|---|
| `taper_ch1`, `taper_high_top` | 80 levels to 22 km (levels and top of ICON's `run/exp.mch_icon-ch1`), 90 levels to 75 km |
| `taper_edge_below`, `taper_edge_above` | a half level next to 50 hPa and one next to 100 hPa: the two tables differ by one double in those two heights and get other levels k50 and k100 |
| `taper_no_ramp`, `taper_one_layer`, `taper_all_ones` | k100 = k50 + 1 (no level between 0 and 1); k100 = k50 (the shared level is set to 0 first and then to 1), once as the second and once as the first level |
| `taper_rn` | r in 24 columns, with 0, -0, 1e-280, times a taper with zeros, ones and values between |
| `calc_tend`, `calc_tend_third` | temperatures and water amounts, dt = 20 and 1/3 s; equal states; minus zero |
| `pert_graupel{0,1}_detrain{0,1}` | the four combinations of the two switches, 20 levels |
| `apply_graupel1_kstart1`, `apply_graupel0_kstart7` | update and clip, dt = 20 and 90 s |
| `chain`, `chain_graupel0_detrain0` | taper, r taper, fast tendencies, perturbation, update in ICON's order (mo_nh_interface_nwp.f90:1495-1516, 2603, 2698) from two states, 30 levels, dt = 20 and 1/3 s; the second adds water in the last level only |
| `calc_tend_subnormal`, `pert_subnormal`, `apply_subnormal` | the cases with numbers below 2.2e-308, which XLA on x86 treats as zero. They hold ICON's results twice: `out_*` as compiled, `flushed_*` with the processor set to do as XLA does; the port is to be compared with the second, by bytes. In every other case the writer refuses such numbers and requires that the processor mode changes nothing |

Edge columns of the `pert` cases: column 8 has r = 0, -0, -1, 1, -0.5, 0.6, -0.6, 1e-280, -1e-280, 1.25e-281, 2^-53, -2^-53, -2, 0.8, -0.8, 3; column 9 only zero and minus-zero tendencies; 10 and 11 tendencies times 1e-280 and 1e12;
12 no fast, 13 no convective tendencies; 14 the convective part cancels the fast one. Of the `apply` cases: column 8 sums that are exactly zero; 9 minus zeros; 10 negative tracers without increment; 11 times 1e-280; 12 increments a thousand
times too negative; before these columns were set, every value had its sign flipped with probability 0.05 (`banked/census.txt` counts the negative values after the increment and before the clip). All other values are random draws (seeds in `generate`) with these scales: tendencies of T 3e-4 K/s, of wind 1e-3 m/s2, of water 1e-7 1/s; r is 0.6 times a normal draw cut at +-1, times a ramp.

No height gives a reference pressure of exactly 5000 or 10000 Pa in double precision (`no_tie` in `run_oracle.py` tries every argument of EXP around the root), so ICON's `<=` against `<` at those two levels cannot be told apart by any input.

## Translation rules

| rule | Fortran pattern | guard | emission |
|---|---|---|---|
| T1 | `(1._wp + r) * ddt + fast * r` (:228-236) | real(8), finite; evaluated left to right, no contraction | the same operations in the same order; no factoring to `ddt + r (ddt + fast)` |
| T2 | `(conv/rho + fast) * r` (:243-252, 271-276) | `rho > 0` | the same order; the division is not moved |
| T3 | `rn_3d * taper` (:130) | the time interpolation before it is the identity on the bank (`selftest`: `rn * taper` to the bit) | one product |
| T4 | `incr * dt + q` (:358-366) | - | the product first, then the sum |
| T5 | `(ABS(q) + q) * 0.5` (negative2zero) | finite q; `2 q` does not overflow | the same expression, not `max(q, 0)`: it gives +0 for -0 and NaN for -Inf |
| T6 | `EXP(-grav/rd*h/t00 * LOG((EXP(z/h)*t00 + dt0)/(t00 + dt0)))` with `t00 = t0sl - dt0` (config:164-169) | glibc exp and log | the leading minus belongs to the whole product; constants combined left to right; `icon` constants, h = 10000 m, dt0 = 75 K, t0sl = 288.15 K |
| T7 | searches for k50, k100, k870 in a loop without EXIT (config:173-192) | heights decrease strictly with the level index: each threshold is met by at most one level | one index per threshold; the level's TOP interface pressure is p50 or p100 |
| T8 | four consecutive IFs, later ones overwrite (config:198-212) | k100 >= k50 | the ramp only for `k50 < jk < k100`; for `jk <= k50` 0, then for `jk >= k100` 1, so that k50 = k100 gives 1 |
| T9 | k50, k100, k870, p50, p100 are read although no level met the threshold | model top at or above 50 hPa and lowest half level below 870 hPa, else undefined in ICON | see vote A2 and A3 |

T10 (stage B). Inside ICON's index range the slow tendencies are overwritten, outside they are not touched, so the port selects them with the mask and does not rely on `r = 0`: `(1 + 0) (-0) + fast 0` is +0, not -0.

Audit record. Module `packages/atmosphere/legoesm/atmosphere/physics/icon_sppt.py`; evidence = the comparison with the bank (`port/compare_port.py`) and the one-site mutant that makes it fail
(number of the 204 arrays that then differ).

| rule | function | mutant (arrays that differ) | known failure conditions |
|---|---|---|---|
| T1 | `icon_sppt_perturb` | `slow_factored` (27) | with XLA's default flags the last product and sum are fused: last-bit differences |
| T2 | `icon_sppt_perturb` | `conv_no_density` (57), `detrain_ignored` (14) | rho = 0, also in a column that is not active: NaN gradient |
| T3 | `icon_sppt_tapered_pattern` | `pattern_ramp` (26) | - |
| - | `icon_sppt_fast_tendency` (:172-179) | `fast_reciprocal` (45) | dt = 0 |
| T4 | `icon_sppt_apply` | `start_level` (72), `apply_active_ignored` (34) | fused with XLA's default flags, as T1 |
| T5 | `icon_sppt_apply` | `clip_maximum` (23, all by the sign of zero) | `2 q` overflows |
| T6 | `icon_sppt_taper` | `taper_mean` (4) | a C library whose exp and log differ from glibc's in the last bit; not measured |
| T7, T8, T9 | `icon_sppt_taper` | `taper_last_zero` (32) | height tables that ICON leaves undefined: ValueError |
| T10 | `icon_sppt_perturb` | `perturb_active_ignored` (27) | - |
| amount added by the clip (not ICON) | `icon_sppt_apply` | `added_sign` (41) | - |

Subnormal numbers: XLA on x86 treats them as zero, so the three `*_subnormal` cases are compared with ICON run in that processor mode (vote B1).
With XLA's default flags 131 of the 204 arrays stay bitwise; the others (perturbed T, u, v, tracers, added amount) differ by at most 2.21e-16 of the largest value of the array (job 11949974): the compiler fuses `a b + c`.
A mutant that added `+ 0.0` to the product of T3, meant to change minus zero, changed nothing: XLA removes that addition. It was replaced.

There is no MAX or MIN in the ported lines. The only branch on model state is the clip T5 (kink at 0). The taper depends on heights only.

## Facts about ICON found on the way

F1. Unset variables (measured, `banked/uninit.txt`): with a model top at 20 km or 14 km, and with a lowest half level at 2 km, the taper depends on what happened to be in memory. In the third case
(what a vertically nested domain may look like) a preset of 0 removes the taper altogether: r acts at full strength above 50 hPa.
F2. Read from the code, not run: `configure_sppt` takes `vct_a(1:nlev+1)` for every domain, without the index shift that ICON uses elsewhere for vertically nested domains (`mo_init_vgrid.f90:454`, `jk + nshift`). For a
nested domain with fewer levels the taper would then belong to the wrong heights.
F3. The clip creates water, and also changes every other tracer that is negative. ICON does not account for it.
F4. Water gets only the perturbation (`r` times the tendency), because the unperturbed tendencies are already in the tracers; T, u and v get the full perturbed slow tendency plus the perturbation of the fast one.

## UNCOVERED

`banked/coverage.txt`, job in HANDOFF. Every executable line of `calc_tend`, `pert_tend`, `apply_tend`, `time_interpol_rn` and `negative2zero_4d_dp` runs, with both outcomes of each of their branches; what gcov still lists there are stride tests
that the compiler adds for assumed-shape arguments. In `configure_sppt` the unreached entries are failing allocations, the printed message, a domain without SPPT, and the size of the coarse pattern grid: none is ported.
Not covered by any case: NaN or infinite inputs (ICON defines nothing); heights that do not decrease with the level index; tables with unset levels (shown separately in `uninit.txt`, not banked).

## Votes

Vote A, 2026-12-25, stage A (Claude's column written before the other answers were read).

| question | options | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| A1 oracle | A ICON's files whole behind stubs; B copied line spans | A | A | A | A |
| A2 height tables for which ICON reads unset variables | A not banked, the port refuses them with a ValueError; B extend the rule by its meaning; C reproduce one preset | A | A | A | A |
| A3 the 870 hPa level | A the port only checks that a level contains it; B the port drops it and accepts tables that do not reach it; C port it | B | A | A | A |
| A4 clip | A the whole tracer array, as ICON; B water only | A | A | A | A |
| A5 columns outside ICON's index range | A optional mask argument for the update, the clip everywhere; B no argument | A | A | A | A |
| A6 `calc_tend` | A a small public function used by the whole chain; B left to the caller | A | A | A | A |
| A7 names | A `physics/icon_sppt.py`: icon_sppt_taper, icon_sppt_perturb, icon_sppt_apply, IconSpptConfig, ICON_SPPT_HARD_LIMIT; B others | A | A | A | A |
| A8 water made by the clip | A also returned per cell and tracer; B documentation only | A | A | A | A |
| A9 fixtures as listed above, identical bytes, no tolerance | A enough; B add | A | B: negative values in tracers that are not water; negative tracers in columns outside the index range; the port must raise on the tables of A2 | B: a chain without graupel and without detrainment, kstart_moist = nlev, dt = 1/3 | B. codex's chain added; GLM's two kinds of cells were there already (78 to 80 and 37 to 45 values in the two `apply` cases, `banked/census.txt`); the refusal is a test of stage B |

Remarks on the harness that came with the votes, and what was done:

| from | remark | outcome |
|---|---|---|
| codex | BUG: only columns inside the index range were checked for finite tracers, the chain's taper not at all | fixed: every output is compared with the mask of what ICON writes |
| codex | BUG: the preset control printed its result without requiring a difference | fixed: exit 1 if the two presets agree |
| codex | RISK: the untouched graupel output was accepted whatever it held | fixed: it must still be NaN |
| codex | RISK: fortran-support hashed after the build only | fixed: `sha256sum -c` before the build |
| codex | RISK: nothing showed that ICON decides differently on the two sides of 50 and 100 hPa | fixed: `selftest` requires (3, 5) against (2, 4) levels above the two pressures |
| codex | RISK: for k50 = k100 the level gets 1 | stated in T8; case `taper_one_layer` |
| GLM | BUG: the time weight of 1 is not established, dates uninitialised | refuted: the stub's dates start at 0 and the wrapper sets the other one; `selftest` shows `rn_3d = rn taper` to the bit |
| GLM | RISK: h_scal, t0sl, delta_t are not handed out | they are local PARAMETERs of `configure_sppt` (:119-121) and cannot be; the port copies the literals and the eight tapers in the bank test them |
| GLM | RISK: `apply_tend` gets a 1x1x1 dummy for the pattern and the fast tendencies | the source is pinned by hash and reads neither; `chk` (array bounds) is bitwise |
| GLM | RISK: `configure_sppt` may keep state between calls | refuted: the tables in the opposite order give the same bytes (`selftest`) |
| GLM | RISK: `start_block` must be allocated | it has fixed bounds in the stub |

First check of the finished harness by codex (commit 26581d241e, job 11949303, verdict FIX), and what was done:

| remark | outcome |
|---|---|
| BUG: the chain's u and v fast tendencies were filled in all 24 columns; ICON copies them inside the index range only | fixed: NaN outside, as for the other fast tendencies |
| RISK: the oracle and r8 libraries are the same file, so the precision control says little | stated under O3; a planted function with a default-real literal shows that the flag changes code (`RESULT planted default-real literal: code DIFFERS`) |
| RISK: equal results under two presets do not prove that no unset variable is read | wording narrowed: no banked RESULT depends on one |
| RISK: no taper without a zero level; a port that always zeroes the first level would pass | case `taper_all_ones` |
| RISK: subnormal cases cannot be compared by flushing the outputs alone | ICON's results in the processor mode of XLA are banked as `flushed_*` (vote B1) |
| NIT: seed 10 unused | the seeds are 1-9 and 11-15 in the bank, 20 and 21 in `selftest` |

Second check by codex (commit 9326e08311, job 11949351, verdict FIX; "no evidence that the current bank contains incorrect numerical results"): the results in the flushed mode were not checked for unwritten and
non-finite values (fixed: the same check for both runs); the probe of the processor mode compared floating-point numbers, which itself flushes (fixed: it looks at the stored bits); the planted function changed more than its literal
(fixed: one literal in double-precision code); three sentences of this file said more than was shown (corrected).

Third check by codex (commit 81a238ece8, job 11949388): **VERDICT: SHIP**; one remark on the wording of the 0.05 above, corrected.

Check by GLM (code of commit 26581d241e, answer of 02:28 EST, verdict FIX):

| remark | outcome |
|---|---|
| BUG: `now` is never assigned in the wrapper, so the time weight is garbage; so is `validity_date_rn_2d_old` | refuted: the stub type gives every date the value 0 (`stubs.f90`, a file GLM had not been sent), ICON's type has no component `validity_date_rn_2d_old`, and `selftest` shows the plain product to the bit in every run. The wrapper now also sets it in words |
| RISK: ddt_temp, ddt_u_tot, ddt_v_tot and the tracers go in with finite values, so a wrong index range could bank inputs as results | fixed: `selftest` requires that exactly the cells of the index range change (`EXACTLY THE INDEX RANGE`) |
| NIT: seed 10 | above |

Second check by GLM (the code of commit f7c950cd85, answer of 02:37 EST, "F1, F2, F3 and the mode probe check out", verdict FIX):

| remark | outcome |
|---|---|
| RISK: nothing shows that the flushed run was flushed while ICON ran | fixed: the writer refuses flushed results that hold a subnormal number or equal the plain ones |
| RISK: the time weight of `time_interpol_rn` is exactly 1 in every case | intended: the interpolation in time is not ported (scope vote Z1) |
| NIT: 32 bytes may be too few for `fenv_t` | refuted: glibc on x86-64 has 28 bytes of x87 state and 4 of MXCSR; `nwp_stoch_pattern_generator/port/ftz_control.py` does the same |
| NIT: the comparison of stage B should name `flushed_*` | in HANDOFF |

Third check by GLM (the code of commit aa77b732ae, answer of 02:39 EST): **VERDICT: SHIP**. Two remarks it calls non-blocking, left as they are: no try/finally around the processor mode (an exception ends the program anyway), and a
bank without the subnormal cases would skip the proof of the mode (the comparison with the committed bank fails when a file is missing).

Vote B, 2026-12-25 (Claude's first pick written before the answers were read):

| question | options | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| B1 numbers below 2.2e-308 | A cases of their own, both sides flushed after the fact; B no such cases; C cases of their own, compared with ICON run in the same processor mode | A, then C | A | C | C |
| B2 generator settings (seeds, factors 1e-280 and 1e-305, sizes, control builds) | A accept; B change | A, then B | A | B: the settings stay; add the all-ones taper and a planted precision violation | B |

Vote C, 2026-12-25, stage B (Claude's column written before the other answers were read; codex job 11949942 on commit aca6c57d32, GLM on the same code):

| question | options | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| C1 taper | A on the host in double precision with Python's math.exp and math.log, traced heights raise an error; B with jnp | A | A | A | A |
| C2 a table that is not one column or does not decrease downward | A ValueError; B no check | A | A | A | A |
| C3 interface | A dicts by name; B arrays with a last axis | A | A | A | A |
| C4 switches | A `detrain_conv_prec` in the config, default False as ICON's namelist, graupel if "qg" is given; B a graupel switch too | A | A | A | A |
| C5 `start_level` | A ICON's number from 1, default 1, ValueError outside the grid; B from 0 | A | A | A | A |
| C6 columns outside the index range | A no mask in `icon_sppt_perturb`; B a mask there too | A, then B (codex's signed zero) | A | B | B |
| C7 names | A `icon_sppt_fast_tendency`, `icon_sppt_step`; B others | A | A | A | A |
| C8 a perturbation without a tracer | A ValueError; B ignored | A | A | A | A |
| C9 tests: bytes, no tolerance, mutants with fixed counts, refusals, amount added | A enough; B add | A, then B | A | B: signed zeros outside the index range, start level when nothing is perturbed, missing cases or fields, the amount added by the step | B, all four added |

Remarks that came with vote C, and what was done:

| from | remark | outcome |
|---|---|---|
| codex | BUG: the comparison read six convective species of five | fixed (found by job 11949941 at the same time) |
| codex | BUG: -0 outside the index range became +0 | fixed: T10, own test |
| codex | BUG: `start_level` unchecked when nothing is perturbed; 1.5 accepted | fixed: checked first; ValueError and TypeError |
| codex | BUG: an increment for a tracer that is not water was applied | fixed: ValueError |
| codex | RISK: missing fields or cases could pass | fixed: the fields must be exactly those ICON wrote, 21 cases |
| codex | RISK: `taper_rn` multiplied in the script | fixed: `icon_sppt_tapered_pattern`, used by the step and by the comparison |
| codex | RISK: `config` traced under jit | stated in the docstring: static |
| codex | NIT: the taper product is line 130, not 131 | corrected here, in the module and in the routine table |
| GLM (SHIP) | RISK: float32 without `JAX_ENABLE_X64` | as everywhere in the repo; the docstring claims the bits for float64 only |
| GLM | RISK: a missing "qr" ends in a KeyError | left: ICON always has the five species, and the error names the missing one |
| GLM | NIT: `start_level` unchecked without water | above |
| GLM | NIT: OverflowError for heights above 7000 km | left: not a height of an atmosphere model, and it is an error |
| GLM | NIT: the script does not require the XLA flags | left: it prints them, and the test sets them |

Second check of stage B by codex (commit e57ab4c46b, job 11950015, verdict FIX; "the hard-form arithmetic and branch ordering agree with the supplied ICON source"):

| remark | outcome |
|---|---|
| BUG: a density of zero in a column that is not active gives a NaN gradient, because the division is done before the mask | no guard added: a density is positive in ICON's boundary columns too. The docstring now asks for rho > 0 in every column |
| RISK: the test of the boundary columns did not look at the perturbation of water, and its r was zero | fixed: r = 0.5, and the values are checked in both columns |
| NIT: surplus fields of a banked array would be ignored | fixed: the number of fields must match, and ICON's unwritten graupel field must be NaN |

Third check by codex (commit 8e8d34e2f6, job 11950021): **VERDICT: SHIP**. Two remarks, both left: the zero density in an inactive column is settled by the stated precondition; the surplus-field check
covers ICON's outputs and not the script's own slices of `in_fast` and `in_incr`.

GLM: SHIP on the first version (vote C). Second check by GLM (code of commit e57ab4c46b, answer of 02:57 EST, verdict FIX; "changes 1-4 hold up"):

| remark | outcome |
|---|---|
| BUG: the count 0 of the mutant `pattern_ramp` makes the suite fail; perhaps no level of the bank has a taper between 0 and 1 where the product is compared | 0 was the announced placeholder; measured 26 arrays (job 11950013: `taper_rn/rn_3d: DIFF 96/360`, and both chains), entered in 8e8d34e2f6, `22 passed` |
| RISK: the extent of the clip (inactive columns, levels above the start level) is not pinned by the bank | refuted: `banked/census.txt` counts negative tracers there, ICON's whole tracer array is compared, and compiled ICON clips them |
| NIT: an empty dict of tracers ends in StopIteration | left: a call without tracers has no meaning, and it is an error |

GLM has not yet answered SHIP on the present head; that belongs to the review of stage D.
## HANDOFF

- Branch `feat/icon2-nwp_sppt_core`, trees `_icon2_nwp_sppt_core_edit` and `_icon2_nwp_sppt_core_job`; logs and prompts in `icon_port_jobs/scope2/nwp_sppt_core/` (`push.sh "<message>"` commits what is staged,
  pushes and moves the job tree; `run.sh <tag> "<command>"` submits a job on it; `cmpB_cmd.sh` runs the comparison and all mutants; `oracle.sh` submits the oracle job; `jobs.txt` holds the job ids).
- Stage A: job 11949314 at commit 44eddf8586 wrote the bank (21 cases, 182 arrays, 1.2 MB); job 11949808 at aa77b732ae with the final harness made it again: `BITWISE` against the committed one, all controls and self-tests pass,
  `SPPT_CORE_ORACLE_JOB_DONE`. Harness: codex SHIP at 81a238ece8 (job 11949388), GLM SHIP on the code of aa77b732ae; only sentences of this file changed after that.
- Stage B: comparison `21 cases, 204 arrays, 109116 values, 204 arrays BITWISE, 0 differ` (job 11949974 at 93e88d0db3, job 11950013 at e57ab4c46b); all twelve mutants differ. Test file `tests/atmosphere/test_icon_sppt_oracle.py`: `22 passed` (job 11950019 at 8e8d34e2f6), comparison bitwise there too and `tests/test_no_undefined_names.py` passed (job 11950020). Codex SHIP at 8e8d34e2f6 (job 11950021); GLM's second check said FIX for the placeholder that 8e8d34e2f6 replaced (table above); no code of the port changed after it except docstrings.
- UNASKED, to be put into the vote of stage C (they came out of the review remarks; both reviewers saw the first four in the code, there was no three-way vote): the name `icon_sppt_tapered_pattern`; ValueError for an increment of a tracer that is not
  water; TypeError for a start level that is not an integer; the choice and the number of the mutants; no guard for a density of zero in inactive columns (precondition in the docstring, codex SHIP); no message of its own for an empty dict of tracers or a missing species.
- Next, stage C. The only branch on model state is the clip T5 (kink at 0): smooth form with a width field in `IconSpptConfig` (model: the clip of `icon_upatmo_drag_diffusion.icon_vapour_update`, `core.smooth.positive_part_rel`), hard limit
  `ICON_SPPT_HARD_LIMIT`, `icon_sppt_apply` then needs `config`; the three tests, one jit-equals-eager check; `__physics_contract__`, `__param_spec__`; known differences in the docstring; flags and notes of the routine table (they still say "to be ported");
  the rule checks of the brief. The taper depends on the fixed heights only and stays exact.
- Open for the coordinator: F1 and F2 (ICON's taper for low model tops and nested domains) are worth reporting to the ICON developers; the clip creates water (F3, vote A8).
